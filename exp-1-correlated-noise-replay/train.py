import torch as t, numpy as np, pandas as pd, json, hashlib, gc, math
from pathlib import Path
from transformers import BertForSequenceClassification
from opacus.grad_sample import GradSampleModuleFastGradientClipping as Ghost
from opacus.optimizers import DPOptimizerFastGradientClipping as DP
from opacus.utils.fast_gradient_clipping_utils import DPLossFastGradientClipping as Loss
from torch.nn.functional import cross_entropy as ce

out = Path("outputs")
model = Path("../../models/coul")
B = 512
seed = 2026
train, test = [t.load("../../data/ag_news/" + s + ".pt") for s in ["train", "test"]]
n = len(train[0])
b = math.ceil(n / B)
order = t.randperm(n, generator=t.Generator().manual_seed(seed))


def new(check=False):
    t.manual_seed(seed)
    net = (
        BertForSequenceClassification.from_pretrained(
            "../../models/bert-tiny", num_labels=4, attn_implementation="eager"
        )
        .cuda()
        .train()
    )
    net.bert.embeddings.requires_grad_(False)
    if check:
        net.double()
        for layer in net.modules():
            if isinstance(layer, t.nn.Dropout):
                layer.p = 0
    return net


def params(net):
    return [p for p in net.parameters() if p.requires_grad]


def flat(seq):
    return t.cat([p.flatten() for p in seq])


def setup(net):
    opt = t.optim.Adam(params(net), lr=5e-5)
    dp = DP(
        optimizer=opt,
        noise_multiplier=0,
        max_grad_norm=1,
        expected_batch_size=B,
        loss_reduction="mean",
    )
    g = Ghost(net, max_grad_norm=1)
    return g, dp, Loss(g, dp, t.nn.CrossEntropyLoss())


def batch(obj, idx, size):
    g, dp, loss = obj
    norms = []
    ls = []
    parts = idx.split(size)
    for j, i in enumerate(parts):
        dp.zero_grad()
        x, m, y = [v[i].cuda() for v in train]
        z = g(input_ids=x, attention_mask=m).logits
        ls.append(ce(z.detach(), y, reduction="sum"))
        loss(z, y).backward()
        norms.append(g.per_sample_gradient_norms.detach())
        dp.signal_skip_step(j + 1 < len(parts))
        dp.step()
    return t.cat(norms), sum(ls).item()


def check():
    net = new(True)
    idx = order[:7]
    ref = 0
    for i in idx:
        x, m, y = [v[i : i + 1].cuda() for v in train]
        u = flat(
            t.autograd.grad(
                ce(net(input_ids=x, attention_mask=m).logits, y), params(net)
            )
        )
        ref = ref + u / (u.norm() + 1e-6).clamp_min(1) / B
    for size in [7, 3]:
        obj = setup(new(True))
        batch(obj, idx, size)
        grad = flat([p.grad for p in params(obj[0])])
        print("check", size, (grad - ref).norm().item())
        t.testing.assert_close(grad, ref, atol=1e-10, rtol=1e-6)


def probe(size):
    gc.collect()
    t.cuda.empty_cache()
    t.cuda.reset_peak_memory_stats()
    obj = setup(new())
    for j in range(2):
        batch(obj, order[:B], size)
    peak = t.cuda.max_memory_reserved()
    print("probe", size, peak)
    return peak


@t.no_grad()
def evaluate(net, size):
    net.eval()
    hit = loss = 0
    for i in t.arange(len(test[0])).split(size):
        x, m, y = [v[i].cuda() for v in test]
        z = net(input_ids=x, attention_mask=m).logits
        hit += (z.argmax(1) == y).sum().item()
        loss += ce(z, y, reduction="sum").item()
    net.train()
    return hit / len(test[0]), loss / len(test[0])


def run(size, peak):
    gc.collect()
    t.cuda.empty_cache()
    t.cuda.reset_peak_memory_stats()
    net = new()
    obj = setup(net)
    g, dp, _ = obj
    opt = dp.original_optimizer
    config = dict(
        seed=seed,
        N=n,
        B=B,
        b=b,
        k=3,
        T=3 * b,
        physical=size,
        probe_reserved=peak,
        model=net.config.to_dict(),
        freeze="bert.embeddings",
        adam=opt.defaults,
        clip=1,
        ghost=[str(c) for c in g.NORM_SAMPLERS],
        parameters=[
            (k, list(p.shape)) for k, p in net.named_parameters() if p.requires_grad
        ],
    )
    (out / "config.json").write_text(json.dumps(config, default=str))

    def save(name):
        t.save((net.state_dict(), opt.state_dict()), model / name)

    save("initial.pt")
    P = params(net)
    G = np.lib.format.open_memmap(
        out / "G.npy", "w+", np.float32, (3 * b, sum(p.numel() for p in P))
    )
    rows = []
    ev = []
    ids = []
    steps = []

    def record(opt, args, kwargs):
        grad = flat([p.grad for p in P]).cpu().numpy()
        assert np.isfinite(grad).all()
        G[len(steps)] = grad
        steps.append(float(np.linalg.norm(grad)))

    opt.register_step_pre_hook(record)
    for epoch in range(4):
        total = 0
        if epoch:
            for idx in order.split(B):
                norms, l = batch(obj, idx, size)
                total += l
                ids.append(idx.numpy())
                assert len(ids) == len(steps) == int(opt.state[P[0]]["step"])
                rows.append(
                    dict(
                        step=len(ids),
                        epoch=epoch,
                        count=len(idx),
                        parts=math.ceil(len(idx) / size),
                        loss=l / len(idx),
                        clipped=int((norms > 1).sum()),
                        mean_norm=norms.mean().item(),
                        grad_norm=steps[-1],
                        peak_bytes=t.cuda.max_memory_allocated(),
                    )
                )
                if len(ids) % 50 == 0:
                    print(rows[-1])
            G.flush()
            pd.DataFrame(rows).to_csv(
                out / "reference_training_metrics.csv", index=False
            )
        acc, loss = evaluate(net, size)
        if not epoch:
            base = acc
        ev.append(
            dict(
                step=len(ids),
                epoch=epoch,
                accuracy=acc,
                delta_pp=100 * (acc - base),
                eval_loss=loss,
                train_loss=total / n if epoch else None,
            )
        )
        print(ev[-1])
        pd.DataFrame(ev).to_csv(out / "reference_eval.csv", index=False)
    save("final.pt")
    I = np.concatenate(ids).reshape(3, n)
    np.save(out / "indices.npy", I)
    assert (I == I[0]).all() and np.array_equal(np.sort(I[0]), np.arange(n))
    assert len(ids) == 3 * b and all(int(opt.state[p]["step"]) == 3 * b for p in P)
    assert np.isfinite(pd.DataFrame(rows)).all().all() and all(
        math.isfinite(e["eval_loss"]) for e in ev
    )
    assert all(t.isfinite(p).all() for p in P)
    hashes = {
        f.name: hashlib.sha256(f.read_bytes()).hexdigest()
        for f in out.glob("*")
        if f.suffix in [".npy", ".csv"] or f.name == "config.json"
    }
    (out / "stage1_acceptance.json").write_text(
        json.dumps(
            dict(
                passed=acc > base,
                hashes=hashes,
                eval=ev,
                peak_reserved=t.cuda.max_memory_reserved(),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    check()
    for size in [512, 256, 128, 64, 32, 16]:
        try:
            peak = probe(size)
            if peak < 0.9 * t.cuda.get_device_properties(0).total_memory:
                break
        except t.cuda.OutOfMemoryError:
            print("OOM", size)
    else:
        raise RuntimeError()
    run(size, peak)
