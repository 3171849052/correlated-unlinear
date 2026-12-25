import os, time, json, math, gc, hashlib
from pathlib import Path
import numpy as np
import torch as t
from torch import nn
from transformers import BertForSequenceClassification
from opacus.grad_sample import GradSampleModuleFastGradientClipping as Ghost

out = Path("out")


def sha(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def data(name):
    return t.load("../../data/ag_news/" + name + ".pt", map_location="cpu")


def new(seed):
    t.manual_seed(seed)
    net = (
        BertForSequenceClassification.from_pretrained(
            "../../models/bert-tiny", num_labels=4, attn_implementation="eager"
        )
        .cuda()
        .train()
    )
    net.bert.embeddings.requires_grad_(False)
    return net, [p for p in net.parameters() if p.requires_grad]


cfg = json.load(open("protocol.json"))
out.mkdir(exist_ok=True)


def split():
    y = data("train")[2].numpy()
    rng = np.random.default_rng(2026)
    a = np.stack([rng.permutation(np.flatnonzero(y == i)) for i in range(4)])
    ids = a[:, 3000:].flatten()
    val = a[:, :3000].flatten()
    assert np.array_equal(np.sort(np.r_[ids, val]), np.arange(120000))
    np.savez("split", ids=ids, val=val)


def flat(v):
    return t.cat([x.detach().flatten() for x in v])


cache = {}


def run(key, seed, stage):
    smoke = stage == "smoke"
    start = time.time()
    t.cuda.reset_peak_memory_stats()
    if not cache:
        cache["train"] = [x.cuda() for x in data("train")]
    ds = cache["train"]
    a = np.load("split.npz")
    ids = t.tensor(a["ids"])
    order = ids[t.randperm(len(ids), generator=t.Generator().manual_seed(seed + 3000))]
    assert len(order.unique()) == 108000
    batches = order.cuda().split(512)
    assert len(batches) == 211 and len(batches[-1]) == 480
    net, ps = new(seed)
    initial = hashlib.sha256(flat(net.parameters()).cpu().numpy().tobytes()).hexdigest()
    opt = t.optim.Adam(ps, lr=cfg["lr"], fused=True)
    net = Ghost(net, loss_reduction="sum", max_grad_norm=1.0)
    t.cuda.manual_seed(seed + 1000)
    base = np.load("base633.npz")
    A = np.load("out/" + key + ".npz")["A"]
    assert hashlib.sha256(A.tobytes()).hexdigest() == key
    A = t.tensor(A, device="cuda", dtype=t.float32)
    rng = t.Generator(device="cuda").manual_seed(seed + 2000)
    z = t.empty((633, sum(p.numel() for p in ps)), device="cuda")
    for b in z.split(16384, 1):
        b.copy_(
            (A @ t.randn(b.shape, device="cuda", generator=rng))
            * float(base["lam"])
            * cfg["clip"]
        )
    coord = t.Generator().manual_seed(2026)
    sample = t.cat(
        [
            t.randperm(p.numel(), generator=coord)[:64] + sum(q.numel() for q in ps[:i])
            for i, p in enumerate(ps)
        ]
    ).cuda()
    h = v = decomp = err = cu = cs = 0
    rows = []
    scores = []
    for epoch in range(1 if smoke else 3):
        for idx in (batches[:5] if smoke else batches):
            i = len(rows) + 1
            x, m, y = (v0[idx] for v0 in ds)
            opt.zero_grad(set_to_none=True)
            losses = nn.functional.cross_entropy(
                net(input_ids=x, attention_mask=m).logits, y, reduction="none"
            )
            losses.sum().backward(retain_graph=True)
            norms = net.get_norm_sample().detach()
            weights = cfg["clip"] / norms.clamp_min(cfg["clip"])
            opt.zero_grad(set_to_none=True)
            net.disable_hooks()
            (losses * weights).sum().backward()
            net.enable_hooks()
            g = flat(p.grad for p in ps) / 512
            noise = z[i - 1] / 512
            for p, b in zip(ps, z[i - 1].split([p.numel() for p in ps])):
                p.grad.add_(b.view_as(p)).div_(512)
            before = flat(ps)
            opt.step()
            a1, a2 = 1 - 0.9**i, 1 - 0.999**i
            h = 0.9 * h + 0.1 * g
            v = 0.999 * v + 0.001 * g.square()
            shadow = (h / a1) / ((v / a2).sqrt() + 1e-8)
            vv = flat(opt.state[p]["exp_avg_sq"] for p in ps) / a2
            inv = 1 / (vv.sqrt() + 1e-8)
            u = (before - flat(ps)) / cfg["lr"]
            gs, ns = g[sample], noise[sample]
            decomp = 0.999 * decomp + (1 - float(np.float32(0.999))) * t.stack(
                [gs.square(), 2 * gs * ns, ns.square()]
            )
            parts = decomp / a2
            err = err + cfg["lr"] * (u - shadow)
            cu = cu + u
            cs = cs + shadow
            dot = g @ u
            rows.append(
                t.stack(
                    [
                        losses.detach().mean(),
                        (norms > cfg["clip"]).float().mean(),
                        dot * cfg["lr"],
                        dot / (g.norm() * u.norm()),
                        u.norm() * cfg["lr"],
                        vv.mean(),
                        inv.mean(),
                        *parts.mean(1),
                        ((parts.sum(0) - vv[sample]).abs() / (1 + vv[sample])).max(),
                        err.norm(),
                        u @ u,
                        u @ shadow,
                        shadow @ shadow,
                        *[
                            q
                            for vec in (vv, inv)
                            for q in t.quantile(
                                vec[sample], t.tensor([0.05, 0.5, 0.95], device="cuda")
                            )
                        ],
                        cu @ cu,
                        cu @ cs,
                        cs @ cs,
                    ]
                )
            )
        net.eval()
        with t.no_grad():

            def evaluate(d):
                x, m, y = d
                logits = t.cat(
                    [
                        net(input_ids=b, attention_mask=c).logits
                        for b, c in zip(x.split(512), m.split(512))
                    ]
                )
                return [
                    float((logits.argmax(1) == y).sum()) / len(y),
                    float(nn.functional.cross_entropy(logits, y)),
                ]

            scores.append(evaluate([v0[a["val"]] for v0 in ds]))
            test = None
        net.train()
        print(key[:8], seed, epoch, scores[-1], time.time() - start, flush=True)
    r = t.stack(rows).cpu().numpy()
    assert np.isfinite(r).all() and r[:, 10].max() < 1e-5 and np.isfinite(scores).all()
    path = out / f"{stage}_{seed}_{key}"
    np.save(str(path) + ".npy", r)
    t.save(net._module.state_dict(), str(path) + ".pt")
    result = dict(
        key=key,
        seed=seed,
        initial=initial,
        order=hashlib.sha256(order.numpy().tobytes()).hexdigest(),
        val=scores,
        test=test,
        seconds=time.time() - start,
        peak=t.cuda.max_memory_allocated(),
        decomp_error=float(r[:, 10].max()),
    )
    assert t.isfinite(flat(net.parameters())).all()
    result["model"] = sha(path.with_suffix(".pt"))
    result["diagnostics"] = sha(path.with_suffix(".npy"))
    path.with_suffix(".tmp").write_text(json.dumps(result))
    path.with_suffix(".tmp").replace(path.with_suffix(".json"))


def evaluate_saved(key, seed):
    from pipeline import approved, result

    approved(key, seed)
    r = result(key, seed)
    path = out / f"test_{seed}_{key}"
    if r["test"] is not None:
        return
    assert (
        sha(path.with_suffix(".pt")) == r["model"]
        and sha(path.with_suffix(".npy")) == r["diagnostics"]
    )
    net, _ = new(seed)
    net.load_state_dict(
        t.load(path.with_suffix(".pt"), map_location="cpu", weights_only=True)
    )
    net.eval()
    if "test" not in cache:
        cache["test"] = [b.cuda() for b in data("test")]
    x, m, y = cache["test"]
    with t.no_grad():
        logits = t.cat(
            [
                net(input_ids=b, attention_mask=c).logits
                for b, c in zip(x.split(512), m.split(512))
            ]
        )
        assert t.isfinite(logits).all()
        r["test"] = [
            int((logits.argmax(1) == y).sum()) / len(y),
            float(nn.functional.cross_entropy(logits, y)),
        ]
    path.with_suffix(".tmp").write_text(json.dumps(r))
    path.with_suffix(".tmp").replace(path.with_suffix(".json"))
