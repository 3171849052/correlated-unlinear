from train import *
import subprocess, importlib.metadata as pkg


def flat(seq):
    return t.cat([v.flatten() for v in seq])


def disable(net):
    net.double()
    for layer in net.modules():
        if isinstance(layer, nn.Dropout):
            layer.p = 0


ds = (
    t.randint(100, (7, 12), device="cuda"),
    t.ones(7, 12, device="cuda", dtype=t.long),
    t.arange(7, device="cuda") % 4,
)
for method in "ABCD":
    for size in (7, 3):
        ref, ps = new(42)
        disable(ref)
        opt = t.optim.Adam(ps, lr=0.0001, foreach=False)
        obj = setup(42, method, 0.0001)
        disable(obj[0])
        step.number = 0
        c = None if method == "A" else 0.2
        d = 0.01 if method == "D" else None
        for j in range(2):
            gs = []
            for x, m, y in zip(*ds):
                loss = nn.functional.cross_entropy(
                    ref(input_ids=x[None], attention_mask=m[None]).logits, y[None]
                )
                gs.append(flat(t.autograd.grad(loss, ps)))
            G = t.stack(gs)
            z = t.randn_like(G[0]) if j else t.zeros_like(G[0])
            u = G.mean(0)
            if c:
                scale = 1
                if d:
                    scale = (
                        d
                        if not j
                        else (
                            flat(opt.state[p]["exp_avg_sq"] for p in ps) / 0.001
                        ).sqrt()
                        + d
                    )
                h = G / scale
                u = (
                    scale
                    * (
                        (h * (c / h.norm(dim=1, keepdim=True)).clamp_max(1)).sum(0)
                        + c * z
                    )
                    / 7
                )
            for p, v in zip(ps, u.split([p.numel() for p in ps])):
                p.grad = v.view_as(p)
            opt.step()
            step(obj, t.arange(7, device="cuda"), ds, size, c, d, z)
            t.testing.assert_close(
                flat(p.grad for p in obj[1]), u, atol=1e-10, rtol=1e-6
            )
            t.testing.assert_close(flat(obj[1]), flat(ps), atol=1e-9, rtol=1e-6)
        print(method, size, "passed")
y = data("train")[2]
rng = np.random.default_rng(42)
val = np.concatenate(
    [rng.choice(np.where(y.numpy() == i)[0], 1500, replace=False) for i in range(4)]
)
train = np.setdiff1d(np.arange(len(y)), val)
assert len(train) == 114000 and len(y) == 120000
np.savez(out / "split.npz", train=train, val=val)
files = {}
for line in (
    Path("../exp-1-correlated-noise-replay/inputs.sha256").read_text().splitlines()
):
    h, p = line.split()
    if "test" not in p:
        assert sha(Path(p)) == h
        files[p] = h
meta = dict(
    inputs=files,
    split=sha(out / "split.npz"),
    privacy=sha(out / "privacy.json"),
    git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    versions={k: pkg.version(k) for k in ["torch", "opacus", "transformers", "numpy"]},
    cuda=t.version.cuda,
    gpu=t.cuda.get_device_name(),
    model="bert-tiny eager frozen embeddings, 128 tokens",
    parameters=sum(p.numel() for p in ps),
    streams="init and fixed order independent generators seed, dropout +1000, noise +2000, validation numpy 42",
    adam=[0.9, 0.999, 1e-8],
    physical=512,
    workers_per_gpu=1,
    gpus=[0, 1, 2, 3],
    plan=sha(Path("plan.txt")),
    batch=512,
    epochs=3,
    tails=[336, 192],
    code={p.name: sha(p) for p in Path(".").glob("*.py")},
)
(out / "manifest.json").write_text(json.dumps(meta, indent=2))
