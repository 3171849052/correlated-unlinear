from gate import *
from response import *
import sys, time

start = time.time()
rank, R = map(int, sys.argv[1:])
t.cuda.set_device(rank)
T, B, k = gate()
tests()
p = json.loads((o / "privacy.json").read_text())
assert p["stage1"] == sha(o / "stage1_acceptance.json") and p["hash"] == sha(
    o / "mf.npz"
)
G = np.load(o / "G.npy", mmap_mode="r")
D = t.tensor(np.load(o / "mf.npz")["D"], device="cuda")
assert len(G) == T
total = 0
bias = 0
# Stratify by corrected initial second moment, retaining the entire regular set.
cuts = np.array([0.0, 1e-20, 1e-16, 1e-12, 1e-8, np.inf])
group = np.searchsorted(cuts, G[0].astype(float) ** 2, side="left")
strata = t.zeros((2, len(cuts), 2), device="cuda", dtype=t.double)
for block, i in enumerate(range(0, G.shape[1], 8192)):
    if block % 4 != rank:
        continue
    g = t.tensor(G[:, i : i + 8192].T.copy(), device="cuda", dtype=t.double)
    v = ema(g * g, 0.999)
    assert t.isfinite(v).all() and (v[g[:, 0] != 0] > 0).all()
    mask = t.tensor(
        (group[i : i + 8192, None] == np.arange(len(cuts))).T,
        device="cuda",
        dtype=t.double,
    )
    sums = [0, 0]
    for rep in range(R):
        generator = t.Generator(device="cuda").manual_seed(
            20261218 + 1000 * rep + block
        )
        z = t.randn(g.shape, device="cuda", dtype=t.double, generator=generator)
        for j, x in enumerate((z * D[0, 0, 0], z @ D[1].T)):
            vals, vec = metrics(g, x)
            if isinstance(total, int):
                names = list(vals)
                total = t.zeros((R, 2, len(names), T), device="cuda", dtype=t.double)
            total[rep, j] += t.stack(list(vals.values()))
            sums[j] = sums[j] + vec
            strata[j] += mask @ vec.square().sum(-1).T
    bias = bias + t.stack([s.square().sum(1) for s in sums])
    t.cuda.synchronize()
    print(block, round(time.time() - start, 2), t.cuda.max_memory_allocated())
assert t.isfinite(total).all() and t.isfinite(bias).all()
np.savez(
    o / f"block{rank}_{R}.npz",
    data=total.cpu().numpy(),
    names=names,
    strata=strata.cpu().numpy() / R,
    cuts=cuts,
    counts=np.bincount(group, minlength=len(cuts)),
    sumsq=bias.cpu().numpy(),
)
