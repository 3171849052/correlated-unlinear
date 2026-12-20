"""Optional independent, heteroskedastic control with MF's marginal variances."""

from gate import *
from response import *
import sys
import pandas as pd

R = 20
T, B, k = gate()
path = o / "r20"
assert (path / "trajectory.csv").exists()
K = np.load(o / "mf.npz")["K"][1]
if len(sys.argv) > 1:
    rank = int(sys.argv[1])
    t.cuda.set_device(rank)
    std = t.tensor(K.diagonal().copy(), device="cuda").sqrt()
    G = np.load(o / "G.npy", mmap_mode="r")
    results = t.zeros(R, 2, T, device="cuda", dtype=t.double)
    for block, i in enumerate(range(0, G.shape[1], 8192)):
        if block % 4 != rank:
            continue
        g = t.tensor(G[:, i : i + 8192].T.copy(), device="cuda", dtype=t.double)
        for rep in range(R):
            gen = t.Generator(device="cuda").manual_seed(20261218 + 1000 * rep + block)
            x = t.randn(g.shape, device="cuda", dtype=t.double, generator=gen) * std
            y = response(g, x)[0]
            results[rep, 0] += lr**2 * x.cumsum(-1).square().sum(0)
            results[rep, 1] += y.square().sum(0)
    np.save(path / f"matched{rank}.npy", results.cpu().numpy())
else:
    df = pd.read_csv(path / "samples.csv.gz")
    matched = sum(np.load(path / f"matched{i}.npy") for i in range(4))
    assert np.isfinite(matched).all()
    pd.DataFrame(
        matched.mean(0).T, columns=["sgd_all", "adam_all"], index=np.arange(1, T + 1)
    ).to_csv(path / "matched.csv", index_label="step")
    mf = df[df.mechanism == "MF"].groupby("rep")[["sgd_all", "adam_all"]].sum().values
    control = matched.sum(-1)
    weights = np.random.default_rng(42).multinomial(R, np.ones(R) / R, 10000)
    print("MF / independent matched variance, SGD and Adam")
    print(mf.mean(0) / control.mean(0))
    print(np.quantile((weights @ mf) / (weights @ control), [0.025, 0.975], axis=0))
