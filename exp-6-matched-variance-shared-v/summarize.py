from replay import *
import sys

dest = Path(sys.argv[1])
manifest = json.loads((dest / "manifest.json").read_text())
seeds = manifest["config"]["seeds"]
data = np.stack([np.load(dest / f"{s}.npy") for s in seeds])
assert data.shape == (100, 27, 705) and np.isfinite(data).all() and data.min() > 0
groups = [3, 5, 4, 6, 11, 2, 1] + [7, 9, 8, 10, 12] * 4
labels = ["none"] * 7 + list(np.repeat(["1e-1", "1e-2", "1e-4", "1e-8"], 5))
df = pd.DataFrame(
    dict(
        seed=np.repeat(seeds, 27 * 705),
        step=np.tile(np.arange(1, 706), 2700),
        group=np.tile(np.repeat(groups, 705), 100),
        delta=np.tile(np.repeat(labels, 705), 100),
        energy=data.ravel(),
    )
)
assert not df.duplicated(["seed", "step", "group", "delta"]).any()
df.to_parquet(dest / "responses.parquet", index=False)
base = pd.read_csv(six, float_precision="round_trip").values.reshape(100, 705, 9)
prev = np.load(old / "replay.npy")
original = np.zeros_like(data)
original[:, [5, 6, 0, 1, 2, 3]] = base[:, :, [4, 3, 6, 5, 8, 7]].transpose(0, 2, 1)
for i in range(4):
    original[:, 7 + i * 5 : 11 + i * 5] = (
        prev[:, :, 2 * i : 2 * i + 2].transpose(0, 2, 1, 3).reshape(100, 4, 705)
    )
idx = [i for i, g in enumerate(groups) if g in (1, 5, 6, 9, 10)]
iid = abs(data[:, idx] / original[:, idx] - 1)
steps = [0, 234, 469, 704]
weights = np.random.default_rng(20261221).multinomial(100, [0.01] * 100, size=10000)
rows = []
points = []
oldcsv = pd.read_csv(old / "ratios.csv", float_precision="round_trip")


def interval(x, y):
    return np.quantile(
        (weights @ x[:, steps]) / (weights @ y[:, steps]), [0.025, 0.975], axis=0
    )


for n, d in [(5, 6)] + [
    (i + a, i + b) for i in [0, 7, 12, 17, 22] for a, b in [(0, 1), (2, 3), (4, 3)]
]:
    x, y = data[:, n], data[:, d]
    u, v = x.mean(0), y.mean(0)
    ratio = u / v
    lo, hi = interval(x, y)
    five = flo = fhi = None
    if groups[n] not in (11, 12):
        X, Y = original[:, n], original[:, d]
        five = X.mean(0) / Y.mean(0)
        flo, fhi = interval(X, Y)
        key = {2: "R_m", 3: "R_c", 4: "R_n", 7: "R_stp_c", 8: "R_stp_n"}[groups[n]]
        check = oldcsv[
            oldcsv.delta == (float(labels[n]) if n >= 7 else 0.1)
        ].sort_values("step")
        np.testing.assert_allclose(five, check[key], rtol=1e-12)
    frame = pd.DataFrame(
        dict(
            step=np.arange(1, 706),
            kind={
                2: "moment",
                3: "clean",
                4: "own",
                11: "shared",
                7: "clean",
                8: "own",
                12: "shared",
            }[groups[n]],
            delta=labels[n],
            num=groups[n],
            den=groups[d],
            mf=u,
            iid=v,
            ratio=ratio,
            exp5=five,
        )
    )
    rows.append(frame)
    points.append(
        frame.iloc[steps].assign(low=lo, high=hi, exp5_low=flo, exp5_high=fhi)
    )
ratios = pd.concat(rows)
assert len(ratios) == 11280 and not ratios.duplicated(["step", "num", "delta"]).any()
ratios.to_csv(dest / "ratios.csv", index=False)
cp = pd.concat(points)
cp.to_csv(dest / "checkpoints.csv", index=False)
print(cp[cp.step == 705][["kind", "delta", "ratio", "low", "high", "exp5"]])
V = pd.read_csv(dest / "variance.csv")
L = np.linalg.inv(np.load(Afile)["C"])
unit = L / np.linalg.norm(L, axis=1)[:, None]


def corr(X):
    C = X @ X.T
    return C / np.sqrt(np.outer(C.diagonal(), C.diagonal()))


errors = dict(
    reference=(test(), 1e-12),
    iid=(iid.max(), 1e-9),
    first=(abs(cp[cp.step == 1].ratio - 1).max(), 1e-9),
    variance=(abs(V.matched - 1).max(), 1e-12),
    unit=(abs((unit**2).sum(1) - 1).max(), 1e-12),
    correlation=(abs(corr(L) - corr(L * V.a.values[:, None])).max(), 1e-12),
)
checks = {
    k: dict(max_error=float(x), limit=l, passed=bool(x < l))
    for k, (x, l) in errors.items()
}
checks.update(
    rows=[len(df), len(ratios), len(cp)],
    unique=True,
    positive_finite=True,
    split=True,
    identity=True,
    iid_isolation=True,
    exp5_rtol=1e-12,
    failures=[k for k, (x, l) in errors.items() if x >= l],
)
(dest / "checks.json").write_text(json.dumps(checks, indent=2))
assert not checks["failures"]
