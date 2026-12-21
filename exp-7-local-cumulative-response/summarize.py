import hashlib
import json
from common import Path, sys, pd, np, starts, methods, read

p = Path(sys.argv[1])
cfg = json.loads((p / "manifest.json").read_text())
checks = json.loads((p / "checks.json").read_text())
seeds = cfg["seeds"]
assert len(set(seeds)) == len(seeds) == 100 and starts == cfg["starts"]
digests = "".join(
    f"{hashlib.sha256((p / name).read_bytes()).hexdigest()}  {name}\n"
    for name in (f"{s}.npy" for s in seeds)
)
checksum = p / "seeds.sha256"
if checksum.exists():
    assert checksum.read_text() == digests
data = np.stack([np.load(p / f"{s}.npy") for s in seeds])
assert data.shape == (100, 14, 2760) and np.isfinite(data).all() and data.min() > 0
iid, mf = data[:, ::2], data[:, 1::2]
u, v = mf.mean(0), iid.mean(0)
ratio = u / v
refpath = p / "exp6_reference.csv"
if not refpath.exists():
    old = read(next(Path("..").glob("exp-6*/fe54d262509740c0")), "ratios")
    old[old.kind.isin(["moment", "own"])][["step", "num", "delta", "ratio"]].to_csv(
        refpath, index=False
    )
ref = read(p, "exp6_reference")
assert np.array_equal(ref.step.values, np.tile(np.arange(1, 706), 6))
errors = abs(
    ratio[[0, 1, 2, 3, 4, 6], :705] / ref.ratio.values.reshape(6, 705) - 1
).max(1)
checks.update(
    raw_count=data.size,
    min_energy=float(data.min()),
    first_error=float(abs(ratio[:, 0] - 1).max()),
    exp6_curve_relative=dict(zip(methods[:5] + methods[-1:], errors.tolist())),
)
assert errors.max() < 1e-11 and checks["first_error"] < 1e-12
checksum.write_text(digests)
s = np.concatenate([np.full(706 - i, i) for i in starts])
t = np.concatenate([np.arange(i, 706) for i in starts])
df = pd.concat(
    [
        pd.DataFrame(
            dict(
                start=s,
                step=t,
                length=t - s + 1,
                method=m,
                iid=v[j],
                mf=u[j],
                ratio=ratio[j],
                relative=ratio[j] / ratio[0],
            )
        )
        for j, m in enumerate(methods)
    ],
    ignore_index=True,
)
assert len(df) == 19320 and not df.duplicated(["method", "start", "step"]).any()
assert np.isfinite(df[["ratio", "relative", "iid", "mf"]]).all().all()
df.to_csv(p / "ratios.csv", index=False)
mask = (t == 705) | np.isin(t - s + 1, [1, 10, 50, 100, 235])
weights = np.random.default_rng(cfg["bootstrap"]).multinomial(
    100, [0.01] * 100, size=10000
)


def resample(x):
    return weights @ x[:, :, mask].reshape(100, -1)


boot = resample(mf) / resample(iid)
cp = df[np.tile(mask, 7)].copy()
cp["low"], cp["high"] = np.quantile(boot, [0.025, 0.975], axis=0)
relative = boot.reshape(10000, 7, -1)
relative = relative / relative[:, :1]
cp["relative_low"], cp["relative_high"] = np.quantile(
    relative.reshape(10000, -1), [0.025, 0.975], axis=0
)
cp.sort_values(["start", "length"], kind="stable", inplace=True)
cp.to_csv(p / "checkpoints.csv", index=False)


def wide(frame, name, keys):
    frame.pivot(index=keys, columns="method", values="ratio")[methods].to_csv(
        p / (name + ".csv")
    )


wide(cp[cp.length <= 235], "lengths", ["start", "length"])
parts = []
for name, frame in [
    ("final_step", cp[cp.step == 705]),
    ("matched_length", cp[cp.length == 235]),
]:
    wide(frame, name, ["start"])
    parts.append(frame.assign(view=name))
pd.concat(parts)[["view", "start", "step", "method", "iid", "mf"]].to_csv(
    p / "absolute_energy.csv", index=False
)
checks.update(
    ratios=len(df),
    unique_keys=True,
    finite=True,
    lengths=[706 - i for i in starts],
    configurations=14,
    bootstrap=10000,
    checkpoints=len(cp),
)
(p / "checks.json").write_text(json.dumps(checks, indent=2))

# Paired comparisons at both reporting horizons. Positive distance differences
# mean STP 1e-6 lies closer to 1e-8 than to 1e-4 on the original ratio scale.
draws = boot.reshape(10000, 7, -1)
contrasts = []
for view, select in [("matched_length", (t - s + 1) == 235), ("final_step", t == 705)]:
    samples = draws[:, :, select[mask]]
    observed = ratio[:, select]
    for i, start in enumerate(starts):

        def contrast(label, values, point):
            lo, hi = np.quantile(values, [0.025, 0.975])
            contrasts.append(
                dict(
                    view=view,
                    start=start,
                    comparison=label,
                    estimate=point,
                    low=lo,
                    high=hi,
                )
            )

        def distance(x):
            return abs(x[5] - x[4]) - abs(x[5] - x[6])

        contrast(
            "distance_difference",
            distance(samples[:, :, i].T),
            distance(observed[:, i]),
        )
        if i:
            contrast(
                "Adam_minus_start1",
                samples[:, 1, i] - samples[:, 1, 0],
                observed[1, i] - observed[1, 0],
            )
        best = 2 + observed[2:, i].argmin()
        for other in range(2, 7):
            if other != best:
                contrast(
                    methods[other] + " minus " + methods[best],
                    samples[:, other, i] - samples[:, best, i],
                    observed[other, i] - observed[best, i],
                )
pd.DataFrame(contrasts).to_csv(p / "contrasts.csv", index=False)
