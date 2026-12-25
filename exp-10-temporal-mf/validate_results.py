from pipeline import *
import pandas as pd

check()
M = manifest()
sel = locked(M)
v = pd.read_csv("validation.csv")
m = pd.read_csv("matrix_metrics.csv").set_index("name")
g = pd.read_csv("test_by_seed.csv")
b = pd.read_csv("paired_summary.csv")
d = pd.read_csv("diagnostics.csv")
a = pd.read_csv("epochs.csv")
assert len(v) == len(names) == 29 and len(g) == 55
assert len(g.drop_duplicates(["seed", "key"])) == g.key.nunique() * 5
assert d.groupby(["key", "seed"]).size().eq(633).all()
assert len(d) == 633 * (g.key.nunique() * 5 + v.key.nunique())
assert len(a) == len(d) // 211
assert (
    np.isfinite(d.select_dtypes("number")).all().all()
    and d.decomposition_error.max() < 1e-5
)
for n, k in M.items():
    row = m.loc[n]
    assert row.key == k and np.isclose(row.raw_sum_ratio, row.Lratio)
    assert np.isclose(row.mean_ratio, row.ratio)
    assert np.isclose(row.start1, row.noise)
    assert np.isclose(row.before_bias_share + row.before_variance_share, 1)
    assert np.isclose(row.after_bias_share + row.after_variance_share, 1)
    assert np.isclose(
        sum(row["raw_" + bnd] for bnd in ["low", "middle", "high"]), 633 * row["mean"]
    )
    assert np.isclose(row.J1_ratio, row.momentum_sum_ratio)
for j in "BCDE":

    def order(n):
        r = v[v.name == n].iloc[0]
        return (-r.accuracy, r.loss, names.index(n))

    assert min(groups[j], key=order) == sel["choices"][j]
x = g.pivot(index="seed", columns="method", values="accuracy") * 100
for r in b.itertuples():
    y = x[r.method] - x[r.baseline]
    assert np.allclose(
        [r.mean_pct, r.sd_pct, r.delta_pp, r.lower, r.upper, r.wins, r.ties, r.losses],
        [
            x[r.method].mean(),
            x[r.method].std(),
            y.mean(),
            y.mean() - 2.776 * y.sem(),
            y.mean() + 2.776 * y.sem(),
            sum(y > 0),
            sum(y == 0),
            sum(y < 0),
        ],
    )
assert np.allclose(g.accuracy * 7600, (g.accuracy * 7600).round())
assert np.allclose(v.accuracy * 12000, (v.accuracy * 12000).round())
assert b.primary.sum() == 1
result = dict(
    validation=v.key.nunique(),
    tests=g.key.nunique() * 5,
    steps=len(d),
    commit=cfg["commit"],
    protocol=sha("protocol.json"),
    selection=sha("selection.json"),
    files={str(p): sha(p) for p in sorted(Path(".").glob("*.csv"))},
)
Path("summary.json").write_text(json.dumps(result, indent=2, default=int))
print("PASS", v.key.nunique(), g.key.nunique() * 5, len(d))
