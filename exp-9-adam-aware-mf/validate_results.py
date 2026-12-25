"""Independent consistency checks for the released tables."""

from pipeline import *
import pandas as pd
import math

M = manifest()
sel = locked(M)
v = pd.read_csv("validation.csv")
m = pd.read_csv("matrix_metrics.csv").set_index("name")
g = pd.read_csv("test_by_seed.csv")
b = pd.read_csv("paired_summary.csv")
d = pd.read_csv("diagnostics.csv")
a = pd.read_csv("epochs.csv")
assert len(v) == len(names) and len(g) == 35 and len(b) == 14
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
    assert row.key == k and math.isclose(row.raw_sum_ratio, row.Lratio, rel_tol=1e-8)
    assert math.isclose(row.mean_ratio, row.ratio, rel_tol=1e-8)
    assert math.isclose(row.start1, row.noise, rel_tol=1e-8)
    assert math.isclose(row.before_bias_share + row.before_variance_share, 1)
    assert math.isclose(row.after_bias_share + row.after_variance_share, 1)
    if n[0] in "ACD":
        col = dict(A="normalized", C="uneven", D=None)[n[0]]
        if col:
            assert row[col] <= m.loc["mf", col] + 1e-12
for j, opts in groups.items():

    def order(n):
        r = v[v.name == n].iloc[0]
        return (-r.accuracy, r.loss, n != "mf", names.index(n))

    assert min(opts, key=order) == sel["local"][j]
    assert min(opts + ["mf"], key=order) == sel["choices"][j]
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
print("PASS", v.key.nunique(), g.key.nunique() * 5, len(d))
