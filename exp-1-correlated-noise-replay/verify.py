from gate import *
import pandas as pd

T, B, k = gate()
p = json.loads((o / "privacy.json").read_text())
assert p["hash"] == sha(o / "mf.npz")
from opacus.accountants.analysis.rdp import get_privacy_spent

q = np.arange(11, 2001) / 10
eps, alpha = get_privacy_spent(orders=q, rdp=q / 2 / p["multiplier"] ** 2, delta=1e-5)
assert eps <= 3 and np.isclose(eps, p["epsilon"])
print("RDP", eps, alpha)
r = o / "r20"
a = pd.read_csv(r / "samples.csv.gz")
assert (
    len(a) == 20 * 2 * T and np.isfinite(a.select_dtypes(include=np.number)).all().all()
)
assert not a.duplicated(["rep", "step", "mechanism"]).any()
b = pd.read_csv(r / "trajectory.csv", index_col=0)
d = a.groupby("mechanism").adam_all.sum()
assert np.isclose(d.MF / d.IID, b.estimate.adam_all)
assert np.isclose(b.estimate.Ltotal, b.estimate[["L1", "L2", "Lh"]].sum())
for col, parts in [
    ("second", a.a + a.b + a.c + 2 * (a.ab + a.ac + a.bc)),
    ("adam", a.first + a.second + a.high + 2 * (a.cross12 + a.cross1h + a.cross2h)),
]:
    err = (parts - a[col]).abs() / (a.a + a.b + a.c + a.high + a.first)
    print(col, "max residual relative to component scale", err.max())
    assert err.max() < 1e-12
print("verified", len(a), "rows")
