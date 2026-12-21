"""Independent checks on the saved results, including one paired bootstrap."""

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

p = Path(sys.argv[1])
cfg = json.loads((p / "manifest.json").read_text())


def read(name):
    return pd.read_csv(p / (name + ".csv"), float_precision="round_trip")


r = read("ratios")
c = read("checkpoints")
assert len(c) == 203 and not c.duplicated(["method", "start", "step"]).any()
assert np.isfinite(c.select_dtypes("number")).all().all()
assert (c.low <= c.high).all() and (c.relative_low <= c.relative_high).all()
assert (r.step - r.start + 1 == r.length).all()
assert np.array_equal(r.mf / r.iid, r.ratio)
for (s, m), frame in r.groupby(["start", "method"]):
    assert np.array_equal(frame.step, np.arange(s, 706))
for name, field, value in [
    ("matched_length", "length", 235),
    ("final_step", "step", 705),
]:
    table = read(name).set_index("start")
    for method in table.columns:
        subset = r[(r.method == method) & (r[field] == value)]
        assert np.array_equal(table[method], subset.ratio)
energies = read("absolute_energy")
assert len(energies) == 70
assert np.array_equal(
    energies.mf / energies.iid,
    energies.merge(r, on=["start", "step", "method"], validate="many_to_one").ratio,
)
# Explicitly expand bootstrap counts into paired seed indices.
counts = np.random.default_rng(cfg["bootstrap"]).multinomial(
    100, [0.01] * 100, size=10000
)
idx = np.repeat(np.tile(np.arange(100), 10000), counts.ravel()).reshape(10000, 100)
a = np.stack([np.load(p / f"{s}.npy")[:, 2055 + 234] for s in cfg["seeds"]])


def ratios(i):
    return a[idx, i + 1].mean(1) / a[idx, i].mean(1)


point = c[(c.start == 236) & (c.length == 235) & (c.method == "STP 1e-6")].iloc[0]
x = ratios(10)
ci = np.quantile([x, x / ratios(0)], [0.025, 0.975], axis=1)
target = np.array([[point.low, point.relative_low], [point.high, point.relative_high]])
np.testing.assert_allclose(ci, target, rtol=1e-12, atol=0)
file = p / "checks.json"
checks = json.loads(file.read_text())
checks.update(
    bootstrap_audit_max_relative=float(abs(ci / target - 1).max()),
    bootstrap_audit_rtol=1e-12,
    table_consistency=True,
    first_atol=1e-12,
)
file.write_text(json.dumps(checks, indent=2))
