import matrix as m, torch as t
from pipeline import check

check()
m.init(12)
t.manual_seed(42)
a = m.base
e = t.randn(12, 100000)
z = a @ e
h = 0
for i, y in enumerate(z):
    h = 0.9 * h + 0.1 * y
    assert t.allclose(h / (1 - 0.9 ** (i + 1)), m.H[i] @ z)
assert (
    t.equal(m.forget(0), m.I)
    and t.equal(m.forget(1), m.S)
    and t.equal(m.S @ m.forget(0), m.S)
)
for g in m.cfg["grid"]["C"]:
    y = 0
    for i, r in enumerate(a):
        y = g * y + r
        assert t.allclose(y, (m.forget(g) @ a)[i])
for k in [1, 10, 12]:
    assert t.allclose(
        m.window(k) @ z[:, :8],
        t.stack([z[i : i + k, :8].sum(0) for i in range(13 - k)]),
    )
for n in ["A", "B0.3", "C0.99", "D-2", "E0", "F99"]:
    w = m.workload(n)
    v = (w @ z).square().sum(0)
    assert abs(v.mean() - (w @ a).square().sum()) < 5 * v.std() / len(v) ** 0.5
    if n[0] in "BD":
        r = m.effective(m.I)[0]
        pairs = (
            [(0.7, m.S @ m.H), (0.3, m.H)]
            if n[0] == "B"
            else [(k**-2, m.window(k) @ m.H) for k in [1, 10]]
        )
        assert t.allclose(
            (w @ r).square().sum(),
            sum(p * (q @ r).square().sum() / (q @ a).square().sum() for p, q in pairs)
            / sum(p for p, _ in pairs),
        )
assert t.allclose(z[4], a[4] @ e) and not t.allclose(z[4], a[4, 4] * e[4])
m.audit(m.C0, a, m.sens(m.C0).max())
from opacus.accountants import RDPAccountant

r = RDPAccountant()
r.step(noise_multiplier=float(m.np.load("base633.npz")["lam"]), sample_rate=1.0)
print(r.get_epsilon(delta=1e-5))
assert r.get_epsilon(delta=1e-5) <= 3
print("PASS")
