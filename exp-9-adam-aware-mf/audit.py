import matrix as m, torch as t, numpy as np, hashlib

for f, d in m.cfg["inputs"].items():
    assert hashlib.sha256(open(f, "rb").read()).hexdigest() == d
m.init(12)
t.manual_seed(218)
for alpha in (0, 0.25, 0.5, 0.75, 1):
    c, b = m.frac(alpha)
    a, s = m.effective(c)
    m.audit(c, a, s)
    assert t.allclose(m.effective(c * 10)[0], a)
    assert t.allclose(a, s * b)
    if alpha == 0:
        assert t.equal(b, m.I)
    if alpha == 1:
        assert t.equal(m.S @ b, m.I)
    if alpha == 0.5:
        assert t.allclose(c @ c, m.S)
x = (t.randn(12, 12) * 0.04).requires_grad_()
d = t.randn_like(x)
for j in "ABCD":

    def f(x):
        return m.objective(m.effective(m.strategy(x))[0], j)

    v = (t.autograd.grad(f(x), x)[0] * d).sum()
    fd = (f(x + 1e-6 * d) - f(x - 1e-6 * d)) / 2e-6
    print(j, v, fd)
    assert t.allclose(v, fd, atol=1e-6)
a = m.base
z = m.sig * a @ t.randn(12, 100000)
assert (z @ z.T / 100000 - m.sig**2 * a @ a.T).norm() / (
    m.sig**2 * a @ a.T
).norm() < 0.02
assert (
    abs(m.linear(m.prec(a)[:, None] * (m.H @ z)) / 100000 / m.objective(a, "A") - 1)
    < 0.02
)
m.init(633)
a = m.effective(m.I)[0]
assert (
    abs(float(m.linear(a) / m.linear(m.base)) - 39.47) < 0.01
    and abs(float(a.square().sum() / m.base.square().sum()) - 0.2875) < 0.0001
)
data = np.load("split.npz")
assert np.array_equal(np.sort(np.r_[data["ids"], data["val"]]), np.arange(120000))
from opacus.accountants import RDPAccountant

r = RDPAccountant()
r.step(noise_multiplier=float(np.load("base633.npz")["lam"]), sample_rate=1.0)
print(r.get_epsilon(delta=1e-5))
assert r.get_epsilon(delta=1e-5) <= 3
print("PASS")
