import matrix as m, torch as t

m.init(12)
t.manual_seed(43)
I, S = m.I, m.S
A = m.base
assert t.allclose(m.effective(I)[0], I * 3**0.5)
assert t.allclose(m.effective(5 * m.C0)[0], A)
assert t.allclose(A, A.tril()) and (A @ m.C0 / m.sens(m.C0).max() - I).norm() < 1e-8
assert abs(m.loss(A, 0, 16)[0] / m.R[0] - 1) < 1e-10
x = (I * 0.1 + t.randn(12, 12) * 0.08).requires_grad_()
d = t.randn_like(x)
for j in range(6):

    def f(x):
        return m.loss(m.effective(m.strategy(x))[0], j, 16)[0] / m.R[j]

    grad = (t.autograd.grad(f(x), x)[0] * d).sum()
    fd = (f(x + 1e-6 * d) - f(x - 1e-6 * d)) / 2e-6
    print(j, grad, fd)
    assert t.allclose(grad, fd, atol=1e-6)
n = 200000
e = t.randn(12, n)
z = A @ e
assert abs((z[:, ::2] * z[:, 1::2]).mean(1) / (z.square().mean(1))).max() < 0.02
K = A @ A.T
assert (z @ z.T / n - K).norm() / K.norm() < 0.015
assert abs(K[4, 3]) > 0.01 and t.allclose(z[4], A[4, :5] @ e[:5])
assert abs((m.V @ z.square()).var(1).sum() / (2 * m.R[2]) - 1) < 0.02
assert abs((S @ z).square().sum() / n / m.R[0] - 1) < 0.015
v = 0
for g in m.G.T[:, :, None]:
    D = 1 / ((m.V @ (g.square() + m.sig**2 * K.diag()[:, None])).sqrt() + 1e-8)
    v += (S @ (D * (m.H @ (g + m.sig * z)) - m.u(g))).square().sum() / n / 9
assert abs(v / m.R[5] - 1) < 0.015
print("PASS")
# Direct centering and nonlinear response on a small held-out sample.
r = t.Generator().manual_seed(82)
eps = t.randn(12, 128, generator=r)
noise = m.sig * A @ t.cat([eps, -eps], 1)
direct = identity = 0
for g in m.G.T[:, :, None]:
    direct += (S @ (m.u(g + noise) - m.u(g))).square().sum() / 9 / 256
    identity += (S @ ((g + noise) - g)).square().sum() / 9 / 256
a, parts = m.loss(A, 3, 128)
assert t.allclose(direct, a) and t.allclose(direct, parts["bias"] + parts["center"])
assert t.allclose(identity, (S @ noise).square().sum() / 256)
for j in [1, 2, 3, 5]:
    assert (
        (1 - 0) * m.loss(A, 0, 16)[0] / m.R[0] + 0 * m.loss(A, j, 16)[0] / m.R[j]
    ).item() == 1
print("Response PASS")
