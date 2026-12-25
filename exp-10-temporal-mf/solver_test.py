from solver import *

m.init(12)
t.manual_seed(20)
for n in ["A", "B0", "B1", "C0.99", "D1", "E0.98", "FH"]:
    h = Gram(n, m.workload(n), "cpu")
    x = m.C0.T @ m.C0
    x, y = h.retract(h.proj(x, 1))
    g = h.gradient(x, y)
    if not h.relax:
        xx, yy = h.retract(h.proj(x - 1e-5 * g, 1))
        a, b = h.retract(h.proj(x + 1e-5 * g, 1))
        diff = inner(h.g, b - yy) / 2e-5
        assert t.allclose(diff, inner(g, g), rtol=1e-4, atol=1e-8), (
            n,
            diff,
            inner(g, g),
        )
    else:
        z = h.proj(x + 0.001 * t.randn_like(x).tril().add(t.eye(12)), 1)
        v = h.proj(x + 0.001 * t.eye(12), 1)
        assert v[h.idx].abs().sum((1, 2)).max() < 1 + 1e-8
    print(n, "PASS")
