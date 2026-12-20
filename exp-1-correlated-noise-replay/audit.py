from gate import *
from response import *

T, B, k = gate()
g = t.from_numpy(np.load(o / "G.npy"))
start, end = [
    t.load("../../models/coul/" + f + ".pt", map_location="cpu", weights_only=True)
    for f in ("initial", "final")
]
cfg = json.loads((o / "config.json").read_text())


def flat(state):
    return t.cat([state[0][name].flatten() for name, _ in cfg["parameters"]])


def moments(key):
    return t.cat([item[key].flatten() for item in end[1]["state"].values()])


assert not start[1]["state"]
p = flat(start)
opt = t.optim.Adam([p], lr=lr)
for r in g:
    p.grad = r
    opt.step()
for key in ("exp_avg", "exp_avg_sq"):
    a = opt.state[p][key]
    b = moments(key)
    print(key, "maximum absolute deviation", float(abs(a - b).max()))
    t.testing.assert_close(a, b, atol=1e-8, rtol=1e-4)
print("final parameters max absolute deviation", float((p - flat(end)).abs().max()))
t.testing.assert_close(p, flat(end), atol=2e-6, rtol=1e-5)
v = t.zeros_like(p, dtype=t.double)
for r in g:
    v = 0.999 * v + 0.001 * r.double().square()
print(
    "v final float32 vs float64 max relative error",
    float(((v - moments("exp_avg_sq")).abs() / v.clamp_min(1e-300)).max()),
)
# Check near-zero, zero and ordinary coordinates with independent recursions.
i = t.cat([g[0].abs().argsort()[:128], t.arange(0, len(p), 4096)])
a = g[:, i].T.double()
t.manual_seed(423)
z = t.randn_like(a)
for d in np.load(o / "mf.npz")["D"]:
    x = z @ t.tensor(d.T)
    y, u, h1, h2, h3 = response(a, x, True)

    def direct(a):
        m = v = p = 0
        ps = []
        for j, r in enumerate(a.T, 1):
            m = m * 0.9 + 0.1 * r
            v = v * 0.999 + 0.001 * r * r
            p = p - lr * (m / (1 - 0.9**j)) / ((v / (1 - 0.999**j)).sqrt() + 1e-8)
            ps.append(p)
        return t.stack(ps, 1)

    ref = direct(a + x) - direct(a)
    print("true response maximum error", float(abs(y - ref).max()))
    t.testing.assert_close(y, ref, rtol=1e-9, atol=1e-13)
    # Dual coefficients from squaring the root and multiplying the quotient.
    m = v = n = w = q = first = second = 0
    J = a[:, 0] != 0
    for j, (r, s) in enumerate(zip(a[J].T, x[J].T), 1):
        m = 0.9 * m + 0.1 * r
        n = 0.9 * n + 0.1 * s
        v = 0.999 * v + 0.001 * r * r
        w = 0.999 * w + 0.002 * r * s
        q = 0.999 * q + 0.001 * s * s
        root = (v / (1 - 0.999**j)).sqrt()
        r1 = w / (1 - 0.999**j) / (2 * root)
        r2 = (q / (1 - 0.999**j) - r1 * r1) / (2 * root)
        d0 = root + 1e-8
        f0 = m / (1 - 0.9**j) / d0
        f1 = (n / (1 - 0.9**j) - f0 * r1) / d0
        f2 = -(f0 * r2 + f1 * r1) / d0
        first = first - lr * f1
        second = second - lr * f2
    for predicted, actual in [(u[J, -1], first), ((h1 + h2 + h3)[J, -1], second)]:
        print(
            "coefficient relative L2 error",
            float((predicted - actual).norm() / actual.norm()),
        )
        assert (predicted - actual).norm() < 1e-9 * actual.norm()
