import torch as t

lr = 5e-5


def ema(x, beta):
    # Layout coordinates x time. Bias corrected, zero initial state.
    p = beta ** t.arange(1, x.size(-1) + 1, dtype=x.dtype, device=x.device)
    return (x / p).cumsum(-1) * ((1 - beta) * p / (1 - p))


def response(g, x, check=False):
    m = ema(g, 0.9)
    v = ema(g * g, 0.999)
    h = ema(x, 0.9)
    w = ema(2 * g * x, 0.999)
    q = ema(x * x, 0.999)
    noisy = ema((g + x) ** 2, 0.999)
    if check:
        t.testing.assert_close(noisy, v + w + q)
        t.testing.assert_close(ema(g + x, 0.9), m + h)
    r = v.sqrt()
    f = 1 / (r + 1e-8)
    true = (-lr * ((m + h) / (noisy.sqrt() + 1e-8) - m * f)).cumsum(-1)
    J = v[:, :1] > 0
    # Derivatives evaluated only for the fixed regular set. Mask contributions elsewhere.
    safe = t.where(J, r, 1.0)
    fp = t.where(J, -0.5 * f * f / safe, 0.0)
    fpp = -fp * (f / safe + 0.5 / safe.square())
    first = (-lr * (h * f * J + m * fp * w)).cumsum(-1)
    a = (-lr * m * fp * q).cumsum(-1)
    b = (-0.5 * lr * m * fpp * w.square()).cumsum(-1)
    c = (-lr * h * fp * w).cumsum(-1)
    return true, first, a, b, c


def metrics(g, x):
    true, u, a, b, c = response(g, x)
    j = g[:, :1] != 0
    y = true * j
    s = x.cumsum(-1)
    v = a + b + c
    h = y - (u + v)

    def sq(z):
        return z.square().sum(0)

    def dot(x, y):
        return (x * y).sum(0)

    values = dict(
        input=sq(s),
        sgd=lr**2 * sq(s * j),
        sgd_all=lr**2 * sq(s),
        adam_all=sq(true),
        adam=sq(y),
        first=sq(u),
        second=sq(v),
        le2=sq(u + v),
        high=sq(h),
        err1=sq(y - u),
        a=sq(a),
        b=sq(b),
        c=sq(c),
        ab=dot(a, b),
        ac=dot(a, c),
        bc=dot(b, c),
        cross12=dot(u, v),
        cross1h=dot(u, h),
        cross2h=dot(v, h),
        excluded=sq(true * (~j)),
    )
    return values, t.stack([v, true])


def tests():
    t.manual_seed(42)
    g = t.rand(16, 12, dtype=t.double) + 0.2
    x = t.randn_like(g)
    y, u, a, b, c = response(g, x, True)

    def direct(z):
        m = v = p = 0
        rows = []
        for i, r in enumerate(z.T, 1):
            m = 0.9 * m + 0.1 * r
            v = 0.999 * v + 0.001 * r * r
            p = p - lr * m / (1 - 0.9**i) / ((v / (1 - 0.999**i)).sqrt() + 1e-8)
            rows.append(p)
        return t.stack(rows, 1)

    p = direct(g)
    t.testing.assert_close(y, direct(g + x) - p)
    d = 0.0001
    plus, minus = direct(g + d * x), direct(g - d * x)
    t.testing.assert_close(u, (plus - minus) / (2 * d), atol=1e-10, rtol=1e-5)
    t.testing.assert_close(
        a + b + c, (plus + minus - 2 * p) / (2 * d * d), atol=1e-10, rtol=1e-4
    )
    h = y - u - (a + b + c)
    t.testing.assert_close(
        y * y,
        u * u
        + (a + b + c) ** 2
        + h * h
        + 2 * (u * (a + b + c) + u * h + (a + b + c) * h),
    )
    g[0] = 0
    g[1] *= 1e-22
    z, f, *terms = response(g, x * 100, True)
    assert all(t.isfinite(r).all() and not r[0].any() for r in [f, *terms])
    t.testing.assert_close(z, direct(g + x * 100) - direct(g))
    print("Adam tests passed")


if __name__ == "__main__":
    tests()
