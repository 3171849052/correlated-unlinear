import numpy as np
import torch


def validate(apply, match):
    rng = np.random.default_rng(17)
    g, y = rng.normal(size=(2, 705, 9))
    A = np.eye(705) + np.tril(rng.normal(size=(705, 705)) * 0.01, -1)
    L = np.linalg.inv(A)
    x = (L / np.linalg.norm(L, axis=1)[:, None]) @ y
    tensor = lambda a: torch.tensor(a.copy(), device="cuda")
    errors = {}

    def check(name, a, b):
        errors[name] = float(np.max(abs(a - b)))
        np.testing.assert_allclose(a, b, rtol=1e-11, atol=1e-12)

    check(
        "matched",
        match(
            tensor(A),
            tensor(y.T),
            0.3,
            tensor(1 / np.linalg.norm(L, axis=1)[:, None] / 0.3),
        )
        .cpu()
        .numpy(),
        x,
    )

    def calc(s):
        return apply(*(tensor(a[:, s]) for a in (g, x, y)), True).cpu().numpy()

    out = calc(slice(None))
    ref = []
    for d in [None, 0, 0.1, 0.01, 0.0001, 0.000001, 0.00000001]:
        for noise in [y, x]:
            m = v = 0
            rows = []
            for i, xi in enumerate(noise):
                z = xi
                if d:
                    z = xi * (d + (np.sqrt(v / (1 - 0.999**i)) if i else 0))
                m = 0.9 * m + 0.1 * z
                w = m / (1 - 0.9 ** (i + 1))
                if d is not None:
                    v = 0.999 * v + 0.001 * (g[i] + z) ** 2
                    w = w / (np.sqrt(v / (1 - 0.999 ** (i + 1))) + 1e-8)
                rows.append([w, z, m, v + np.zeros_like(z)])
            w, zs, ms, vs = np.array(rows).transpose(1, 0, 2)
            parts = []
            prefix = np.vstack([np.zeros(9), w.cumsum(0)])
            for s in (0, 10, 50, 235, 470):
                parts.append(w[s:].cumsum(0))
                errors["prefix"] = max(
                    errors.get("prefix", 0),
                    float(abs(parts[-1] - (prefix[s + 1 :] - prefix[s])).max()),
                )
            ref.append(np.vstack(parts + [zs, ms, vs]))
    assert errors["prefix"] < 1e-12
    ref = np.array(ref)
    for name, a, b in [
        ("local", 0, 2760),
        ("z", 2760, 3465),
        ("m", 3465, 4170),
        ("v", 4170, 4875),
    ]:
        check(name, out[:, a:b], ref[:, a:b])
    check(
        "first", out[:, [0, 705, 1400, 2055, 2525]], ref[:, [0, 705, 1400, 2055, 2525]]
    )
    check(
        "blocks",
        (out**2).sum(2),
        sum((calc(s) ** 2).sum(2) for s in (slice(4), slice(4, None))),
    )
    return errors
