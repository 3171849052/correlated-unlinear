"""Extend the frozen 100-seed table using the archived CUDA stream."""

from design import out, o, np, json, sha, T, b, k, scale, beta, beta2, eps
from response import t, ema
from pathlib import Path

dest = Path(__file__).parent / "six"
dest.mkdir(exist_ok=True)
src = out / "r100" / "per_seed.csv"
R = 100


def iid(g, v, x):
    u = ema(x, beta)
    noisy = ema((g + x).square(), beta2)
    return t.stack(
        [
            q.cumsum(1).square().sum(0)
            for q in (u, u / (v.sqrt() + eps), u / (noisy.sqrt() + eps))
        ]
    )


def test():
    t.manual_seed(42)
    g, x = t.randn(2, 11, 12, dtype=t.double)
    g[0] = 0

    def calc(a, n):
        return iid(a, ema(a.square(), beta2), n)

    y = calc(g, x)
    t.testing.assert_close(y, sum(calc(a, n) for a, n in zip(g.chunk(3), x.chunk(3))))
    m = h = v = w = p = 0
    vals = []
    for i, (a, n) in enumerate(zip(g.T, x.T), 1):
        m = beta * m + (1 - beta) * a
        h = beta * h + (1 - beta) * (a + n)
        v = beta2 * v + (1 - beta2) * a.square()
        w = beta2 * w + (1 - beta2) * (a + n).square()
        u = (h - m) / (1 - beta**i)
        p = p + t.stack([u] + [u / ((d / (1 - beta2**i)).sqrt() + eps) for d in (v, w)])
        vals.append(p.square().sum(1))
    t.testing.assert_close(y, t.stack(vals, 1), rtol=1e-10, atol=1e-12)


def replay():
    test()
    meta = json.loads((out / "design.json").read_text())
    assert sha(o / "G.npy") == meta["archive"]["G.npy"]
    assert sha(src) == next(
        line.split()[0]
        for line in Path("exp2/SHA256SUMS").read_text().splitlines()
        if line.endswith("./" + str(src.relative_to("exp2")))
    )
    old = np.loadtxt(src, delimiter=",", skiprows=1).reshape(R, T, 7)
    assert (old[:, :, 0] == 20261218 + 1000 * np.arange(R)[:, None]).all()
    assert (old[:, :, 2] == np.arange(1, T + 1)).all() and (
        old[:, :, 1] == np.arange(T) // b + 1
    ).all()
    G = np.load(o / "G.npy", mmap_mode="r")
    blocks = []
    for block, i in enumerate(range(0, G.shape[1], 8192)):
        g = t.tensor(
            G[:, i : i + 8192].T.copy(), device=f"cuda:{block%4}", dtype=t.double
        )
        blocks.append((g, ema(g * g, beta2)))
    results = []
    for r in range(R):
        totals = [blocks[j][0].new_zeros(3, T) for j in range(4)]
        for block, (g, v) in enumerate(blocks):
            gen = t.Generator(device=g.device).manual_seed(int(old[r, 0, 0]) + block)
            x = t.randn(g.shape, device=g.device, dtype=t.double, generator=gen) * (
                scale * np.sqrt(k)
            )
            totals[block % 4] += iid(g, v, x)
        result = sum(a.cpu().numpy() for a in totals)
        np.testing.assert_allclose(result[0], old[r, :, 3], rtol=1e-13, atol=0)
        results.append(result)
        if r in (4, 19, 49, 99):
            print(r + 1, "paired seeds verified")
    data = np.concatenate([old, np.array(results)[:, 1:].transpose(0, 2, 1)], axis=2)
    assert np.isfinite(data).all() and data.min() >= 0
    np.save(dest / "paired.npy", data)


if __name__ == "__main__":
    replay()
