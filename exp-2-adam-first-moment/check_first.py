"""Reconstruct the largest group-4 first step directly, without EMA."""

from design import out, o, np, json, scale, eps, T
import torch as t

folder = max(out.glob("r[0-9]*"), key=lambda f: int(f.name[1:]))
rows = np.loadtxt(folder / "per_seed.csv", delimiter=",", skiprows=1)[::T]
row = rows[rows[:, -1].argmax()]
G = np.load(o / "G.npy", mmap_mode="r")
s = json.loads((out / "design.json").read_text())["s_M"]
c = np.load(out / "strategy.npz")["C"][0, 0]
parts = []
for block, start in enumerate(range(0, G.shape[1], 8192)):
    device = f"cuda:{block%4}"
    gen = t.Generator(device=device).manual_seed(int(row[0]) + block)
    g = G[0, start : start + 8192].astype(float)
    z = (
        t.randn((len(g), T), device=device, dtype=t.double, generator=gen)[:, 0]
        .cpu()
        .numpy()
    )
    x = z / c * (scale * s)
    parts.append((x / (np.abs(g + x) + eps)) ** 2)
values = np.concatenate(parts)
np.testing.assert_allclose(values.sum(), row[-1], rtol=1e-8)
print(
    "seed, first step, largest coordinate share",
    int(row[0]),
    row[-1],
    values.max() / row[-1],
)
