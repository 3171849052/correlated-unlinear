from design import T, B, k, b, beta, beta2, eps, scale, out, sha, json, np, o, W
from response import ema, t
import csv
import matplotlib.pyplot as plt

names = ["iid_m", "mf_m", "mf_clean_v", "mf_noisy_v"]


def responses(g, v, z, C, s):
    x = t.linalg.solve_triangular(C, z.T, upper=False).T * (scale * s)
    u = ema(x, beta)
    noisy = ema((g + x).square(), beta2)
    return t.stack(
        [
            q.cumsum(1)
            for q in (
                ema(z * (scale * np.sqrt(k)), beta),
                u,
                u / (v.sqrt() + eps),
                u / (noisy.sqrt() + eps),
            )
        ]
    )


def test(C, s):
    g, z = t.randn(2, 9, 12, dtype=t.double)
    g[0] = 0
    C = C[:12, :12]
    x = t.linalg.solve(C, z.T).T * (scale * s)
    t.testing.assert_close(x @ C.T, z * (scale * s), atol=1e-13, rtol=1e-11)

    def calc(g, z):
        return responses(g, ema(g * g, beta2), z, C, s)

    y = calc(g, z)
    for r, n in zip(y[:2], [z * (scale * np.sqrt(k)), x]):
        t.testing.assert_close(r, n @ t.tensor(W[:12, :12]).T, atol=1e-13, rtol=1e-11)
    m = h = v = w = 0
    steps = []
    for i, (a, n) in enumerate(zip(g.T, x.T), 1):
        m = beta * m + (1 - beta) * a
        h = beta * h + (1 - beta) * (a + n)
        v = beta2 * v + (1 - beta2) * a.square()
        w = beta2 * w + (1 - beta2) * (a + n).square()
        steps.append(
            t.stack(
                [
                    (h - m) / (1 - beta**i) / ((d / (1 - beta2**i)).sqrt() + eps)
                    for d in [v, w]
                ]
            )
        )
    t.testing.assert_close(y[2:], t.stack(steps, 2).cumsum(2), rtol=1e-10, atol=1e-11)
    t.testing.assert_close(
        y.square().sum(1),
        sum(calc(a, n).square().sum(1) for a, n in zip(g.chunk(3), z.chunk(3))),
    )


def summary(data):
    R = len(data)
    folder = out / f"r{R}"
    folder.mkdir(exist_ok=True)
    assert data.shape == (R, 4, T) and np.isfinite(data).all() and data.min() >= 0
    mean = data.mean(0)
    counts = np.random.default_rng(42).multinomial(R, np.ones(R) / R, size=10000)
    low, high = np.quantile(
        (counts / R @ data.reshape(R, -1)).reshape(-1, 4, T), [0.025, 0.975], axis=0
    )

    def write(file, fields, rows):
        with (folder / file).open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(fields)
            w.writerows(rows)

    fields = ["epoch", "step", *names]
    write(
        "per_seed.csv",
        ["seed", *fields],
        (
            [20261218 + 1000 * r, i // b + 1, i + 1, *row]
            for r, a in enumerate(data)
            for i, row in enumerate(a.T)
        ),
    )
    write(
        "mean.csv", fields, ([i // b + 1, i + 1, *row] for i, row in enumerate(mean.T))
    )
    write(
        "intervals.csv",
        ["step", "group", "lower", "upper"],
        (
            [i + 1, n, low[j, i], high[j, i]]
            for i in range(T)
            for j, n in enumerate(names)
        ),
    )
    width = np.maximum(mean - low, high - mean) / mean
    print(R, mean[:, -1], width.max(1), width.argmax(1) + 1)
    for file, groups, title in [
        ("all", range(4), "Cumulative first-moment response"),
        ("moment", [0, 1], "Independent and correlated noise"),
        ("second_moment", [2, 3], "Correlated noise with Adam normalization"),
    ]:
        fig, ax = plt.subplots(figsize=(10, 5.4), layout="constrained")
        steps = np.arange(1, T + 1)
        for i in range(b, T + 1, b):
            ax.axvline(i, ls="--", color="#9da7b1", lw=1)
        for j in groups:
            color = ["#285aa3", "#db631e", "#008470", "#903b8d"][j]
            ax.plot(
                steps,
                mean[j],
                color=color,
                label=["IID", "MF", "MF / clean denominator", "MF / noisy denominator"][
                    j
                ],
                lw=2,
            )
            ax.fill_between(steps, low[j], high[j], color=color, alpha=0.2)
        if mean[list(groups)].min() > 0:
            ax.set_yscale("log")
        ax.set(
            xlim=(1, T),
            xticks=[1, 100, 200, 235, 350, 470, 600, 705],
            xlabel="Logical step",
            ylabel="Mean squared L2 norm",
        )
        ax.set_title(title, loc="left", weight="bold", pad=34)
        ax.text(
            0,
            1.025,
            f"{R} paired seeds   /   Pointwise 95% bootstrap intervals   /   Dashed lines mark epoch ends",
            transform=ax.transAxes,
            color="#475569",
        )
        ax.grid(axis="y", alpha=0.2)
        ax.legend(frameon=False, loc="best", ncol=2)
        fig.savefig(folder / (file + ".png"), dpi=180)
        plt.close(fig)
    return width.max()


def main():
    t.manual_seed(42)
    meta = json.loads((out / "design.json").read_text())
    assert (
        sha(out / "strategy.npz") == meta["strategy_hash"]
        and sha(o / "G.npy") == meta["archive"]["G.npy"]
    )
    C = t.tensor(np.load(out / "strategy.npz")["C"])
    s = meta["s_M"]
    test(C, s)
    print("small tensor tests passed")
    G = np.load(o / "G.npy", mmap_mode="r")
    blocks = []
    matrices = [C.to(f"cuda:{rank}") for rank in range(4)]
    for block, i in enumerate(range(0, G.shape[1], 8192)):
        mat = matrices[block % 4]
        g = t.tensor(G[:, i : i + 8192].T.copy(), device=mat.device, dtype=t.double)
        blocks.append((mat, g, ema(g * g, beta2)))
    assert len(blocks) < 1000
    results = []
    for R in [5, 20, 30, 100]:
        for r in range(len(results), R):
            totals = [m.new_zeros(4, T) for m in matrices]
            for block, (mat, g, v) in enumerate(blocks):
                gen = t.Generator(device=g.device).manual_seed(
                    20261218 + 1000 * r + block
                )
                z = t.randn(g.shape, device=g.device, dtype=t.double, generator=gen)
                y = responses(g, v, z, mat, s)
                totals[block % 4] += y.square().sum(1)
            results.append(sum(a.cpu().numpy() for a in totals))
        width = summary(np.array(results))
        if R >= 20 and width <= 0.01:
            break


if __name__ == "__main__":
    main()
