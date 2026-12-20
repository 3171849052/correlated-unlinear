from extend import np, dest, T, R, b, src
import csv
import matplotlib.pyplot as plt
from PIL import Image

data = np.load(dest / "paired.npy")
assert data.shape == (R, T, 9)
names = ["iid_m", "mf_m", "iid_clean_v", "mf_clean_v", "iid_noisy_v", "mf_noisy_v"]
a = data[:, :, [3, 4, 7, 5, 8, 6]].transpose(0, 2, 1).copy()
mean = a.mean(0)
weights = np.random.default_rng(42).multinomial(R, np.ones(R) / R, size=10000) / R


def interval(x):
    return np.quantile(weights @ x, [0.025, 0.975], axis=0)


lo, hi = np.stack([interval(x) for x in a.transpose(1, 0, 2)], axis=1)
assert (lo <= mean).all() and (mean <= hi).all()


def write(name, cols, rows):
    with (dest / name).open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(cols)
        writer.writerows(rows)


fields = ["epoch", "step", *names]
write(
    "per_seed.csv",
    ["seed", *fields],
    ([*data[r, i, :3].astype(int), *a[r, :, i]] for r in range(R) for i in range(T)),
)
write("mean.csv", fields, ([i // b + 1, i + 1, *mean[:, i]] for i in range(T)))
write(
    "intervals.csv",
    ["step", "group", "lower", "upper"],
    ([i + 1, n, lo[j, i], hi[j, i]] for i in range(T) for j, n in enumerate(names)),
)
saved = np.loadtxt(dest / "per_seed.csv", delimiter=",", skiprows=1)
np.testing.assert_array_equal(
    saved[:, [0, 1, 2, 3, 4, 6, 8]], np.loadtxt(src, delimiter=",", skiprows=1)
)
np.testing.assert_array_equal(saved[:, 3:].reshape(R, T, 6).mean(0), mean.T)
steps = np.arange(1, T + 1)
for j, (file, title) in enumerate(
    [
        ("moment", "First moment only"),
        ("clean_v", "First moment with clean second moment"),
        ("noisy_v", "First moment with noisy second moment"),
    ]
):
    i = 2 * j
    print(
        file,
        "step 1",
        mean[i : i + 2, 0],
        "step 705",
        mean[i : i + 2, -1],
        lo[i : i + 2, -1],
        hi[i : i + 2, -1],
    )
    print("paired MF minus IID at last step", interval(a[:, i + 1, -1] - a[:, i, -1]))
    fig, ax = plt.subplots(figsize=(10, 5.6), layout="constrained")
    for edge in range(b, T + 1, b):
        ax.axvline(edge, color="#8194a7", ls="--", lw=1)
    for ix, label, color in [(i, "IID", "#235ca6"), (i + 1, "MF", "#c54c12")]:
        ax.fill_between(steps, lo[ix], hi[ix], color=color, alpha=0.18)
        ax.plot(steps, mean[ix], label=label, color=color, lw=2.3)
    ax.set(
        xlim=(1, T),
        xticks=[1, 100, 235, 350, 470, 600, 705],
        xlabel="Logical step",
        ylabel="Mean squared L2 norm of cumulative response",
    )
    assert np.all(lo[i:i+2] > 0)
    ax.set_yscale("log")
    ax.set_title(title, loc="left", pad=38, weight="bold", fontsize=16)
    ax.text(
        0,
        1.035,
        "100 paired seeds    /    Pointwise 95% bootstrap intervals    /    Dashed lines mark epoch ends",
        transform=ax.transAxes,
        color="#475569",
    )
    ax.grid(axis="y", alpha=0.22)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper left", bbox_to_anchor=(0.76, 1.12), frameon=False, ncol=2)
    fig.savefig(dest / (file + ".png"), dpi=180)
    plt.close(fig)
    Image.open(dest / (file + ".png")).verify()
