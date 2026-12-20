from stp import inputs, grid, np, T, b, csv, json, sha, Path
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator
from PIL import Image

dest, config, base = inputs()
assert config == json.loads((dest / "config.json").read_text())
a = np.load(dest / "replay.npy")
seeds = config["seeds"]
assert a.shape == (len(seeds), 9, T) and np.isfinite(a).all() and a.min() >= 0
np.testing.assert_allclose(a[:, 8], base[:, :, 4], rtol=1e-11, atol=0)
np.testing.assert_allclose(
    a[:, :8:2, 0], base[:, 0, 6, None] * np.square(grid), rtol=1e-11
)
steps = np.arange(1, T + 1)
check = [1, *config["epoch_ends"]]
fields = ["delta", "epoch", "step", "R_m", "R_c", "R_n", "R_7", "R_8"]


def write(name, header, rows):
    with (dest / name).open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


write(
    "per_seed.csv",
    ["seed", "delta", "epoch", "step", "stp_clean_v", "stp_noisy_v"],
    (
        [seed, d, i // b + 1, i + 1, *a[r, 2 * j : 2 * j + 2, i]]
        for r, seed in enumerate(seeds)
        for j, d in enumerate(grid)
        for i in range(T)
    ),
)
iid, mf, ic, mc, ino, mno = base[:, :, 3:].mean(0).T
den = np.stack([iid, ic, ino, ic, ino])
avg = a.mean(0)
nums = np.array([[mf, mc, mno, avg[2 * j], avg[2 * j + 1]] for j in range(4)])
rat = np.divide(nums, den, out=np.full_like(nums, np.nan), where=den > 0)
for file, indices in [("ratios.csv", steps), ("milestones.csv", check)]:
    write(
        file,
        fields,
        (
            [d, (i - 1) // b + 1, i, *rat[j, :, i - 1]]
            for j, d in enumerate(grid)
            for i in indices
        ),
    )
assert (
    np.isfinite(rat).all() and rat.min() > 0
), "Check ordinary IID denominators and input records"
raw = np.loadtxt(dest / "per_seed.csv", delimiter=",", skiprows=1).reshape(
    len(seeds), 4, T, 6
)
assert (raw[:, :, :, 0] == np.array(seeds)[:, None, None]).all() and (
    raw[:, :, :, 1] == np.array(grid)[None, :, None]
).all()
assert (raw[:, :, :, 2] == (steps - 1) // b + 1).all() and (
    raw[:, :, :, 3] == steps
).all()
np.testing.assert_array_equal(
    raw[:, :, :, 4:], a[:, :8].reshape(len(seeds), 4, 2, T).transpose(0, 1, 3, 2)
)
saved = np.loadtxt(dest / "ratios.csv", delimiter=",", skiprows=1).reshape(4, T, 8)
np.testing.assert_array_equal(saved[:, :, 3:], rat.transpose(0, 2, 1))
assert (saved[:, :, 3:6] == saved[:1, :, 3:6]).all()
np.testing.assert_allclose(
    saved[:, :, 6:], raw[:, :, :, 4:].mean(0) / np.stack([ic, ino], 1), rtol=1e-13
)
print(dest)
print((dest / "milestones.csv").read_text())
colors = ["#b64c12", "#087d74", "#7951af", "#185bba"]


def axes(ax, title):
    ax.set_yscale("log")
    ax.set_xlim(1, T)
    ax.set_xticks(
        sorted(
            check
            + [i for i in range(100, T, 100) if min(abs(i - j) for j in check) >= 45]
        )
    )
    ax.set_ylabel("Squared-response ratio")
    ax.set_title(title, loc="left", weight="bold", pad=12)
    ax.grid(axis="y", color="#e2e8f0")
    for edge in check[1:]:
        ax.axvline(edge, color="#8993a3", ls="--", lw=1)
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.set_major_locator(LogLocator(numticks=11))


def save(fig, name):
    fig.savefig(dest / name, dpi=180, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)
    Image.open(dest / name).verify()


fig, ax = plt.subplots(figsize=(10.5, 5.8))
axes(ax, "Cumulative squared response relative to ordinary IID")
for row, label, color, style in zip(
    rat[-1],
    ["First moment only", "MF · clean", "MF · noisy", "STP · clean", "STP · noisy"],
    ["#303b51", "#b64c12", "#087d74", "#7951af", "#185bba"],
    ["--", "-", "-", "-", "-"],
):
    ax.plot(steps, row, label=label, color=color, ls=style, lw=1.9)
ax.legend(
    loc="center left",
    bbox_to_anchor=(1.01, 0.5),
    title=r"STP $\delta=10^{-8}$",
    frameon=False,
)
ax.set_xlabel("Logical step   ·   Dashed vertical lines mark epoch ends")
save(fig, "main.png")
fig, ax = plt.subplots(figsize=(10.5, 5.8))
axes(ax, "Cumulative squared response relative to ordinary IID")
for row, label, color, style in zip(
    rat[0, :3],
    ["First moment only", "MF · clean", "MF · noisy"],
    ["#303b51", "#b64c12", "#087d74"],
    ["--", "-", "-"],
):
    ax.plot(steps, row, label=label, color=color, ls=style, lw=1.9)
ax.legend(
    loc="center left",
    bbox_to_anchor=(1.01, 0.5),
    frameon=False,
)
ax.set_xlabel("Logical step   ·   Dashed vertical lines mark epoch ends")
save(fig, "main_no_stp.png")
fig, panels = plt.subplots(2, 1, figsize=(11, 8.6), layout="constrained")
for j, ax in enumerate(panels):
    axes(
        ax,
        [
            "Clean second moment  /  ordinary IID clean baseline",
            "Noisy second moment  /  ordinary IID noisy baseline",
        ][j],
    )
    ax.plot(
        steps, rat[0, 1 + j], ls="--", color="#303b51", label="MF without STP", lw=2
    )
    for idx, power in enumerate([1, 2, 4, 8]):
        ax.plot(
            steps,
            rat[idx, 3 + j],
            color=colors[idx],
            lw=2,
            label=rf"$\delta=10^{{-{power}}}$",
        )
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5))
panels[1].set_xlabel("Logical step   ·   Dashed vertical lines mark epoch ends")
save(fig, "sweep.png")
