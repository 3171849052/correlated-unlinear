"""Summarize and validate paired group means before forming ratios."""

from stp_ten import inputs, T, np, json
from design import b
import csv
import matplotlib.pyplot as plt
from PIL import Image

dest, config, base, _ = inputs()
assert json.loads((dest / "config.json").read_text()) == config
grid = config["delta"]
seeds = config["seeds"]
n = len(seeds)
steps = np.arange(1, T + 1)
epochs = (steps - 1) // b + 1
marks = [1, *config["epoch_ends"]]
a = np.load(dest / "replay.npy")
assert a.shape == (n, 2, 9, T) and np.isfinite(a).all() and a.min() >= 0
# Convert to seed, delta, step, group 7/8/9/10
values = a[:, :, :8].reshape(n, 2, 4, 2, T).transpose(0, 2, 4, 1, 3).reshape(n, 4, T, 4)


def write(name, header, rows):
    with (dest / name).open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


write(
    "per_seed.csv",
    [
        "seed",
        "delta",
        "epoch",
        "step",
        "mf_stp_clean_v",
        "mf_stp_noisy_v",
        "iid_stp_clean_v",
        "iid_stp_noisy_v",
    ],
    (
        [s, d, epochs[i], i + 1, *row]
        for r, s in enumerate(seeds)
        for j, d in enumerate(grid)
        for i, row in enumerate(values[r, j])
    ),
)
raw = np.loadtxt(dest / "per_seed.csv", skiprows=1, delimiter=",").reshape(n, 4, T, 8)
for i, x in enumerate(
    [np.array(seeds)[:, None, None], np.array(grid)[None, :, None], epochs, steps]
):
    assert (raw[:, :, :, i] == x).all()
np.testing.assert_array_equal(raw[:, :, :, 4:], values)
means = values.mean(axis=0)
old = base[:, :, 3:].mean(0)


def ratio(num, den):
    return np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)


plain = ratio(old[:, [1, 3, 5]], old[:, [0, 2, 4]])
paired = ratio(means[:, :, :2], means[:, :, 2:])
rat = np.concatenate([np.broadcast_to(plain, (4, T, 3)), paired], axis=-1)
for name, ticks in [("ratios.csv", steps), ("milestones.csv", marks)]:
    write(
        name,
        ["delta", "epoch", "step", "R_m", "R_c", "R_n", "R_stp_c", "R_stp_n"],
        (
            [d, epochs[i - 1], i, *rat[j, i - 1]]
            for j, d in enumerate(grid)
            for i in ticks
        ),
    )
saved = np.loadtxt(dest / "ratios.csv", delimiter=",", skiprows=1).reshape(4, T, 8)
assert (
    np.isfinite(saved).all() and saved.min() > 0
), "Check zero denominators and source rows"
assert (
    (saved[:, :, 0] == np.array(grid)[:, None]).all()
    and (saved[:, :, 1] == epochs).all()
    and (saved[:, :, 2] == steps).all()
)
assert (saved[:, :, 3:6] == saved[0, :, 3:6]).all()
for j in range(4):
    for h in (0, 1):
        np.testing.assert_array_equal(raw[:, j, :, 6 + h], a[:, 1, j * 2 + h])
        np.testing.assert_array_equal(raw[:, j, :, 4 + h], a[:, 0, j * 2 + h])
        np.testing.assert_allclose(
            saved[j, :, 6 + h],
            raw[:, j, :, 4 + h].mean(0) / raw[:, j, :, 6 + h].mean(0),
            rtol=1e-13,
            atol=0,
        )
np.testing.assert_allclose(paired[:, 0, 0], plain[0, 1], rtol=1e-12, atol=0)
print((dest / "milestones.csv").read_text())

colors = ["#b74a16", "#008373", "#974ba1", "#205cbc"]


def panel(ax, title, lines):
    ax.set_title(title, loc="left", fontsize=14, pad=12, weight="bold")
    ax.set_yscale("log")
    ax.set_xticks(
        sorted(
            marks
            + [i for i in range(100, T, 100) if min(abs(i - j) for j in marks) > 45]
        )
    )
    ax.set_xlim(1, T)
    ax.set_ylabel("Squared-response ratio   (MF / IID)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", which="major", color="#ced7df", lw=0.8)
    ax.grid(axis="y", which="minor", color="#edf1f4", lw=0.6)
    for edge in marks[1:]:
        ax.axvline(edge, ls="--", lw=1, color="#8696a9")
    for label, y, color, style, marker, offset in lines:
        ax.plot(
            steps,
            y,
            color=color,
            lw=1.9,
            ls=style,
            label=label,
            marker=marker,
            markevery=(offset, 100),
            ms=5,
            mec="white",
            mew=0.55,
        )
    ax.legend(
        frameon=False, bbox_to_anchor=(1.01, 0.5), loc="center left", handlelength=3
    )
    ax.set_xlabel("Logical step   ·   Dashed vertical lines mark epoch ends")


def save(fig, name):
    fig.savefig(dest / name, dpi=180, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    Image.open(dest / name).verify()


moment = ("First moment only", plain[:, 0], "#182e47", "--", None, 0)


def baseline(h):
    return (
        ["Clean without STP", "Noisy without STP"][h],
        plain[:, h + 1],
        "#66798b" if h == 0 else "#a74d0e",
        "-.",
        None,
        0,
    )


fig, ax = plt.subplots(figsize=(11, 5.7), layout="constrained")
panel(
    ax,
    r"Paired cumulative response   ·   STP $\delta = 10^{-8}$",
    [
        moment,
        baseline(0),
        baseline(1),
        ("STP clean", paired[-1, :, 0], colors[3], "-", "o", 20),
        ("STP noisy", paired[-1, :, 1], colors[1], "--", "D", 70),
    ],
)
save(fig, "main.png")
fig, axs = plt.subplots(2, 1, figsize=(11, 9.5), layout="constrained")
for h, ax in enumerate(axs):
    ref = list(baseline(h))
    ref[2] = "#66798b"
    panel(
        ax,
        ["Clean second moment", "Noisy second moment"][h] + "   ·   Matched MF and IID",
        [moment, tuple(ref)]
        + [
            (
                rf"STP $\delta=10^{{-{p}}}$",
                paired[j, :, h],
                colors[j],
                ["-", "--", ":", "-"][j],
                ["o", "s", "^", "D"][j],
                j * 24 + 10,
            )
            for j, p in enumerate([1, 2, 4, 8])
        ],
    )
save(fig, "sweep.png")
