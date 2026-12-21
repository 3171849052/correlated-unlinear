import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
import pandas as pd, sys

p = Path(sys.argv[1])
out = p / "figures"
out.mkdir(exist_ok=True)
v = pd.read_csv(p / "variance.csv")
r = pd.read_csv(p / "ratios.csv", dtype={"delta": str})
series = [a for _, a in r.groupby(["num", "delta"], sort=False)]
names = ["Adam"] + ["STP " + d for d in ["1e-1", "1e-2", "1e-4", "1e-8"]]
colors = ["#181b22", "#1164a3", "#d55023", "#008679", "#8251a6", "#ab7711"]
styles = ["-", "--", ":"]
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 9,
        "legend.frameon": False,
        "lines.linewidth": 1.6,
    }
)


def line(ax, i, label=None, c=0, ls="-", col="ratio"):
    a = series[i]
    ax.plot(
        a.step,
        a[col],
        label=label or a.kind.iloc[0].capitalize(),
        color=colors[c],
        ls=ls,
        marker="os^DvP*"[len(ax.lines) % 7],
        markevery=(12 + 13 * len(ax.lines), 113),
        ms=4,
        mfc="white",
    )


def save(fig, num, title):
    for ax in fig.axes:
        if num > 1:
            ax.set_yscale("log")
        for t in [235, 470, 705]:
            ax.axvline(t, c="#b9c1cc", lw=0.8, zorder=0)
        ax.set(xlim=(1, 705), xticks=[1, 235, 470, 705], xlabel="Replay step")
        ax.grid(axis="y", alpha=0.2)
        ax.legend(fontsize=8)
    fig.axes[0].set_ylabel("MF / IID")
    fig.suptitle(title, fontsize=14, fontweight="bold")
    fig.tight_layout()
    for ext in ["svg", "png"]:
        fig.savefig(out / f"{num}.{ext}", dpi=160)
    plt.close(fig)


f, a = plt.subplots(figsize=(9, 4))
a.plot(v.step, v.raw, label="Original")
a.axhline(1, c="black", ls="--", label="Parity")
a.plot(
    v.step,
    v.matched,
    label=f"Matched (overlaps parity, max error {abs(v.matched-1).max():.1e})",
    marker="o",
    markevery=50,
    ms=4,
)
save(f, 1, "Input variance before and after row scaling")
f, a = plt.subplots(figsize=(10, 5))
line(a, 0, "First moment")
for j, b in enumerate([1, 13]):
    for k in range(3):
        line(
            a,
            b + k,
            ["Adam", "STP 1e-8"][j] + " / " + series[b + k].kind.iloc[0],
            j + 1,
            styles[k],
        )
save(f, 2, "Cumulative response energy at matched variance")
f, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
for k, a in enumerate(axes):
    a.set_title(["Clean", "Own noisy", "Shared IID"][k])
    line(a, 0, "First moment")
    for j, name in enumerate(names):
        line(a, 1 + j * 3 + k, name, j + 1)
save(f, 3, "Sensitivity to the STP stabilizer")
f, axes = plt.subplots(2, 2, figsize=(11, 8))
for a, i, title in zip(
    axes.flat,
    [0, 1, 2, 14],
    ["First moment", "Adam / clean", "Adam / own", "STP 1e-8 / own"],
):
    a.set_title(title)
    line(a, i, "Original", 1, "--", "exp5")
    line(a, i, "Matched", 2)
save(f, 4, "Effect of matching input variance")
f, axes = plt.subplots(1, 5, figsize=(18, 5), sharey=True)
for j, a in enumerate(axes):
    a.set_title(names[j])
    line(a, 0, "First moment")
    for k in range(3):
        i = 1 + 3 * j + k
        line(
            a,
            i,
            ["Clean", "Own", "Shared"][k]
            + (f"  {series[i].ratio.iloc[-1]:.6f}" if k else ""),
            k + 1,
            styles[k],
        )
save(f, 5, "Shared IID feedback   /   legend values at step 705")
