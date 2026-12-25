import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import Path, sys, np, starts, methods, deltas, read

p = Path(sys.argv[1])
out = p / "figures"
out.mkdir(exist_ok=True)
df = read(p, "ratios")
colors = ["#181b22", "#1164a3", "#d55023", "#008679", "#8251a6", "#cb4783", "#ab7711"]
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 9,
        "legend.frameon": False,
        "lines.linewidth": 1.6,
    }
)


def save(fig, name):
    for ext in ["png", "svg"]:
        fig.savefig(out / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def style(i):
    return dict(color=colors[i], marker="os^DvP*"[i], ms=4, mfc="white")


def base(ax):
    ax.set_yscale("log")
    ax.axhline(1, ls="--", lw=1, c="gray")
    ax.grid(axis="y", alpha=0.18)


only_baselines = "--full-no-stp" in sys.argv
modes = ["full_no_stp"] if only_baselines else ["full", "full_no_stp", "matched", "sensitivity"]
for mode in modes:
    full = mode in ("full", "full_no_stp")
    curves = methods[:2] if mode == "full_no_stp" else methods
    bymethod = mode == "sensitivity"
    cols = 4 if bymethod else 3
    fig, axes = plt.subplots(
        2, cols, sharey=True, figsize=(4 * cols, 6), layout="constrained"
    )
    for ax, key in zip(axes.flat, methods if bymethod else starts):
        base(ax)
        end = 706 - key if full else 235
        ax.set_title(key if bymethod else f"s = {key}")
        for i, label in enumerate(starts if bymethod else curves):
            s, m = (label, key) if bymethod else (key, label)
            a = df[(df.start == s) & (df.method == m) & (df.length <= end)]
            ax.plot(
                a.length,
                a.ratio,
                label=f"s = {label}" if bymethod else label,
                markevery=(5 + 9 * i, 76),
                **style(i),
            )
        if full:
            for epoch in [235, 470, 705]:
                if epoch >= key:
                    ax.axvline(epoch - key + 1, c="gray", ls="--", lw=0.8)
        ax.set_xlim(1, end)
    axes.flat[-1].axis("off")
    axes.flat[-1].legend(*axes.flat[0].get_legend_handles_labels(), loc="center")
    fig.supxlabel("Local length L")
    fig.supylabel("MF / IID cumulative energy")
    save(fig, mode)

if only_baselines:
    sys.exit(0)

fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
heat, hs = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
limit = max(
    abs(
        np.log10(
            df.loc[
                ((df.length == 235) | (df.step == 705))
                & df.method.str.startswith("STP"),
                "relative",
            ]
        )
    ).max(),
    1e-9,
)
for ax, h, name, title in zip(
    axes, hs, ["matched_length", "final_step"], ["L = 235", "t = 705"]
):
    a = read(p, name)
    vals = a[methods[:1:-1]].values
    rel = vals / a.Moment.values[:, None]
    base(ax)
    for i, s in enumerate(starts):
        ax.plot(list(map(float, deltas[::-1])), vals[i], label=f"s = {s}", **style(i))
    ax.set_xscale("log")
    ax.set_xticks(list(map(float, deltas[::-1])), deltas[::-1])
    ax.set_xlabel("STP delta")
    ax.set_title(title)
    im = h.imshow(np.log10(rel), vmin=-limit, vmax=limit, cmap="RdBu_r", aspect="auto")
    h.set_xticks(range(5), deltas[::-1])
    h.set_yticks(range(5), starts)
    h.set(xlabel="STP delta", ylabel="Start", title=title)
    for (i, j), val in np.ndenumerate(rel):
        h.text(
            j,
            i,
            f"{val:.5g}",
            ha="center",
            va="center",
            color="white" if abs(np.log10(val)) > 0.55 * limit else "black",
        )
axes[0].set_ylabel("MF / IID cumulative energy")
axes[1].legend(loc="center left", bbox_to_anchor=(1, 0.5))
heat.colorbar(im, ax=hs, label="log10(STP / Moment)")
save(fig, "delta")
save(heat, "relative")
