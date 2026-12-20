from gate import *
import pandas as pd, matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

mpl.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
        "axes.prop_cycle": mpl.cycler(
            color=["#006d77", "#ce522d", "#7653b2", "#345995", "#bf8700"]
        ),
        "font.size": 10,
        "legend.frameon": False,
    }
)
path = o / "r20"
pdf = PdfPages(o / "figures.pdf")
e = pd.read_csv(o / "reference_eval.csv")


def fig(title, rows=1):
    global f, ax
    f, a = plt.subplots(rows, 2, figsize=(12, 4 * rows + 0.6), layout="constrained")
    ax = a.flatten()
    f.suptitle(title, fontsize=15, fontweight="bold")


def finish(name):
    for a in ax:
        if not a.images:
            a.set_xlabel("Logical update")
            for s in e.step[1:-1]:
                a.axvline(s, ls=":", color="#999999", lw=0.9)
            a.grid(axis="y", alpha=0.16)
            if name == "03_ratios" and a is ax[0]:
                a.legend(fontsize=8, ncol=2, loc="upper right", bbox_to_anchor=(1, 0.85))
            elif a.get_legend_handles_labels()[0]:
                a.legend(fontsize=8)
    pdf.savefig(f)
    f.savefig(o / (name + ".png"), dpi=155)
    plt.close(f)


fig("Reference training   /   AG News · clipped Adam")
ax[0].plot(e.step, 100 * e.accuracy, "o-")
ax[0].set(ylim=(0, 101), xticks=e.step, title="Test accuracy (%)")
for s, y in zip(e.step, e.accuracy):
    ax[0].text(s, y * 100 + 3, f"{100*y:.2f}", ha="center")
for key in ["train_loss", "eval_loss"]:
    ax[1].plot(e.step, e[key], "o-", label=key)
ax[1].set(xticks=e.step, title="Cross-entropy")
finish("reference")
d = pd.read_csv(path / "means.csv")
r = pd.read_csv(path / "dynamic.csv")
K = np.load(o / "mf.npz")["K"]


def lines(i, title, keys, scale="log", which=None):
    a = ax[i]
    for mech, z in d.groupby("mechanism", sort=False):
        if which and mech != which:
            continue
        for key in keys.split():
            a.plot(
                z.step,
                z[key],
                label=mech + " " + key,
                ls="--" if key == "sgd_exact" else "-",
            )
    a.set_title(title)
    if scale == "symlog":
        a.set_yscale(scale, linthresh=1e-7)
    else:
        a.set_yscale(scale)


fig("01   Noise covariance and cumulative input", 2)
for i, m in enumerate(["IID", "MF"]):
    a = ax[i]
    im = a.imshow(
        K[i],
        cmap="RdBu_r",
        norm=mpl.colors.SymLogNorm(1e-8, vmin=-abs(K[i]).max(), vmax=abs(K[i]).max()),
        interpolation="nearest",
    )
    a.set_title(m + " covariance")
    f.colorbar(im, ax=a)
lines(2, "Marginal variance", "var")
lines(3, "Cumulative noise energy", "input")
finish("01_covariance")
fig("02   Cumulative squared parameter response", 2)
lines(0, "SGD · simulated and analytic", "sgd_all sgd_exact")
lines(1, "Adam · exact, all trainable coordinates", "adam_all")
for i, m in enumerate(["IID", "MF"]):
    lines(2 + i, m + " · regular coordinates", "first second high adam", which=m)
finish("02_energy")
fig("03   MF / IID   ·   values below 1 favor MF")
ax[0].plot(r.step, r.sgd, label="SGD")
ax[0].plot(r.step, r["first"], label="Adam · first order")
# The three ratios nearly coincide. Stagger markers without shifting the data.
for key, label, color, style, marker, offset in [
    ("second", "Second order", "#7653b2", "-", "o", 8),
    ("high", "Higher-order remainder", "#a25316", "--", "^", 28),
    ("le2", "First + second order", "#1675ad", ":", "s", 48),
]:
    ax[0].plot(
        r.step, r[key], label=label, color=color, linestyle=style,
        marker=marker, markersize=4.5, markevery=(offset, 60),
    )
ax[0].plot(r.step, r.adam, color="#345995", label="Adam · exact")
ax[0].set(yscale="log", title="Regular coordinates")
ax[1].plot(r.step, r.adam_all, label="Adam · all coordinates")
ax[1].fill_between(
    r.step,
    r.adam_all_low,
    r.adam_all_high,
    color="#006d77",
    alpha=0.25,
    label="95% pointwise CI",
)
ax[1].set_title("Exact Adam response")
for a in ax:
    a.axhline(1, color="gray", ls="--", lw=1)
finish("03_ratios")
fig("04   Second-order contributions", 2)
for i, m in enumerate(["IID", "MF"]):
    lines(i, m + " · squared norms", "a b c", which=m)
lines(2, "Inner products", "ab ac bc", "symlog")
lines(3, "Expected bias of corrected second moment", "v_bias")
finish("04_second")
fig("05   Local expansion error and cancellation", 2)
for i, m in enumerate(["IID", "MF"]):
    lines(i, m + " · relative RMS error", "e1 e2", which=m)
    lines(2 + i, m + " · inner products", "cross12 cross1h cross2h", "symlog", m)
finish("05_error")
fig("06   Bias and variance   /   unbiased cross-replicate estimates", 2)
for i, m in enumerate(["IID", "MF"]):
    for j, key in enumerate(["second", "adam_all"]):
        lines(
            2 * j + i, m + " · " + key, key + "_bias2 " + key + "_variance", "symlog", m
        )
finish("06_bias")
pdf.close()
