from pathlib import Path
import json, hashlib, math
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

o = Path("out")
figs = o / "figures"
figs.mkdir(exist_ok=True)
cfg = json.loads((o / "selected.json").read_text())
assert cfg["search_hash"] == hashlib.sha256((o / "search.csv").read_bytes()).hexdigest()
s = pd.read_csv(o / "search.csv", float_precision="round_trip")
r = pd.read_csv(o / "runs.csv", float_precision="round_trip")
assert len(r) == 3 * cfg["formal_runs"] and r.status.eq("ok").all()
assert (r.step == 235 * r.epoch).all() and r.total.eq(7600).all()
assert np.allclose(r.hits / 76, r.accuracy)


def subset(df, m, d):
    return df[(df.method == m) & (df.delta.isna() if d is None else df.delta == d)]


rows = []
cycles = []
for (m, l, c, d, _), hits in zip(cfg["configs"], cfg["validation_hits"]):
    part = subset(r, m, d)
    assert part.lr.eq(l).all() and (part.C.isna() if c is None else part.C.eq(c)).all()
    a = part.pivot(index="seed", columns="epoch", values="hits")
    assert (
        list(a.index) == list(range(43, 48))
        and list(a.columns) == [1, 2, 3]
        and not a.isna().any().any()
    )
    a = a.values / 76
    v = a[:, -1]
    primary = m != "D" or d == cfg["primary"][3]
    rows.append([m, l, c, d, hits / 60, *v, v.mean(), v.std(ddof=1), primary])
    if primary:
        cycles.append(a)
table = pd.DataFrame(
    rows, columns="method lr C delta validation 43 44 45 46 47 mean sd primary".split()
)
main = table[table.primary]
ab = table[table.method == "D"]
assert list(main.method) == list("ABCD") and len(ab) >= 9
rounded = table.round({k: 2 for k in "validation 43 44 45 46 47 mean sd".split()})
for name, mask, keys in [
    ("main", table.primary, "method lr C delta mean sd"),
    ("ablation", table.method == "D", "delta lr C validation mean sd primary"),
    (
        "seeds",
        table.primary | ~table.primary,
        "method delta 43 44 45 46 47 mean sd primary",
    ),
]:
    rounded.loc[mask, keys.split()].to_csv(o / f"{name}.csv", index=False)


def save(name):
    for ext in ("svg", "png"):
        plt.savefig(figs / f"{name}.{ext}", bbox_inches="tight", dpi=180)
    plt.close()


labels = ["Adam", "IID+Adam", "MF+Adam", "MF+STP"]
colors = ["#4a5971", "#168984", "#4367ac", "#c36632"]
fig, ax = plt.subplots()
x = np.arange(4)
ax.bar(x, main["mean"], color=colors, yerr=main.sd, capsize=4)
for i, a in enumerate(cycles):
    ax.scatter(
        i + np.linspace(-0.19, 0.19, 5),
        a[:, -1],
        c="white",
        edgecolors="black",
        zorder=4,
    )
    ax.text(i, a[:, -1].max() + 2, f"{a[:,-1].mean():.2f}", ha="center")
ax.set(xticks=x, xticklabels=labels, ylim=(0, 102), ylabel="Test accuracy (%)")
save("main")
fig, ax = plt.subplots()
ax.errorbar(ab.delta, ab["mean"], yerr=ab.sd, fmt="o-", color=colors[3], capsize=4)
for i, y in enumerate(main["mean"][:3]):
    ax.axhline(y, color=colors[i], label=labels[i])
ax.axvline(cfg["primary"][3], color="grey", ls=":", label="Validation choice")
ax.set(xscale="log", xlabel="STP delta", ylabel="Test accuracy (%)")
ax.legend()
save("ablation")
fig, axes = plt.subplots(2, 1, sharex=True)
for ax, k in zip(axes, ["lr", "C"]):
    ax.loglog(ab.delta, ab[k], "o-", color=colors[3])
    ax.set_ylabel(k)
axes[1].set_xlabel("STP delta")
save("parameters")
fig, ax = plt.subplots()
for a, color, label in zip(cycles, colors, labels):
    ax.errorbar(
        [235, 470, 705],
        a.mean(0),
        yerr=a.std(0, ddof=1),
        label=label,
        color=color,
        fmt="o-",
        capsize=4,
    )
ax.set(xticks=[235, 470, 705], xlabel="Logical step", ylabel="Test accuracy (%)")
ax.legend()
save("epochs")
groups = [("B", None), ("C", None)] + [
    ("D", d) for d in sorted(s.delta.dropna().unique())
]
n = math.ceil(len(groups) / 3)
fig, axes = plt.subplots(n, 3, figsize=(18, n * 5), layout="constrained")
for ax in axes.flat:
    ax.set_visible(False)
for ax, (m, d) in zip(axes.flat, groups):
    ax.set_visible(True)
    p = subset(s, m, d)
    grid = p.pivot(index="C", columns="lr", values="val3").sort_index(ascending=False)
    im = ax.imshow(grid.values, vmin=s.val3.min(), vmax=s.val3.max(), aspect="auto")
    ax.set(
        xticks=range(len(grid.columns)),
        yticks=range(len(grid)),
        yticklabels=[f"{v:.4g}" for v in grid.index],
        title=m + (f" delta={d:g}" if d else ""),
        xlabel="lr",
        ylabel="C",
    )
    ax.set_xticklabels([f"{v:.4g}" for v in grid.columns], rotation=60)
    best = (
        p[p.status == "ok"]
        .sort_values(["hit3", "lr", "C"], ascending=[False, True, True])
        .iloc[0]
    )
    ax.scatter(
        grid.columns.get_loc(best.lr),
        grid.index.get_loc(best.C),
        s=150,
        facecolors="none",
        edgecolors="red",
    )
    for row in p[p.status != "ok"].itertuples():
        ax.scatter(
            grid.columns.get_loc(row.lr),
            grid.index.get_loc(row.C),
            marker="x",
            color="black",
        )
fig.colorbar(im, ax=list(axes.flat), label="Validation accuracy (%)")
save("search")
lines = ["# Exp4 正式结果", ""]
for row in main.itertuples():
    lines.append(
        f"- {row.method} 测试准确率 {row.mean:.2f}%，样本标准差 {row.sd:.2f} 个百分点。"
    )
lines += [
    "",
    f"验证集选择 δ = {cfg['primary'][3]:g}。各档独立调参后的测试结果如下。",
    "",
]
for row in ab.itertuples():
    lines.append(
        f"- δ = {row.delta:g}，学习率 {row.lr:g}，阈值 {row.C:g}，测试 {row.mean:.2f} ± {row.sd:.2f}%。"
    )
lines += [
    "",
    "五个种子描述冻结配置后的训练波动，未覆盖调参种子的变化。实验七固定轨迹上的累计响应不能单独解释真实训练准确率。",
]
(o / "results.md").write_text("\n".join(lines))
