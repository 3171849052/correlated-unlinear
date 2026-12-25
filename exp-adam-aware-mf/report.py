from metrics import *
from scipy.stats import t

M = manifest()
lock = locked(M)
choices = lock["choices"]
champ = lock["champion"]
metrics()
diagnostics()
m = pd.read_csv("matrix_metrics.csv").set_index("name")
v = pd.read_csv("validation.csv").set_index("name")
cur = pd.read_csv("curves.csv")
d = pd.read_csv("diagnostics.csv")
fig, ax = plt.subplots()
sc = ax.scatter(
    m.L1 / m.L1.mf,
    m.L0 / m.L0.mf,
    c=v.loc[m.index].accuracy * 100,
    cmap="viridis",
    s=52,
)
ax.set(
    xscale="log",
    yscale="log",
    xlabel="Step variance / MF",
    ylabel="Prefix variance / MF",
)
fig.colorbar(sc, label="Validation (%)")
save(fig, "tradeoff")
fig, (ax, zoom) = plt.subplots(1, 2, figsize=(11, 4))
lines = []
for j in [1, 2, 3, 5]:
    x = [0] + cfg["grid"]
    ids = ["mf"] + [f"{j}_{w}" for w in x[1:]]
    y = v.loc[ids].accuracy.to_numpy() * 100
    ax.plot(x, y, "o-", label=f"M{j}")
    zoom.plot(x[:-1], y[:-1], "o-", label=f"M{j}")
    turns = [str(x[i]) for i in range(1, 5) if y[i] > y[i - 1] and y[i] > y[i + 1]]
    lines.append(
        f"|{j}|"
        + "|".join(f"{a:.3f}" for a in y)
        + "|"
        + ("、".join(turns) or "无")
        + "|"
    )
zoom.set(
    xlabel="Lambda",
    ylabel="Validation (%)",
    xticks=x[:-1],
    title="Interior grid and MF",
)
zoom.grid(alpha=0.25)
ax.legend()
ax.set(xlabel="Lambda", ylabel="Validation (%)", xticks=x)
save(fig, "validation")
fig, axes = plt.subplots(2, 2, figsize=(10, 6))
fig2, axes2 = plt.subplots(2, 3, figsize=(13, 6))
runs = []
tests = []
summary = []
acc = {}
for j, n in choices.items():
    k = M[n]
    a = cur[cur.name == n]
    for i, b in enumerate([211, 422]):
        f = a[(a.step - b).abs() <= 10]
        for ax, col in zip(axes[i], ["raw_10", "momentum_10"]):
            ax.plot(f.step, f[col], label=j)
            ax.set(title=col, yscale="log", xlabel="Step")
            ax.axvline(b + 0.5, color="grey", lw=0.3)
    q = d[(d.key == k) & (d.seed != 2026)].groupby("step").mean(numeric_only=True)
    for ax, col in zip(axes2.flat, ["g2", "cross", "z2", "update", "cos", "r"]):
        ax.plot(q.index, q[col], label=j)
        ax.set(title=col, xlabel="Step")
        if col in ["g2", "z2", "r"]:
            ax.set_yscale("log")
    acc[j] = []
    for s in cfg["test"]:
        r = result(k, s)
        a, l = r["test"]
        assert np.isfinite(a + l)
        acc[j].append(100 * a)
        tests.append(
            dict(
                method=j,
                name=n,
                key=k,
                seed=s,
                accuracy=a,
                loss=l,
                seconds=r["seconds"],
                peak=r["peak"],
            )
        )
    acc[j] = np.array(acc[j])
axes[0, 0].legend(ncol=3)
axes2[0, 0].legend(ncol=3)
save(fig, "boundary")
save(fig2, "updates")
for s in cfg["val"] + cfg["test"]:
    rr = [
        result(k, s)
        for k in dict.fromkeys(
            M.values() if s == 2026 else [M[n] for n in choices.values()]
        )
    ]
    assert len(set((r["initial"], r["order"]) for r in rr)) == 1
    runs += rr
Path("runs.json").write_text(
    json.dumps(
        dict(
            runs=runs,
            inputs={
                p: sha(p)
                for p in [
                    "../../data/ag_news/train.pt",
                    "../../data/ag_news/test.pt",
                    "split.npz",
                ]
            },
        ),
        indent=2,
    )
)
pd.DataFrame(tests).to_csv("test_by_seed.csv", index=False)
fig, axs = plt.subplots(1, 2, figsize=(10, 4))
for ax, b in zip(axs, ["iid", "mf"]):
    for j, y in acc.items():
        delta = y - acc[b]
        mu = delta.mean()
        ci = t.ppf(0.975, 4) * delta.std(ddof=1) / np.sqrt(5)
        summary.append(
            dict(
                method=j,
                baseline=b,
                mean_pct=y.mean(),
                sd_pct=y.std(ddof=1),
                delta_pp=mu,
                low=mu - ci,
                high=mu + ci,
                wins=int(sum(delta > 0)),
                primary=j == champ and b == "mf",
                **{f"d{s}": a for s, a in zip(cfg["test"], delta)},
            )
        )
        ax.errorbar(mu, j, xerr=ci, fmt="o", capsize=3)
    ax.axvline(0, color="gray", ls="--")
    ax.set_xlabel(f"Accuracy vs {b} (pp), 95% CI")
save(fig, "pairs")
fig, ax = plt.subplots(figsize=(8, 3))
for j in ["2", "3", "5"]:
    delta = acc[j] - acc["mf"]
    mu = delta.mean()
    ax.scatter(
        delta, [j] * 5, alpha=0.6, label="Seed" if j == "2" else None, color="steelblue"
    )
    ax.errorbar(
        mu,
        j,
        xerr=t.ppf(0.975, 4) * delta.std(ddof=1) / np.sqrt(5),
        fmt="D",
        color="darkorange",
        capsize=5,
        label="Mean and 95% CI" if j == "2" else None,
    )
ax.axvline(0, ls="--", color="gray")
ax.set(xlabel="Paired difference vs MF (pp)", ylabel="Method")
ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
save(fig, "zoom")
frame = pd.DataFrame(summary)
frame.to_csv("paired_summary.csv", index=False)


def row(j, b):
    return frame[(frame.method == j) & (frame.baseline == b)].iloc[0]


def interval(z):
    return f"{z.delta_pp:+.3f} [{z.low:+.3f}, {z.high:+.3f}]，胜 {z.wins}/5"


def label(j):
    return {
        "mf": "原始 MF",
        "iid": "IID",
        "1": "单步方差",
        "2": "二阶矩波动",
        "3": "完整 Adam",
        "4": "二次轨迹",
        "5": "冻结分母",
    }[j]


with open("REPORT.md", "w") as file:

    def p(*args):
        print(*args, file=file)

    p("# Exp8 相关噪声与 Adam 分类准确率\n")
    p(
        "|方法|λ|单步方差比|累计方差比|验证 %|测试 % 均值 ± 样本标准差|对 MF 差与 95% 区间|对 IID 差与 95% 区间|"
    )
    p("|---|---|---|---|---|---|---|---|")
    for j, n in choices.items():
        z = row(j, "mf")
        w = "—" if j in ("iid", "mf", "4") else ("0" if n == "mf" else n.split("_")[1])
        p(
            f'|{label(j)}|{w}|{m.L1[n]/m.L1.mf:.4f}|{m.L0[n]/m.L0.mf:.4f}|{v.accuracy[n]*100:.3f}|{z.mean_pct:.3f} ± {z.sd_pct:.3f}|{interval(z)}|{interval(row(j,"iid"))}|'
        )
    z = row(champ, "mf")
    p(
        f"\n预指定主比较为验证冠军{label(champ)}相对原始 MF，配对差（百分点）为 {interval(z)}。"
        + (
            "区间包含零，五种子的证据不足以判定改善。"
            if z.low <= 0 <= z.high
            else "区间未包含零。"
        )
        + "其余比较均为探索性，未校正多重比较。"
    )
    for j, n in choices.items():
        if j != "mf" and n == "mf":
            p(f"\n{label(j)}退化为原始矩阵，复用其结果。")
    p(
        "\n## 配对测试准确率（%）\n\n|方法|3026|3027|3028|3029|3030|\n|---|---|---|---|---|---|"
    )
    for j, y in acc.items():
        p("|" + label(j) + "|" + "|".join(f"{a:.3f}" for a in y) + "|")
    p(
        "\n![配对区间](pairs.png)\n\n![相对原始矩阵的局部放大](zoom.png)\n\n## 单种子验证与转折\n\n|方法|0|0.1|0.3|0.6|0.9|1|严格局部峰值 λ|\n|---|---|---|---|---|---|---|---|"
    )
    p("\n".join(lines))
    p(
        "\n只在指定网格上检查左右相邻点，端点不算局部峰值。按用户最新要求以 2026 单种子末轮验证准确率选参，并列取较低损失、再取较小权重。五种子从头训练，测试集仅在末轮评估。方法四在 3026 和 3027 的诊断断言晚于测试调用，原始失败两次及定位复跑一次额外调用了三次测试，共 33 次。失败尝试没有保存测试分数或用于选择。正式统计每矩阵每种子只保留一次，未完全满足测试调用次数限制。恢复仅校正诊断的浮点系数，细节见 README。"
    )
    p("\n![验证](validation.png)\n\n![权衡](tradeoff.png)")
    p("\n## 代理与在线诊断\n")
    for j in ["1", "2", "3", "5"]:
        ids = ["mf"] + [f"{j}_{w}" for w in cfg["grid"]]
        p(
            f'\n{label(j)}的独立代理 L{j} 最低点为 {m.loc[ids,"L"+j].idxmin()}，验证选择为 {choices[j]}。'
        )
    p(
        f'\n纯方差端点的 L1 与 IID 比为 {m.L1["1_1"]/m.L1.iid:.10f}，验证差为 {(v.accuracy["1_1"]-v.accuracy.iid)*100:+.3f} 个百分点。两者矩阵摘要不同。'
    )
    diff = acc["3"] - acc["5"]
    w = t.ppf(0.975, 4) * diff.std(ddof=1) / np.sqrt(5)
    p(
        f'\n完整 Adam 减冻结分母的测试差为 {diff.mean():+.3f} 个百分点，95% 区间 [{diff.mean()-w:+.3f}, {diff.mean()+w:+.3f}]。留出代理 L3 与 L5 在全部配置上的秩相关为 {m.L3.corr(m.L5,method="spearman"):.3f}。'
    )
    p(
        "\n|方法|L2 对角|L2 非对角|平均裁剪率 %|平均余弦|平均步长范数|末步 c|末步 r|\n|---|---|---|---|---|---|---|---|"
    )
    for j, n in choices.items():
        q = d[(d.key == M[n]) & (d.seed != 2026)]
        last = q[q.step == 633]
        p(
            f'|{label(j)}|{m["diag"][n]:.3f}|{m.off[n]:.3f}|{np.average(q["clip"],weights=np.where(q.step%211==0,480,512))*100:.3f}|{q["cos"].mean():.5f}|{q["update"].mean():.4f}|{last.c.mean():.4f}|{last.r.mean():.4f}|'
        )
    p("\n![轮界十步窗口](boundary.png)\n\n![五种子平均诊断](updates.png)")
    if Path("discussion.md").exists():
        p(Path("discussion.md").read_text())
    p("\n## 核验与适用范围\n")
    p(
        f'共 {len(set(M.values()))} 次验证训练、{len(runs)-len(set(M.values()))} 次独立测试训练，另有一轮冒烟。有效运行 GPU 任务时间 {sum(r["seconds"] for r in runs)/3600:.2f} 卡时，峰值分配 {max(r["peak"] for r in runs)/2**30:.2f} GiB。采样二阶矩分解最大归一化误差 {d.decomposition_error.max():.3g}。重构最大相对误差 {m.residual.max():.3g}。21 个新解中仅 {int((m.converged==True).sum())} 个达到严格梯度阈值。其余为预算内数值解。'
    )
    p(
        "\n数据、求解限制、统计单位与隐私范围见 [复现说明](README.md)。单次零置邻接整体标定不覆盖联合发布。固定学习率与裁剪来自实验四 MF 配置，不能外推到逐组调参。历史实验曾使用官方数据，本次锁参与测试隔离不代表跨实验完全独立。"
    )
