from metrics import *
from scipy.stats import spearmanr
from scipy.stats import t as student
import warnings

check()
M = manifest()
lock = locked(M)
choices = {"mf": "mf", "iid": "iid", **lock["choices"]}
champ = lock["champion"]
metrics()
diagnostics()
m = pd.read_csv("matrix_metrics.csv").set_index("name")
v = pd.read_csv("validation.csv").set_index("name")
cur = pd.read_csv("curves.csv")
d = pd.read_csv("diagnostics.csv")
w = pd.read_csv("windows.csv")
labels = dict(
    mf="原始 MF",
    iid="IID",
    A="甲 归一化累计",
    B="乙 双向方差",
    C="丙 时间均匀",
    D="丁 去尺度",
    E="戊 分数差分",
)
stats = dict(approx="近似", direct="直接", converged="收敛", fallback="原解")


def interval(delta):
    avg = delta.mean()
    ci = delta.std(ddof=1) * 2.776 / np.sqrt(5)
    return avg, avg - ci, avg + ci


def show(x):
    return "%+.3f [%+.3f, %+.3f]" % interval(x)


def ids(j):
    return [float(n[1:]) for n in groups[j]]


acc = {}
ce = {}
runs = []
tests = []
summary = []
for s in [2026] + cfg["test"]:
    keys = list(
        dict.fromkeys(M.values() if s == 2026 else [M[n] for n in choices.values()])
    )
    rr = [result(k, s) for k in keys]
    assert len({(r["initial"], r["order"]) for r in rr}) == 1
    for r in rr:
        p = out / f'{"val" if s==2026 else "test"}_{s}_{r["key"]}'
        assert (
            sha(p.with_suffix(".pt")) == r["model"]
            and sha(p.with_suffix(".npy")) == r["diagnostics"]
        )
    runs.extend(rr)
Path("runs.json").write_text(json.dumps(runs, indent=2))
for j, n in choices.items():
    k = M[n]
    a = []
    losses = []
    for s in cfg["test"]:
        r = result(k, s)
        hit, l = r["test"]
        a.append(hit * 100)
        losses.append(l)
        tests.append(
            dict(
                method=j,
                name=n,
                key=k,
                seed=s,
                accuracy=hit,
                loss=l,
                seconds=r["seconds"],
                peak=r["peak"],
                run=sha(out / f"test_{s}_{k}.json"),
            )
        )
    acc[j] = np.array(a)
    ce[j] = np.mean(losses)
    for ref in ["mf", "iid"]:
        if ref not in acc:
            continue
pd.DataFrame(tests).to_csv("test_by_seed.csv", index=False)
for j, n in choices.items():
    for ref in ["mf", "iid"]:
        delta = acc[j] - acc[ref]
        mu, lo, hi = interval(delta)
        summary.append(
            dict(
                method=j,
                name=n,
                key=M[n],
                baseline=ref,
                mean_pct=acc[j].mean(),
                sd_pct=acc[j].std(ddof=1),
                loss=ce[j],
                delta_pp=mu,
                lower=lo,
                upper=hi,
                wins=sum(delta > 0),
                ties=sum(delta == 0),
                losses=sum(delta < 0),
                primary=j == champ and ref == "mf" and M[n] != M["mf"],
                **{f"d{s}": x for s, x in zip(cfg["test"], delta)},
            )
        )
pd.DataFrame(summary).to_csv("paired_summary.csv", index=False)
unique = m.drop_duplicates("key").copy()
unique["accuracy"] = v.accuracy
rank = []
for subset, g in [("all", unique), ("L<=1.20", unique[unique.Lratio <= 1.20])]:
    for col in [
        "Lratio",
        "ratio",
        "normalized",
        "noise",
        "projection",
        "uneven",
        "logVr",
        "before_relative",
        "after_relative",
    ]:
        rank.append(
            dict(
                subset=subset,
                count=len(g),
                metric=col,
                accuracy=g[col].corr(g.accuracy, method="spearman"),
                noise=g[col].corr(g.noise, method="spearman"),
            )
        )
ranks = pd.DataFrame(rank)
ranks.to_csv("rank.csv", index=False)
last = d[d.step == 633].copy()
dv = d[d.seed == 2026]
scale = []
for n in ["mf"] + groups["B"]:
    for s in last[last.key == M[n]].seed:
        a = last[(last.seed == s) & (last.key == M[n])].iloc[0]
        ref = last[(last.seed == s) & (last.key == M["mf"])].iloc[0]
        scale.append(
            dict(
                name=n,
                key=M[n],
                seed=s,
                run=a.run,
                match=a.match,
                raw_energy=a.CUU,
                matched_energy=a.matched_energy,
                energy_ratio=a.matched_energy / ref.CUU,
                raw_error=a.unscaled,
                matched_error=a.matched_error,
                shadow_opt=a.scaled,
            )
        )
pd.DataFrame(scale).to_csv("scale.csv", index=False)
fig, axes = plt.subplots(2, 3, figsize=(13, 7))
for ax, (j, opts) in zip(axes.flat, groups.items()):
    ax.plot(ids(j), 100 * v.loc[opts].accuracy, "o-")
    ax.axhline(100 * v.accuracy.mf, color="grey", ls="--")
    ax.set(
        title=j,
        xlabel={"B": "gamma", "E": "alpha"}.get(j, "rho"),
        ylabel="Validation (%)",
        xticks=ids(j),
    )
    ax.tick_params(axis="x", labelrotation=35)
axes.flat[-1].remove()
save(fig, "grid")
fig, axes = plt.subplots(1, 2, figsize=(9, 4))
for ax, col in zip(axes, ["accuracy", "loss"]):
    opts = groups["B"]
    ax.plot(
        m.loc[opts].ratio, v.loc[opts, col] * (100 if col == "accuracy" else 1), "o-"
    )
    ax.axvline(1, color="grey", ls="--")
    ax.set(
        xlabel="Measured step variance / MF",
        ylabel="Validation " + ("accuracy (%)" if col == "accuracy" else "loss"),
    )
save(fig, "variance")
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, x in zip(axes, ["Lratio", "normalized_ratio"]):
    for j, opts in groups.items():
        ax.scatter(m.loc[opts, x], m.loc[opts].noise_ratio, label=j)
    ax.scatter(1, 1, marker="*", color="black", label="MF")
    ax.set(xlabel=x, ylabel="Nonlinear noise response / MF", xscale="log", yscale="log")
    ax.legend()
save(fig, "response")
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for j, opts in groups.items():
    q = last[last.seed == 2026].set_index("key").loc[[M[n] for n in opts]]
    ax[0].scatter(np.sqrt(q.uu / 633), q.scaled, label=j)
    ax[1].scatter(q.unscaled, q.scaled, label=j)
for a, x in zip(ax, ["RMS direction norm", "Unscaled residual"]):
    a.set(xlabel=x, ylabel="Scale-adjusted residual")
    a.legend()
save(fig, "updates")
fig, axes = plt.subplots(2, 3, figsize=(13, 7))
for line, b in zip(axes, [211, 422]):
    for j, n in choices.items():
        a = cur[(cur.name == n) & ((cur.step - b).abs() <= 10)]
        for ax, col in zip(line, ["raw_10", "momentum_10", "D"]):
            ax.plot(a.step, a[col], label=j)
            ax.set(xlabel="Step", ylabel=col, yscale="log")
    for ax in line:
        ax.axvline(b + 0.5, ls="--", color="grey", lw=0.8)
axes[0, 0].legend(ncol=2)
save(fig, "boundary")
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for ax, ref in zip(axes, ["iid", "mf", "mf"]):
    for j in groups:
        delta = acc[j] - acc[ref]
        mu, lo, hi = interval(delta)
        ax.scatter(delta, [j] * 5, color="steelblue", alpha=0.6)
        ax.errorbar(mu, j, xerr=mu - lo, color="darkorange", fmt="D", capsize=4)
    ax.axvline(0, ls="--", color="grey")
    ax.set_xlabel("Paired difference vs " + ref + " (pp)")
axes[2].set_xlim(-0.65, 0.65)
axes[2].set_title("Detail near zero")
save(fig, "pairs")


def table(head, rows):
    print("|" + head + "|", file=fp)
    print("|" + "---|" * (head.count("|") + 1), file=fp)
    for row in rows:
        print("|" + "|".join(map(str, row)) + "|", file=fp)


def reportrow(j, n):
    r = m.loc[n]
    return [
        labels[j],
        lock["local"].get(j, "—"),
        n,
        "是" if j in groups and M[n] == M["mf"] else "否",
        stats[r.status],
        *[f"{x:.4f}" for x in [r.ratio, r.Lratio, r.normalized_ratio, r.noise_ratio]],
        f"{100*v.accuracy[n]:.3f}",
        f"{acc[j].mean():.3f} ± {acc[j].std(ddof=1):.3f}",
        f"{ce[j]:.4f}",
        show(acc[j] - acc["mf"]),
    ]


def win(n, kind, group):
    f = w[(w.name == n) & (w.kind == kind) & (w.group == group) & (w.length == 10)]
    return float(f["mean"].iloc[0])


def fold(n):
    return "原始 MF" if M[n] == M["mf"] else n


def vs(j):
    a = acc[j] - acc["mf"]
    return f"{show(a)}，胜平负 {sum(a>0)}/{sum(a==0)}/{sum(a<0)}"


def line(n):
    return last[(last.seed == 2026) & (last.key == M[n])].iloc[0]


def val(n):
    return f"{v.accuracy[n]*100:.3f}%"


def image(n, s):
    return f"![{s}]({n}.png)"


with open("REPORT.md", "w") as fp:

    def p(x):
        print("\n" + x + "\n", file=fp)

    p("# 实验九｜Adam 相关噪声与 AG News 分类")
    table(
        "方法|组内最佳|最终选择|复用 MF|状态|单步比|累计比|甲目标比|纯噪声比|验证 %|五种子测试 % ± 样本标准差|交叉熵|对 MF 差及 95% 区间（百分点）",
        [reportrow(j, n) for j, n in choices.items()],
    )
    p(
        "四项比值均以 MF 为 1。直接表示基线、解析构造或基线复用，无新增数值收敛声明。B1 与 MF 同一矩阵，E0 与 IID 同一矩阵。回退行展示基线成绩。"
    )
    p(
        f"预选冠军为{labels[champ]}，锁定 {fold(choices[champ])}。"
        + (
            "与原始 MF 相同，没有独立新方法可供主检验。"
            if M[choices[champ]] == M["mf"]
            else f"主比较对 MF 的配对差为 {vs(champ)}。"
            + (
                "区间包含零，五对样本不足以确认稳定提升。"
                if interval(acc[champ] - acc["mf"])[1]
                <= 0
                <= interval(acc[champ] - acc["mf"])[2]
                else "区间未包含零。"
            )
        )
        + "其余比较均为探索性，未做多重比较校正。"
    )
    p("## 测试明细")
    table(
        "方法|3026|3027|3028|3029|3030|对 MF 胜平负|对 IID 差及 95% 区间|对 IID 胜平负",
        [
            [
                labels[j],
                *[f"{x:.3f}" for x in y],
                *[
                    (
                        "/".join(
                            str(int(o))
                            for o in [
                                sum(y > acc[r]),
                                sum(y == acc[r]),
                                sum(y < acc[r]),
                            ]
                        )
                        if r != "delta"
                        else show(y - acc["iid"])
                    )
                    for r in ["mf", "delta", "iid"]
                ],
            ]
            for j, y in acc.items()
        ],
    )
    p(image("pairs", "配对差与区间，右侧放大零附近"))
    p("## 预登记网格与单种子转折")
    p(
        "按本轮要求采用 2026 一个验证种子，三轮后按验证准确率、交叉熵、原始 MF 优先、登记顺序裁决。ρ、γ、α 均只搜索预定范围。严格局部峰值须高于左右两个相邻网格点，端点与平台另看完整表。"
    )
    for j, opts in groups.items():
        peaks = [
            opts[i]
            for i in range(1, len(opts) - 1)
            if v.accuracy[opts[i]]
            > max(v.accuracy[opts[i - 1]], v.accuracy[opts[i + 1]])
        ]
        p(
            f"{labels[j]}的严格局部峰值为 "
            + ("、".join(peaks) or "无")
            + f'，组内最佳 {lock["local"][j]}，加入 MF 后选择 {fold(choices[j])}。'
        )
    table(
        "配置|状态|迭代|KKT|方差比|累计比|峰均比|甲目标比|纯噪声比|信号投影|验证 %|验证损失",
        [
            [
                n,
                stats[r.status],
                int(r.iterations) if pd.notna(r.iterations) else "—",
                f"{r.kkt:.1e}" if pd.notna(r.kkt) else "—",
                *[
                    f"{x:.5g}"
                    for x in [
                        r.ratio,
                        r.Lratio,
                        r.peak_to_mean,
                        r.normalized_ratio,
                        r.noise_ratio,
                        r.projection,
                    ]
                ],
                val(n),
                f"{v.loss[n]:.5f}",
            ]
            for n, r in m.iterrows()
        ],
    )
    p(image("grid", "各组验证曲线") + "\n\n" + image("variance", "乙组双向方差"))
    p("## 代理与真实路径")
    table(
        "指标|全部矩阵与验证准确率的秩相关|累计比 ≤1.20 子集",
        [
            [col, *[f"{z:.3f}" for z in g.accuracy]]
            for col, g in ranks.groupby("metric", sort=False)
        ],
    )
    p(
        f"有效算子按摘要去重后，全组 {len(unique)} 个，低累计比子集 {sum(unique.Lratio<=1.2)} 个。甲目标与完整纯噪声响应的 Spearman 相关分别为 "
        + "、".join(f"{x:.3f}" for x in ranks[ranks.metric == "normalized"].noise)
        + "。"
    )
    p(image("response", "累计与纯噪声响应"))
    p(
        "乙组按全程堆叠更新的均方根匹配 MF，以下是验证轨迹上的离线重算。累计能量比以配对 MF 为分母，误差相对本组累计影子方向能量。"
    )
    table(
        "配置|实测方差比|匹配系数|匹配后累计能量比|原影子误差|匹配后影子误差|最优去尺度误差",
        [
            [
                r["name"],
                f'{m.ratio[r["name"]]:.5f}',
                *[
                    f"{r[k]:.5f}"
                    for k in [
                        "match",
                        "energy_ratio",
                        "raw_error",
                        "matched_error",
                        "shadow_opt",
                    ]
                ],
            ]
            for r in scale
            if r["seed"] == 2026
        ],
    )
    p(
        "丙组按跨轮与轮内的所有十步窗口分别计算累计方差均值。均匀化只直接约束原始噪声的边际方差。"
    )
    table(
        "配置|边际方差离散度|log(Vr) 差分平方和|D 平均相对变化|跨轮原噪声|轮内原噪声|跨轮动量|轮内动量",
        [
            [
                n,
                *[
                    f"{x:.5g}"
                    for x in [
                        m.uneven[n],
                        m.logVr[n],
                        m.Dchange[n],
                        *[
                            win(n, k, g)
                            for k in ["raw", "momentum"]
                            for g in ["cross", "within"]
                        ],
                    ]
                ],
            ]
            for n in ["mf"] + groups["C"]
        ],
    )
    p(image("boundary", "锁定矩阵轮界前后十步"))
    p(
        "丁组用拟合样本确定唯一缩放，再固定它计算独立留出误差。表中后三列为实际验证轨迹对影子的累计诊断。"
    )
    table(
        "配置|拟合 b|留出最优 b|留出去尺度前|留出去尺度后|前偏差占比|后偏差占比|在线 b|在线原误差|在线调整后",
        [
            [
                n,
                *[
                    f"{x:.5f}"
                    for x in [
                        m.b[n],
                        m.b_holdout[n],
                        m.before_relative[n],
                        m.after_relative[n],
                        m.before_bias_share[n],
                        m.after_bias_share[n],
                        line(n).b,
                        line(n).unscaled,
                        line(n).scaled,
                    ]
                ],
            ]
            for n in ["mf"] + groups["D"]
        ],
    )
    p(image("updates", "更新均方根及尺度调整"))
    p("## 稳健性与限制")
    elig = m[~m.status.isin(["approx", "fallback"])]

    def rank_key(n):
        return (-v.accuracy[n], v.loss[n], n != "mf", names.index(n))

    alt = {
        j: min(["mf"] + [n for n in opts if n in elig.index], key=rank_key)
        for j, opts in groups.items()
    }
    p(
        "排除近似解后，按验证记录重新检查选择为 "
        + "、".join(j + " → " + fold(n) for j, n in alt.items())
        + "。仅解释已有测试，未为替代选择解锁额外测试。"
    )
    p(
        f'共 {len(unique)} 次有效验证训练、{len(runs)-len(unique)} 次独立测试训练。末轮模型与诊断摘要均已复核。正式训练共 {sum(r["seconds"] for r in runs)/3600:.2f} 卡时，最大显存分配 {max(r["peak"] for r in runs)/2**30:.2f} GiB。最大重构相对误差 {m.residual.max():.3g}，在线分解最大归一化误差 {d.decomposition_error.max():.3g}。尺度诊断缺失数 {d[["b","r","c","scaled","unscaled","match"]].isna().sum().sum()}。'
    )
    p(
        "验证仅一个种子，测试仅五对，且 AG News 官方测试集在前期研究中已经使用。固定超参数沿用实验八 MF 配置，不能外推到分别调学习率的情形。相关性仅供机制解释。复现、失败恢复和隐私边界见 [README](README.md)。"
    )
    if Path("interpretation.md").exists():
        p(Path("interpretation.md").read_text())
