from metrics import *
import scipy.stats as st

check()
M = manifest()
lock = locked(M)
choices = {"mf": "mf", "iid": "iid", **lock["choices"]}
m = pd.read_csv("matrix_metrics.csv").set_index("name")
v = pd.read_csv("validation.csv").set_index("name")
assert set(m.index) == set(v.index) == set(M)
assert all(m.loc[n, "key"] == M[n] for n in M)
w = pd.read_csv("windows.csv")
sp = pd.read_csv("spectrum.csv")
seeds = cfg["test"]
labels = {
    "mf": "原始 MF",
    "iid": "IID",
    "A": "A 动量累计",
    "B": "B 固定平均方差",
    "C": "C 指数遗忘",
    "D": "D 多尺度",
    "E": "E 逐步方差固定",
    "FS": "F · S",
    "FH": "F · SH",
    "F99": "F · γ=0.99",
    "C99": "C · γ=0.99",
}
colors = [
    "#243c59",
    "#a15224",
    "#037865",
    "#653d87",
    "#3463ae",
    "#a6385a",
    "#72643b",
    "#ca5710",
    "#2f7487",
    "#704553",
    "#2e6040",
]


def draw_grid():
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for ax, j in zip(axes.flat, "BCDE"):
        opts = groups[j]
        y = 100 * v.loc[opts].accuracy
        x = np.arange(len(opts))
        ax.plot(x, y.to_numpy(), color="#24658a", lw=1.4)
        ax.scatter(x, y, s=36, color="#24658a", label="2026")
        ax.axhline(100 * v.accuracy.mf, ls="--", color="#994914", label="MF")
        ax.set(
            xticks=x,
            xticklabels=cfg["grid"][j],
            ylabel="Validation (%)",
            title=j + "  " + dict(B="lambda", C="gamma", D="p", E="gamma")[j],
        )
        ax.legend(fontsize=8)
    save(fig, "grid")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for (j, n), c in zip(choices.items(), colors):
        a = sp[sp.name == n]
        for ax, col in zip(axes, ["raw", "momentum"]):
            ax.plot(a.frequency, a[col], color=c, label=j, lw=1.4)
    for ax, title in zip(axes, ["Before momentum", "After momentum"]):
        ax.set(
            yscale="log",
            xscale="symlog",
            xlim=(0, 0.5),
            title=title,
            xlabel="Cycles per step",
            ylabel="Noise energy",
        )
        ax.set_xscale("symlog", linthresh=0.004)
        for f in [1 / 211, 0.1]:
            ax.axvline(f, ls=":", color="grey")
    axes[1].legend(loc="upper left", bbox_to_anchor=(1, 1))
    save(fig, "spectrum")
    fig, axes = plt.subplots(1, 3, figsize=(12, 10), sharey=True)
    for ax, kind in zip(axes, ["raw", "momentum", "forget"]):
        if kind == "forget":
            cols = cfg["grid"]["C"]
            z = m.loc[names, ["J" + str(x) + "_ratio" for x in cols]].values
        else:
            cols = cfg["windows"]
            z = (
                w[(w.kind == kind) & (w.group == "all")]
                .pivot(index="name", columns="length", values="mean_ratio")
                .loc[names, cols]
                .values
            )
        ax.imshow(np.log2(z), cmap="RdBu_r", vmin=-2, vmax=2, aspect="auto")
        for i, j in np.ndindex(z.shape):
            ax.text(
                j,
                i,
                f"{z[i,j]:.2g}",
                ha="center",
                va="center",
                fontsize=7,
                color="white" if abs(np.log2(z[i, j])) > 1.3 else "black",
            )
        ax.set(
            xticks=range(len(cols)),
            xticklabels=cols,
            yticks=range(len(names)),
            yticklabels=names,
            title=kind + " / MF",
        )
        ax.tick_params(axis="x", rotation=40)
    save(fig, "heatmap")


draw_grid()


def compare(x):
    d = x.mean()
    h = 2.776 * x.std(ddof=1) / np.sqrt(len(x))
    return d, d - h, d + h


def interval(x):
    return "%+.3f [%+.3f, %+.3f]" % compare(x)


def wtl(x):
    return "/".join(str(int(a)) for a in [sum(x > 0), sum(x == 0), sum(x < 0)])


def table(head, rows):
    p("|" + head + "|")
    p("|" + "---|" * (head.count("|") + 1))
    for row in rows:
        p("|" + "|".join(map(str, row)) + "|")


def picture(n):
    p(f"\n![{n}]({n}.png)\n")


rank = []
unique = m.drop_duplicates("key")
for subset, g in [("all", unique), ("without_iid", unique.drop("iid"))]:
    for col in [
        "ratio",
        "peak_to_mean",
        "first10",
        "filter_ratio",
        "raw_high_share",
        "momentum_high_share",
        "Lratio",
        "momentum_sum_ratio",
        "momentum_end_ratio",
        "noise",
        "projection",
        "before_relative",
    ] + ["J" + str(g) for g in cfg["grid"]["C"]]:
        rank.append(
            dict(
                subset=subset,
                N=len(g),
                metric=col,
                accuracy=g[col].corr(v.accuracy, method="spearman"),
                loss=g[col].corr(v.loss, method="spearman"),
            )
        )
pd.DataFrame(rank).to_csv("rank.csv", index=False)
ce = []
for c, e in zip(groups["C"], groups["E"]):
    ce.append(
        dict(
            C=c,
            E=e,
            c_key=M[c],
            e_key=M[e],
            gamma=float(c[1:]),
            C_val=v.accuracy[c],
            E_val=v.accuracy[e],
            difference=100 * (v.accuracy[e] - v.accuracy[c]),
            cov_change=m.cov_change[e],
            max_deviation=m.deviation[e],
        )
    )
pd.DataFrame(ce).to_csv("ce.csv", index=False)
# Validation-only files never need test scores.
if "--validation" in sys.argv:
    sys.exit(0)
diagnostics()
d = pd.read_csv("diagnostics.csv")
dv = d[d.seed == 2026]
fig, axes = plt.subplots(3, 3, figsize=(13, 9))
for axrow, center in zip(axes, [1, 212, 423]):
    for ax, metric in zip(axrow, ["update", "v", "inverse"]):
        for (j, n), color in zip(choices.items(), colors):
            a = dv[(dv.key == M[n]) & ((dv.step - center).abs() <= 10)]
            ax.plot(a.step, a[metric], color=color, label=j)
        ax.set(title=metric, xlabel="Step", yscale="log")
        ax.axvline(center, ls=":", color="grey")
axes[0, 2].legend(loc="upper left", bbox_to_anchor=(1, 1), fontsize=8)
save(fig, "boundary")
runs = []
tests = []
acc = {}
loss = {}
summary = []
for s in cfg["val"] + seeds:
    keys = dict.fromkeys(M.values() if s == 2026 else [M[n] for n in choices.values()])
    rr = [result(k, s) for k in keys]
    assert len({(r["initial"], r["order"]) for r in rr}) == 1
    for r in rr:
        f = out / f'{"val" if s==2026 else "test"}_{s}_{r["key"]}'
        assert (
            sha(f.with_suffix(".pt")) == r["model"]
            and sha(f.with_suffix(".npy")) == r["diagnostics"]
        )
    runs.extend(rr)
Path("runs.json").write_text(json.dumps(runs, indent=2))
for j, n in choices.items():
    k = M[n]
    hits = []
    l = []
    for s in seeds:
        r = result(k, s)
        a, h = r["test"]
        hits.append(100 * a)
        l.append(h)
        tests.append(
            dict(
                method=j,
                name=n,
                key=k,
                seed=s,
                accuracy=a,
                loss=h,
                seconds=r["seconds"],
                peak=r["peak"],
                run=sha(out / f"test_{s}_{k}.json"),
            )
        )
    acc[j] = np.array(hits)
    loss[j] = np.array(l)
pd.DataFrame(tests).to_csv("test_by_seed.csv", index=False)
extra = [("C", "A"), ("B", "A"), ("D", "A"), ("FH", "A"), ("F99", "C99"), ("E", "C")]
for j, ref in [(j, b) for j in choices for b in ("mf", "iid")] + extra:
    delta = acc[j] - acc[ref]
    mu, lo, hi = compare(delta)
    summary.append(
        dict(
            method=j,
            name=choices[j],
            key=M[choices[j]],
            baseline=ref,
            reference_key=M[choices[ref]],
            mean_pct=acc[j].mean(),
            sd_pct=acc[j].std(ddof=1),
            loss=loss[j].mean(),
            loss_sd=loss[j].std(ddof=1),
            delta_pp=mu,
            lower=lo,
            upper=hi,
            wins=sum(delta > 0),
            ties=sum(delta == 0),
            losses=sum(delta < 0),
            primary=(j, ref) == ("C", "mf"),
            **{f"d{s}": x for s, x in zip(seeds, delta)},
        )
    )
pd.DataFrame(summary).to_csv("paired_summary.csv", index=False)
fig, axes = plt.subplots(1, 3, figsize=(13, 6))
for ax, ref in zip(axes, ["iid", "mf", "mf"]):
    for j in list(choices)[2:]:
        delta = acc[j] - acc[ref]
        mu, lo, hi = compare(delta)
        ax.scatter(delta, [j] * 5, color="#235b86", alpha=0.65)
        ax.errorbar(mu, j, xerr=mu - lo, color="#c35600", fmt="D", capsize=4)
    ax.axvline(0, ls="--", color="grey")
    ax.set_xlabel("Accuracy vs " + ref + " (pp)")
axes[2].set_xlim(-0.5, 0.5)
axes[2].set_title("Detail near zero")
save(fig, "pairs")
states = {"baseline": "基线", "converged": "收敛", "approx": "近似"}


def fmt(z):
    return f"{z:.4g}"


def pct(n):
    return f"{100*v.accuracy[n]:.3f}"


def bracket(j, q):
    return interval(acc[j] - acc[q])


def gridchoice(opts):
    return (
        min(opts, key=lambda n: (-v.accuracy[n], v.loss[n], names.index(n)))
        if opts
        else "无合格点"
    )


def rows(j, n):
    r = m.loc[n]
    return [
        labels[j],
        n,
        states[r.status],
        fmt(r.ratio),
        fmt(r.filter_ratio),
        fmt(r.Lratio),
        fmt(r.momentum_sum_ratio),
        pct(n),
        f"{acc[j].mean():.3f} ± {acc[j].std(ddof=1):.3f}",
        f"{loss[j].mean():.4f}",
        bracket(j, "mf"),
    ]


def turn(j):
    ns = groups[j]
    return (
        "、".join(
            n
            for i, n in enumerate(ns)
            if 0 < i < len(ns) - 1
            and v.accuracy[n] > max(v.accuracy[ns[i - 1]], v.accuracy[ns[i + 1]])
        )
        or "无"
    )


with open("REPORT.md", "w") as fp:

    def p(x=""):
        print(x, file=fp)

    p("# 实验十｜动量与时间尺度设计能否提高分类准确率？\n")
    table(
        "方法|锁定|状态|单步比|滤波比|累计比|动量累计比|验证 %|测试 % 均值 ± 样本标准差|交叉熵|对 MF 差及 95% 区间（百分点）",
        [rows(j, n) for j, n in choices.items()],
    )
    p(
        "\n滤波比为动量后能量除以原能量，其他三个比值均相对 MF。累计列求所有前缀能量之和。A 与 C1、固定 C0.99 与相应的网格点共用验证记录。F 的三个对照均独立报告。"
    )
    mu, lo, hi = compare(acc["C"] - acc["mf"])
    p(
        f'\n**主比较**为 {choices["C"]} 对 MF。配对准确率差 {bracket("C","mf")} 个百分点，胜平负 {wtl(acc["C"]-acc["mf"])}。'
        + ("区间跨零，不能确认稳定提升。" if lo <= 0 <= hi else "区间不包含零。")
        + ("该点等于 A，只能解释为全局动量累计。" if choices["C"] == "C1" else "")
        + "其他比较均为探索性，未校正多重比较。"
    )
    if Path("conclusion.md").exists():
        p("\n"+Path("conclusion.md").read_text())
    p("\n## 五种子配对测试\n")
    table(
        "方法|3026|3027|3028|3029|3030|对 MF 胜平负|对 IID 差和区间|对 IID 胜平负",
        [
            [
                j,
                *[f"{x:.3f}" for x in y],
                wtl(y - acc["mf"]),
                bracket(j, "iid"),
                wtl(y - acc["iid"]),
            ]
            for j, y in acc.items()
        ],
    )
    p("\n下表逐种子列出测试交叉熵。\n")
    table(
        "方法|3026|3027|3028|3029|3030|样本标准差",
        [
            [j, *[f"{x:.4f}" for x in y], f"{y.std(ddof=1):.4f}"]
            for j, y in loss.items()
        ],
    )
    picture("pairs")
    table(
        "比较|差及 95% 区间（百分点）|胜平负",
        [[j + " − " + q, bracket(j, q), wtl(acc[j] - acc[q])] for j, q in extra],
    )
    p("\n## 单种子网格与稳健性\n")
    p(
        "采用本轮指令的单一验证种子 2026，三轮末准确率最大优先，其次为交叉熵较低、网格登记较早。扫描完整范围，严格峰值须高于左右两邻点。组内最佳全部进入测试。推荐仅在验证严格超过 MF 时切换。排除近似解一列只重查验证，不增加测试候选。\n"
    )
    table(
        "组|严格局部峰值|锁定|验证推荐|排除近似解",
        [
            [
                j,
                turn(j),
                choices[j],
                lock["recommend"][j],
                gridchoice([n for n in groups[j] if m.status[n] != "approx"]),
            ]
            for j in "BCDE"
        ],
    )
    picture("grid")
    table(
        "矩阵|状态|迭代|残差|本目标比|单步比|前十步占比 %|峰值步|峰均比|累计比|验证 %|验证损失",
        [
            [
                n,
                states[r.status],
                int(r.iterations) if pd.notna(r.iterations) else "—",
                fmt(r.kkt) if pd.notna(r.kkt) else "—",
                fmt(r.objective_ratio),
                fmt(r.ratio),
                f"{100*r.first10:.3f}",
                int(r.peak),
                fmt(r.peak_to_mean),
                fmt(r.Lratio),
                pct(n),
                f"{v.loss[n]:.5f}",
            ]
            for n, r in m.iterrows()
        ],
    )
    p("\n## 固定方差与求解域\n")
    table(
        "γ|C 验证 %|E 验证 %|E−C 百分点|E 协方差相对变化|E 最大方差偏差",
        [
            [
                r["gamma"],
                pct(r["C"]),
                pct(r["E"]),
                f'{r["difference"]:+.3f}',
                fmt(r["cov_change"]),
                fmt(r["max_deviation"]),
            ]
            for r in ce
        ],
    )
    p("\nE 和 C 的各自最优点可能不同，两者测试差不能识别固定方差的因果效应。\n")
    table(
        "放宽对照|起点|最大跨轮内积绝对值|目标降幅 %|归一化对偶间隙|测试差及区间",
        [
            [
                n,
                m.source[n],
                fmt(m.offdiag[n]),
                f"{m.improvement[n]*100:.6f}",
                fmt(m.gap[n]),
                bracket(n, r),
            ]
            for n, r in [("FS", "mf"), ("FH", "A"), ("F99", "C99")]
        ],
    )
    picture("spectrum")
    picture("heatmap")
    picture("boundary")
    p("\n## 代理与泛化\n")
    p(
        f"按摘要去重后 {len(unique)} 个矩阵。下列 Spearman 秩相关依次针对验证准确率与交叉熵。全体与去掉 IID 使用相同指标。不同组的关联不能解释为因果。\n"
    )
    table(
        "指标|准确率|交叉熵|去 IID 准确率|去 IID 交叉熵",
        [
            [col, *[f"{x:.3f}" for x in a[["accuracy", "loss"]].to_numpy().flatten()]]
            for col, a in pd.DataFrame(rank).groupby("metric", sort=False)
        ],
    )
    if Path("interpretation.md").exists():
        p("\n" + Path("interpretation.md").read_text())
    p("\n## 审计、失败与复用\n")
    p(
        f'本轮正式验证 {len(unique)} 次，测试 {len(runs)-len(unique)} 次，共 {len(runs)} 次，五步冒烟 {len(list(out.glob("smoke_*.json")))} 次。正式训练累计 {sum(r["seconds"] for r in runs)/3600:.2f} 卡时，CUDA 峰值分配 {max(r["peak"] for r in runs)/2**30:.2f} GiB。最大重构误差 {m.residual.max():.3g}，二阶矩分解最大归一化误差 {d.decomposition_error.max():.3g}。'
    )
    p(
        "\n矩阵别名为 "
        + "、".join(" = ".join(a.index) for _, a in m.groupby("key") if len(a) > 1)
        + "。测试别名按相同摘要合并。"
    )
    p(
        "\n正式训练情况见"
        + (
            "本地 failures.log。"
            if Path("failures.log").exists()
            else "运行清单，未记录训练失败。"
        )
        + "数值迭代和近似解逐项列于完整网格及 solver_trace.csv。"
    )
    p(
        "\n本实验再次使用历史基准和测试种子，验证只用一个种子。五对测试的 t 区间无法涵盖选择过程的不确定性。单次整体隐私标定不覆盖多次搜索、联合发布与非私有诊断。复现、指标定义及约束检查见 [README](README.md)。"
    )
