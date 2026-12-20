from gate import *
import pandas as pd

T, B, k = gate()
path = o / "r20"
r = pd.read_csv(path / "trajectory.csv", index_col=0)
d = pd.read_csv(path / "dynamic.csv")
s = pd.read_csv(path / "strata.csv")
m = pd.read_csv(path / "means.csv")
p = json.loads((o / "privacy.json").read_text())


def ratio(name):
    z = r.loc[name]
    return f"{z.estimate:.6f} | [{z.low:.6f}, {z.high:.6f}]"


def diag(name):
    q = m[m.mechanism == name].sum(numeric_only=True)
    a = s[(s.mechanism == name) & (s.vhat1_upper <= 1e-16) & (s.vhat1_upper > 0)].sum(
        numeric_only=True
    )
    return f"| {name} | {np.sqrt(q.err1/q.adam):.3g} | {np.sqrt(q.high/q.adam):.3g} | {a.second_share:.4%} | {a.true_share:.4%} | {q.excluded/q.adam_all:.4g} |"


z = r.loc["adam_all"]
e = pd.read_csv(o / "reference_eval.csv")
count = s[(s.mechanism == "IID") & (s.vhat1_upper <= 1e-16) & (s.vhat1_upper > 0)][
    "count"
].sum()
txt = f"""# 固定 BERT-Tiny 微调梯度上的相关噪声响应

**在同一条梯度轨迹上，Dense MF 相对 IID 将 Adam 完整轨迹平方扰动降低了 {1-z.estimate:.3%}，配对 95% 区间为 [{1-z.high:.3%}, {1-z.low:.3%}]。SGD 的解析降幅为 {1-p["R_sgd"]:.3%}。** 这一结果只刻画噪声如何通过优化器传播。它不能推出闭环私有训练中的准确率、收敛性或泛化性能。

## 第一阶段

AG News 全训练集 120,000 条，官方测试集 7,600 条。冻结整个嵌入模块，保留 dropout，学习率 0.00005，全局逐样本裁剪阈值 1，标准 Adam。单张 2080 Ti 试跑 512 条的峰值预留为 1890 MiB，物理批与逻辑批均取 512，尾批 192。正式峰值已分配 1833.39 MiB，峰值预留 1892 MiB。

| 更新步 | 测试准确率 | 提升百分点 | 训练损失 | 测试损失 | 裁剪比例 |
|---:|---:|---:|---:|---:|---:|
| 0 | 19.86% | 0 | — | 1.4062 | — |
| 235 | 86.24% | 66.38 | 0.7792 | 0.4367 | 95.53% |
| 470 | 87.70% | 67.84 | 0.4663 | 0.5022 | 38.00% |
| 705 | 88.43% | 68.58 | 0.5264 | 0.5273 | 20.09% |

第 3 周期准确率最高，测试损失在第 1 周期后回升。按预定终点验收，未按测试集调参。共裁剪 184,350 / 360,000 个样本参与事件。每个样本间隔 235 步出现 3 次。192 条尾批整批与拆批检查均通过。用保存的梯度重建模型后，参数最大绝对偏差约 1.2e-7。参考训练无隐私保证。

## 第二阶段

置零邻接，不使用采样放大。整体查询 RDP 校准得到 ε={p["epsilon"]:.9f}，δ=1e-5，乘数 {p["multiplier"]:.9f}。IID 时间敏感度 √3，MF 约 1。JAX Privacy 的固定周期求解对共同参与列施加正交约束。三次参与 Gram 块绝对值和上界与同向扰动可达下界在数值容差内一致。矩阵条件数 {p["cond"]:.3f}，相对分解残差 {p["residual"]:.2e}。

5 次预跑后扩展到 20 个配对种子，包含原 5 个。区间基于 10,000 次配对 bootstrap，只包含噪声抽样变异。全轨迹比按时间和种子汇总能量后相除。低于 1 表示 MF 扰动更小。

| 完整轨迹指标 | 估计 | 95% 区间 |
|---|---:|---:|
| SGD 解析 | {p["R_sgd"]:.6f} | 确定值 |
| SGD 全坐标重放 | {ratio("sgd_all")} |
| Adam 全坐标真实响应 | {ratio("adam_all")} |
| SGD 正则坐标 | {ratio("sgd")} |
| Adam 一阶 | {ratio("first")} |
| Adam 前两阶之和 | {ratio("le2")} |
| Adam 正则坐标真实响应 | {ratio("adam")} |
| L₁ | {ratio("L1")} |
| L₂ | {ratio("L2")} |
| Lₕ | {ratio("Lh")} |
| 总迁移差异 | {ratio("Ltotal")} |

最后一步 Adam 全坐标比为 {d.adam_all.iloc[-1]:.6f}。分解使用 413,557 / 413,572 个初始二阶矩为正的坐标。其余 15 个坐标仅计入全坐标真实响应。

![扰动比](outputs/03_ratios.png)

## 局部近似诊断

下表给出整条轨迹上的相对均方根误差。小初值组含 {count} 个坐标，满足 0 < 首步偏差校正二阶矩 ≤ 1e-16。分组仅用于诊断，未据此筛选主分析坐标。

| 机制 | 一阶误差 | 前两阶误差 | 小初值组占纯二阶能量 | 小初值组占真实能量 | 排除坐标占真实能量（比例） |
|---|---:|---:|---:|---:|---:|
{diag("IID")}
{diag("MF")}

两种近似的误差都超过真实响应本身，加入二阶项后更大。二阶项与余项强烈抵消，不能把 L₂ 和 Lₕ 当成独立因果贡献。真实响应直接由加噪与干净 Adam 更新之差累计，避免从巨大交叉项反算小量时的精度损失。独立递推和中心差分验证见 audit.log、response.py。

[图集](outputs/figures.pdf) · [逐步均值](outputs/r20/means.csv) · [完整轨迹与区间](outputs/r20/trajectory.csv) · [分组统计](outputs/r20/strata.csv) · [复现说明](README.md)
"""
Path("REPORT.md").write_text(txt)
if (path / 'matched.txt').exists():
    with Path('REPORT.md').open('a') as f:
        f.write("""
## 同边际方差辅助对照

以逐步方差匹配 MF、时间上独立的高斯噪声为分母，MF 的全坐标轨迹比在 SGD 为 0.006496，在 Adam 为 0.973413（配对 95% 区间 0.973251–0.973580）。因此在本轨迹上，保持各步方差相同后，时间相关性对应的 Adam 扰动降幅约为 2.66%。该对照不具备主实验的同预算解释。[辅助结果](outputs/r20/matched.txt)
""")
