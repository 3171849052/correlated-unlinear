from pathlib import Path
import json, pandas as pd, sys

p = Path(sys.argv[1])
cp = pd.read_csv(p / "checkpoints.csv", dtype={"delta": str})
checks = json.loads((p / "checks.json").read_text())
text = Path("summary.md").read_text()
for t in [705, 1, 235, 470]:
    a = cp[cp.step == t].reset_index(drop=True)
    text += f"""
### 第 {t} 步

仅一阶矩由 {a.exp5[0]:.9f} 变为 **{a.ratio[0]:.9f}**，95% 区间 [{a.low[0]:.9f}, {a.high[0]:.9f}]。

|方法|实验五各自带噪|实验六干净|实验六各自带噪|实验六共享 IID|
|---|---:|---:|---:|---:|
"""
    for i in range(1, 16, 3):
        name = "Adam" if i == 1 else "STP " + a.delta[i]
        text += (
            f"|{name}|{a.exp5[i+1]:.9f}|"
            + "".join(f"{x:.9f}|" for x in a.ratio[i : i + 3])
            + "\n"
        )
text += """
[报告步及区间](checkpoints.csv) · [逐步比值与绝对能量](ratios.csv) · [逐种子能量](responses.parquet) · [方差](variance.csv)

采用 10,000 次配对自助重采样，种子 20261221。每次用同一组多项分布计数对两次实验的全部配置和报告步加权，重算均值之比，取 2.5% 和 97.5% 分位数。区间只描述固定轨迹的噪声抽样波动。共享组在实验五无对应值。

## 图形
"""
for i, title in enumerate(
    ["输入方差比", "主曲线", "稳定系数", "实验五与六", "共享 IID 的影响"], 1
):
    text += f"\n### [{title}](figures/{i}.svg)\n\n![{title}](figures/{i}.png)\n"
text += Path("methods.md").read_text()
for k, v in checks.items():
    if isinstance(v, dict):
        text += f"|{k}|{v['max_error']:.3g}|{v['limit']:.1g}|\n"
(p / "README.md").write_text(text)
