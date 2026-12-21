# 实验七 · 不同累计起点下的等方差累计响应

[正式报告](13b8320f50831c0b/README.md) · [计算方法](methods.md) · [验收记录](13b8320f50831c0b/checks.json)

在本目录运行。正式环境沿用实验六的 Python 3.9、PyTorch 2.6、NumPy、pandas、Matplotlib、nvcc 和四块 RTX 2080 Ti。需要本地实验一 G.npy 与 config.json、实验二 strategy.npz、实验六 fe54d262509740c0 下的 manifest.json、逐种子 NPY 和 ratios.csv。

```bash
bash run.sh
```

脚本先编译、验证合成数据，再按种子校验实验六归档。相同配置重跑会复核已有文件，仅计算缺失种子。写完单个种子后原子改名。单独运行合成测试可在编译后执行 `source env.sh && python replay.py --test`。请保持 Python 断言启用。

已有结果可在 CPU 上使用以下命令。重新统计需要本地保留的 100 个 NPY，重绘及生成表格只需 CSV。analysis.md 记录本次结果的人工解读，换数据后需重新核对。

```bash
mkdir -p .tmp
source env.sh
D=13b8320f50831c0b
python summarize.py "$D"
python tests/archive.py "$D"
python plot.py "$D"
python report.py "$D"
```

manifest.json 保存配置、环境及 SHA-256。每个种子文件为 FP64 数组 [14,2760]，按仅一阶矩、Adam、STP 五档降序排列，每对先 IID 后 MF。列按起点升序拼接，各段包含起点到第 705 步。原始数组沿用仓库忽略规则，仅留在受控环境。
