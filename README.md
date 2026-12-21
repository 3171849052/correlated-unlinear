# 相关噪声与 Adam 响应实验

| 实验目录 | 研究内容 | 结果 |
| --- | --- | --- |
| [exp-1-correlated-noise-replay](exp-1-correlated-noise-replay/) | BERT-Tiny 在 AG News 上的参考训练及 SGD、Adam 噪声重放 | [报告](exp-1-correlated-noise-replay/REPORT.md) · [图集](exp-1-correlated-noise-replay/outputs/figures.pdf) |
| [exp-2-adam-first-moment](exp-2-adam-first-moment/) | 100 个配对种子下的 Adam 一阶矩累计响应 | [结果](exp-2-adam-first-moment/RESULTS.md) |
| [exp-3-six-group-replay](exp-3-six-group-replay/) | 六组配对重放，比较干净与加噪二阶矩 | [结果](exp-3-six-group-replay/six/README.md) |
| [exp-4-stp-eight-groups](exp-4-stp-eight-groups/) | 八组 STP 稳定系数消融 v1.2 | [报告](exp-4-stp-eight-groups/c4f9e07d34877f53/README.md) |
| [exp-5-stp-ten-groups](exp-5-stp-ten-groups/) | 十组 STP 稳定系数消融 v1.3，配对比较 MF 与 IID | [报告](exp-5-stp-ten-groups/v13_2529a416f952dd8b/README.md) |
| [exp-7-local-cumulative-response](exp-7-local-cumulative-response/) | 五个累计起点下的等方差 Adam 与 STP 响应 | [报告](exp-7-local-cumulative-response/13b8320f50831c0b/README.md) |

## 复现

所有实验共用实验一的参考轨迹。先从仓库根目录执行以下命令，再按[实验一说明](exp-1-correlated-noise-replay/README.md)、[实验二说明](exp-2-adam-first-moment/README.md)或表中对应报告操作。

```bash
cd exp-1-correlated-noise-replay
```

实验 3 至 5 的归档报告中，“原项目根目录”和“项目根目录”均指上面的实验一目录。保留各目录间的相对符号链接，原命令中的 exp2/ 会指向实验二及后续实验的对应脚本和结果。重新运行可能覆盖已有输出。

原始梯度、检查点和衍生统计来自非 DP 参考训练，请留在受控环境中。
