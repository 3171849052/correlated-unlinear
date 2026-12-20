# 六组配对重放

保留原 r100 的四列值，补算 IID 干净及加噪二阶矩。每个块复用相同 CUDA 流，逐种子逐步核对 IID 一阶矩。两种干净分母共用参考梯度，两个加噪分母分别使用各自分子的同一条噪声。稳定常数在根号外，省略学习率。沿用 100 个完整种子和 10000 次配对 bootstrap。validation.log 另列末步 MF 减 IID 的配对均值差逐点 95% 区间。

蓝线为 IID，橙线为 MF。三张图均使用对数纵轴，横轴为线性逻辑步。图中均为累计向量平方范数的跨种子均值，阴影为逐点 95% 区间。第 705 步相对降幅依次为 98.36%、98.11%、88.77%。加噪二阶矩下的相对差距较小，分母与噪声共同变化，不能仅据此判定抵消机制受损。该响应不包含分母变化作用于干净一阶矩的误差。

在项目根目录运行以下命令复现。

```bash
source env.sh
export TMPDIR=/dev/shm PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
python exp2/extend.py
python exp2/plot_six.py
```
