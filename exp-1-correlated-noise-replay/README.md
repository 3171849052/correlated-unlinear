# BERT-Tiny 与 AG News 上的相关噪声重放

原规划见 [plan.txt](plan.txt)。结果见 [报告](REPORT.md) 和 [图集](outputs/figures.pdf)。所有路径相对本目录。原始梯度、检查点及衍生统计来自非 DP 参考训练，应留在受控环境。

## 环境和数据

使用 `conda activate coul`，然后运行 `source env.sh`。数据和权重均已就位，无需重新下载。

- [Google BERT-Tiny](https://huggingface.co/google/bert_uncased_L-2_H-128_A-2) 的 config.json、vocab.txt 和 pytorch_model.bin 位于 `../../models/bert-tiny/`。本次微调的完整初始与最终状态位于 `../../models/coul/`。
- [AG News](https://huggingface.co/datasets/fancyzhx/ag_news) 官方训练集和测试集 Parquet 及其分词缓存位于 `../../data/ag_news/`。标签依次为 World、Sports、Business、Sci/Tech。哈希见 inputs.sha256。
- 第一阶段和 5 次试跑在创建 coul 时使用克隆源 curve。试跑从本地 JAX Privacy 2.5.0 wheel 导入矩阵模块，该版本声明需要 Python 3.12。正式求解使用支持 Python 3.11 的 2.0.0，finish.sh 对两次矩阵逐元素核验。环境清单见 train_env.txt 和 coul_env.txt。
- 训练在一张 RTX 2080 Ti 上运行。Opacus 1.6.0 对 Linear 使用 Ghost Clipping，对 LayerNorm 使用快速梯度裁剪回退。直接使用快速裁剪优化器的 signal_skip_step 控制拆分。裁剪系数采用 Opacus 的 1e-6 数值稳定项。评估用 eval 模式。训练保留 dropout 0.1，所有嵌入参数冻结。固定随机种子 2026，不保证不同 GPU 或软件版本逐位一致。

## 重放已验收轨迹

在本目录执行以下命令会重写第二阶段输出。保留第一阶段，无需重新训练。parallel.sh 和 aux.sh 使用 4 张卡，各自按坐标块分工。

```bash
conda activate coul
source env.sh
python response.py
python audit.py
python solve.py
bash parallel.sh 5
python summary.py 5
bash parallel.sh 20
python summary.py 20
python plot.py
bash aux.sh
python verify.py
python report.py
```

报告脚本按本次第一阶段的数据量和评估结果编写。若重新采集需同步更新报告。从头复现时请在单独的同级目录复制脚本、创建 outputs 并为 train.py 指定新检查点目录，以免覆盖已验收文件。先运行 prepare.py 和 train.py，通过验收后再按上面的顺序执行。训练损失按实际样本平均，更新梯度按固定分母 512 归一化。indices.npy 每行对应一个周期，按 512 顺序切分得到实际批次。G.npy 行为逻辑步，列顺序见 config.json 的 parameters。

## 指标

- gate.py 核验第一阶段文件哈希及参与模式。solve.py 用固定参与位置、置零邻接和整体查询 RDP 进行校准。mf.npz 含策略 C、两种标定后的噪声变换 D 和协方差 K。privacy.json 含投影梯度收敛记录、条件数和敏感度。
- 每个 8192 坐标块使用 20261218 + 1000 × 重复编号 + 块编号作为 CUDA 随机种子，编号从零开始。20 次结果包括原来的 5 次，前 5 次逐项复核。用 float64 加权前缀和计算零初始矩，与逐步递推等价。
- r20/samples.csv.gz 每行是单个重复、机制和时间步的能量与内积。r20/means.csv 为重复均值。input 是累计噪声平方范数，sgd 和 adam 是正则集合的真实参数响应，后缀 _all 表示全部可训练坐标。first、second、le2、high 依次为一阶、纯二阶、前两阶之和与真实响应减前两阶的余项。a、b、c 分别对应噪声平方、曲率、耦合。ab 等交叉项为内积，使用能量恒等式时要乘 2。bias2 用独立样本间内积无偏估计，有限样本下允许负值。
- trajectory.csv 使用先汇总能量再相除的口径。gain 是 IID 减 MF，区间按完整的独立配对重复重采样 10000 次。dynamic.csv 区间为逐步区间，重采样 2000 次。matched 为相同边际方差的辅助对照，不主张其满足相同隐私预算。
