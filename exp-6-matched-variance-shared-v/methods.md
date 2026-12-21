
## 复现与验收

从实验六目录运行。Python 3.9、PyTorch 2.6、四块 2080 Ti，依赖 numpy、pandas、pyarrow 和 matplotlib。系统临时盘已满，本次在 .tmp 下安装 pyarrow 并编译。配置摘要包含输入、程序、设备和 Git 版本。

    mkdir -p .tmp
    source env.sh
    nvcc -O3 -arch=sm_75 -shared -Xcompiler -fPIC kernel.cu -o .tmp/exp6.so
    python -u replay.py >run.log
    D=$(sed -n '2p' run.log)
    python summarize.py "$D"
    python plot.py "$D"
    python report.py "$D"

实验五的 stp.py 链接失效，使用独立 CUDA 核。固定实验一梯度，保留每周期末 192 条尾批缩放。块长 8192，块号从零开始，按模 4 分配。每块按种子加块号以 FP64 生成一次坐标×时间高斯矩阵。三角求解后按逆矩阵行范数缩放 MF。Adam 衰减率 0.9 和 0.999，逐步偏差修正，分母加 1e-8。第 11 组读取第 4 组一阶矩和第 6 组分母。第 12 组使用同档第 10 组上一步和当前步二阶矩，独立累计一阶矩。未更新参数或乘学习率。

合成参考含 8 步、9 坐标，覆盖四档及第三步历史、相同输入、IID 隔离和拆块。前两个种子逐块核对首步响应向量，全量核对首步能量和归档 IID。普通组使用实验五引用的实验三逐种子 CSV，STP 使用实验五 replay.npy。实验五所有可比曲线通过全精度复核。共 1,903,500 条响应、11,280 条比值及 64 条报告记录。无失败项。

[配置](manifest.json) · [检查](checks.json) · [逐种子运行日志](run.log)

|检查|最大误差|阈值|
|---|---:|---:|
