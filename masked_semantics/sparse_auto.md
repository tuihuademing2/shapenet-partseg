# 两阶段稀疏预测验证

沿用[真实先验实验](spatial.md)的 1867 件验证物体、16 类、采样种子 42 和每件 1024 点。FPS 由全部几何选点。第一阶段 O7 仅接收选出的点及法向量和已知物体类别，XYZ 按所选点重新居中并缩放。第二阶段 semantic.pt 接收完整几何和第一阶段硬标签。合并时保留全部第一阶段预测。另跑 O7 直接分割 1024 点，预测不传入两阶段流程。

[明细汇总](sparse_auto.csv)均为百分数。prior 为稀疏预测准确率，query、geometry、oracle、direct_query 依次为同一批剩余点上自动先验、纯几何、真实先验和直接 O7 的准确率。edge 和 small 仅统计剩余点中的边界及小部件（整件占比不超过 5%）。shared 只统计两种采样共同留下的点。accuracy、instance、class 统计合并后的完整预测。

|先验数|共同剩余点准确率 FPS 减随机|完整 Instance mIoU FPS 减随机|完整 Instance mIoU FPS 减直接 O7|
|---|---:|---:|---:|
|256|+1.746 [1.571, 1.917]|+3.560 [3.087, 4.044]|−7.279 [−7.799, −6.753]|
|512|+0.155 [0.030, 0.277]|+0.224 [−0.048, 0.489]|−1.611 [−1.916, −1.316]|

单位为百分点。按物体配对重采样 5000 次，区间为 2.5% 和 97.5% 分位数。单次采样和固定模型的结果不包含重训或更换采样种子的波动。512 点时 FPS 自身剩余点准确率略低于随机，比较共同点时方向相反。O7 在 1024 点训练，补全模型在约 80% 真实上下文训练，两者均未针对新任务微调。

使用 meg2text 从项目根目录运行。先按 spatial.md 生成真实先验对照明细。自动预测明细已存在时跳过第一条 Python 命令。

```bash
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
python -m masked_semantics.sparse_auto
python -m masked_semantics.sparse_summary
```

输出位于 runs/masked_sparse_auto/。统计程序检查物体序号、类别、边界与共同点数量是否和上一轮匹配。
