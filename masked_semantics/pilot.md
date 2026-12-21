# Mask 自动纠错验证集预实验

使用固定的 320 件验证物体（随机种子 51，覆盖 15 类），每件 1024 点。DOD 概率来自已发布的三个模型。只给补全网络看其余四折的 DOD 硬预测，轮流遮挡一折，逐点拼回结果。评分时才使用验证标签。下表是 [三套掩码](pilot.csv)（42、7、2026）的平均 Instance mIoU（%）。三次使用同一批物体和同一组权重，不能据此估计重训方差。

| 权重 | DOD | 全部替换 | DOD 最大概率低于 0.6 时替换 | Mask 概率权重 25% | Mask 概率权重 50% |
|---|---:|---:|---:|---:|---:|
| 已发布语义模型 | 88.301 | 87.056 | 88.061 | 88.217 | 87.729 |
| 干净微调 | 88.301 | 87.066 | 88.056 | 88.235 | 87.729 |
| 5% 均匀噪声微调 | 88.301 | 86.903 | 88.028 | 88.170 | 87.597 |

两组微调都从 semantic.pt 出发，同一批 512 件训练物体，同序、同掩码，每件 205 个查询点。一次遍历，AdamW，学习率 0.0005，批量 16。噪声组以 5% 概率将上下文标签替换为同类物体的其他合法部件，监督目标保持不变。25% 融合下，干净组平均纠正 757 点、改错 1050 点，噪声组纠正 831 点、改错 1179 点。两组都未超过 DOD。随机翻转未模拟真实 DOD 错误的空间聚集性，下一步可用折外预测构造上下文并单独学习是否接受修改。

## CPU 复现

从仓库根目录运行。首次生成缓存需要 Python 3.11 以上的 hashlib.file_digest。已有缓存或训练输出时跳过对应生成命令，程序拒绝覆盖。使用本次实验的数据版本和清单顺序，缓存按验证集索引对齐。

```bash
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
envs="$HOME/software/miniconda3/envs"
py="$envs/meg2text/bin/python"
"$envs/neural26/bin/python" -m masked_semantics.pilot --cache
"$py" -m masked_semantics.pilot
for rate in 0 0.05; do
    out="runs/masked_pilot/adapt_$rate"
    "$py" -m masked_semantics.adapt --out "$out" --limit 512 --noise "$rate"
    "$py" -m masked_semantics.pilot --checkpoint "$out/last.pt"
done
```

另有 slurm/masked.slurm 供审批后单卡试跑。MODE=smoke 使用 72 件物体，MODE=train 使用全部训练物体，均跑一轮。提交前需有 runs/logs 目录。脚本仅训练和保存权重，验证可用上面的 pilot 命令指定新权重。
