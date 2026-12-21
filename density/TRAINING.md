# 点云密度训练与验证

从 shapenet-partseg 根目录运行。只读借用 meg2text 的 Python。训练数据由 download_data.py 解压，校验值来自 experiments/data_source.json。audit_data.py 检查文件、标签和划分，结果在 data/audit.json。

| --density | 每批输入点数 | 内、外邻域 |
|---|---|---|
| E0 | 1024 | 8/24 |
| E1 | 2048 | 8/24 |
| E2 | 2048 | 11/34 |
| E3 | 512、1024、2048 | 8/24 |
| E4 | 512、1024、2048 | 6/17、8/24、11/34 |

五组均从头训练带法向量的局部几何模型。每轮物体顺序由种子和轮次确定。多密度组每三个批次随机排列三种点数，尾部不足三批时截断。点数不足时保留全部原始行，只对缺额有放回采样。各组更新次数相同，处理的点数和计算量不同。

## CPU 检查

请使用新的输出目录，续训时在相同参数后加 --resume。

```bash
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export XDG_CACHE_HOME="$PWD/runs/cache" TMPDIR="$PWD/runs/tmp"
mkdir -p runs/tmp runs/logs
py="$HOME/software/miniconda3/envs/meg2text/bin/python"
"$py" -m unittest test_density test_local_geometry test_correctness
"$py" train.py --density E4 --device cpu --epochs 2 --limit 6 --batch-size 2 --out runs/cpu_check
"$py" -m density.validate runs/cpu_check/best.pt --limit 6
```

## 验证口径

每轮以完整验证集固定 1024 点的 Instance mIoU 选择 best.pt。额外的 paired.json 只比较至少有 2048 行的验证物体。每件物体无放回抽 2048 行，取前缀形成三档输入。在相同 queries 下比较各档成绩。512 个查询点覆盖三档，1024 个查询点只比较 1024 与 2048 输入。两种验证的物体集合和采样不同，不能直接相减。全程不以测试集成绩选模型。

## Slurm

GPU 使用和提交作业均需事先获批。提交前在项目根目录创建 runs/logs。脚本 slurm/density.slurm 的数组编号 0 至 4 对应 E0 至 E4，默认仅运行编号 4。所有作业合计最多使用 1 张 A800 和 7 个 CPU，禁止并行超配。首次建议单独选择编号 4，MODE=smoke 使用 72 件训练物体和 72 件验证物体跑一轮。正式训练使用 MODE=train，80 轮、批量 24、验证种子固定为 42，从 runs/density_train/E编号_s训练种子/last.pt 自动续训。冒烟测试单独存放，不能用于正式比较。GPU 显存需求待实测。

## 本次数据检查

按现有数据划分规则去除跨集合重复对象后，训练集 12105 件，验证集 1867 件，测试集 2874 件。训练集分别有 63 和 547 件不足 1024 和 2048 行。验证集有 53 件不足 2048 行，因此跨密度验证使用 1814 件。对训练时补齐的物体，输入点数不等于独立的原始观测数。

补充实验使用数组 5-8%1。编号 5、6 对应种子 7 的 E0、E4，编号 7、8 对应种子 2026 的 E0、E4。编号 0 至 4 的训练种子仍为 42。
数组 9–11 分别对应 E1、E2、E3 的种子 7，12–14 对应同一顺序的种子 2026。整批使用 9-14%1 串行调度。

## 三种子结果和 DOD 复测

[验证结果](results/trained/validation.csv) 包含五组各三个训练种子。固定 512 个查询点，E4 相对 E0 在 512、1024、2048 点输入下的平均 Instance mIoU 分别提高 0.520、0.080、0.365 个百分点。

在 2874 件测试物体上统一采样 1024 点。DOD 的 Instance mIoU 为 87.313%，将 O7 换成 E4 的 seed 7 模型后为 87.327%。按物体配对重采样 10000 次，差值的 95% 区间为 [-0.061, 0.091] 个百分点，尚不足以确认集成提升。复测 DOD 有 5 件物体的 IoU 与历史记录略有差异，比较使用同批复测结果。

在仓库根目录运行 `python -m density.dod_summary` 可从归档的逐物体结果复算。具备数据和三份 E4 权重时，可运行 `python -m density.dod_eval` 重新生成 runs/dod_e4/objects.csv。权重和数据保留在本地。
