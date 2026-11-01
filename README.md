# ShapeNetPart Point Cloud Part Segmentation

作业六：使用 ShapeNetPart 数据集完成三维点云物体部件分割。

项目将包含两个主要模型：

- 简化 PointNet 基线：共享 MLP、全局最大池化、物体类别 one-hot 和逐点分割头。
- LocalGeoGate-PointNet：在基线之上加入局部 KNN 几何聚合与门控特征融合。

正式实验将对比 XYZ 与 XYZ + Normal 输入，并报告 Instance mIoU、Class mIoU 和逐类别 IoU。

## 当前阶段

- [x] 初始化 Git 仓库结构
- [x] 固化 16 个物体类别、50 个全局部件标签及类别映射
- [x] 提供带 SHA-256 校验的数据下载与解压脚本
- [x] 实现 ShapeNetPart 数据加载、采样和归一化
- [x] 实现 PointNet 与 LocalGeoGate-PointNet
- [x] 实现训练、双 mIoU 评估和检查点
- [x] 实现独立评估与点云可视化
- [x] 实现实验配置、Slurm 数组提交、曲线和结果汇总脚本
- [ ] 在云端 GPU 上完成正式消融实验

## 环境

推荐 Python 3.11。创建虚拟环境后安装运行与测试依赖：

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt -r requirements-dev.txt
```

Linux/macOS 激活命令：

```bash
source .venv/bin/activate
```

云端优先使用平台预装的 CUDA 版 PyTorch，不要为了固定 Python 或 CUDA 版本覆盖可用环境。

## 数据集

数据集来源：

<https://huggingface.co/datasets/cminst/ShapeNet/blob/main/shapenetcore_partanno_segmentation_benchmark_v0_normal.zip>

已验证的数据规模、上游划分重复情况及本项目的处理原则见 [数据说明](docs/data-notes.md)。

下载、校验并解压：

```powershell
python scripts/download_data.py
```

如果中国大陆网络无法直连 Hugging Face，可使用镜像端点：

```powershell
python scripts/download_data.py --endpoint https://hf-mirror.com
```

也可以设置 `HF_ENDPOINT` 环境变量，脚本不会写入或依赖全局配置。

只检查已经下载的数据：

```powershell
python scripts/download_data.py --check-only
```

脚本使用官方归档 SHA-256：

```text
0e26411700bae2da38ee8ecc719ba4db2e6e0133486e258665952ad5dfced0fe
```

原始数据、ZIP、缓存、训练权重和运行日志均被 `.gitignore` 排除，不应提交到 Git。

## 目录结构

```text
pointseg/       Python 包、数据处理、模型、指标和训练逻辑
scripts/        数据下载及后续实验脚本
tests/          单元测试
data/           原始数据与缓存，不进入 Git
runs/           每次训练的配置、日志和权重，不进入 Git
results/        汇总指标和报告图，不默认进入 Git
```

## 测试

```powershell
python -m pytest
```

## 本地烟雾训练

下面的命令只用于确认真实数据能够完成前向、反向、验证和检查点保存，不用于报告模型性能：

```powershell
python train.py --run-dir runs/smoke-pointnet --model pointnet --num-points 128 --batch-size 4 --epochs 1 --width 16 --max-train-samples 16 --max-val-samples 8 --device cpu

python train.py --run-dir runs/smoke-localgeo --model localgeo --num-points 128 --batch-size 4 --epochs 1 --width 16 --knn-k 8 --max-train-samples 16 --max-val-samples 8 --device cpu
```

两条命令都会生成 `config.json`、`history.csv`、`best.pt`、`last.pt` 和 `best_metrics.json`。这些内容默认位于被 Git 忽略的 `runs/` 目录。

重新加载检查点进行独立验证：

```powershell
python evaluate.py --checkpoint runs/smoke-pointnet/best.pt --split val --max-samples 8 --batch-size 4 --device cpu
```

生成一个测试样本的 GT、预测和错误图，同时保存可重复绘图的 NPZ：

```powershell
python visualize.py --checkpoint runs/smoke-pointnet/best.pt --output-dir runs/smoke-pointnet/figures --device cpu
```

## 正式消融配置

仓库已提供 seed 42 的 E1-E4 配置：

| 实验 | 模型 | 输入 |
| --- | --- | --- |
| E1 | PointNet | XYZ |
| E2 | PointNet | XYZ + Normal |
| E3 | LocalGeoGate-PointNet | XYZ |
| E4 | LocalGeoGate-PointNet | XYZ + Normal |

配置位于 `configs/ablation/<实验>/`。每个 seed 对应一个 YAML 文件，`config_list.txt` 每行对应一个 Slurm 数组任务。

重新生成配置，例如为每组创建 3 个 seed：

```bash
python scripts/generate_experiment_configs.py \
  --seeds 42 43 44 \
  --num-points 1024 \
  --batch-size 24 \
  --epochs 100 \
  --workers 6 \
  --amp auto \
  --device cuda
```

生成器会覆盖同名 seed 配置，但不会删除不在新 seed 列表中的旧 YAML。正式提交前应检查各组 `config_list.txt` 和 `manifest.json`。

## Slurm A800

公共脚本为 `slurm/train_config_array.slurm`，默认资源：

```text
partition: GPUA800
GPU: 1
CPU: 7
nodes/tasks: 1/1
time limit: 08:00:00
logs: log/<job_name>_<array_job_id>_<task_id>.out/.err
```

先执行 dry-run，只打印 `sbatch` 命令：

```bash
python scripts/submit_slurm.py \
  --config-root configs/ablation \
  --concurrency 2 \
  --conda-sh /path/to/miniconda3/etc/profile.d/conda.sh \
  --conda-env pointseg
```

确认路径和资源无误后才实际提交：

```bash
python scripts/submit_slurm.py \
  --config-root configs/ablation \
  --concurrency 2 \
  --conda-sh /path/to/miniconda3/etc/profile.d/conda.sh \
  --conda-env pointseg \
  --submit
```

四组都提交且 `--concurrency 2` 时，理论上最多同时使用 8 张 GPU。预算受限时使用 `--concurrency 1`，或者用 `--experiments E1` 一组一组提交。提交器默认 dry-run，缺少 `--submit` 不会占用集群资源。

每个数组任务会执行：环境和 A800 检查、数据完整性检查、训练以及训练曲线生成。节点运行期间设置 Hugging Face 离线模式，不会下载数据或模型。

常用监控命令：

```bash
squeue -u "$USER"
sacct -j JOB_ID
tail -f log/partseg_E1_JOB_ID_TASK_ID.out
scancel JOB_ID
```

不经过 Slurm 时，也可以顺序执行全部配置：

```bash
bash scripts/run_ablation.sh configs/ablation
```

Windows PowerShell：

```powershell
& .\scripts\run_ablation.ps1 -ConfigRoot configs\ablation -Python .\.venv\Scripts\python.exe
```

## 结果汇总

四组训练完成后，先只汇总验证集结果：

```bash
python scripts/summarize_experiments.py \
  --run-root runs/ablation \
  --output-dir results \
  --require-complete
```

这会生成逐 seed CSV、均值/标准差汇总、Markdown 表格、验证曲线以及 `selected_model.json`。`--require-complete` 会按 `configs/ablation/manifest.json` 检查每个实验的预期 seed 是否全部完成。曲线将 loss 和 mIoU 放在独立面板，避免双 Y 轴误导；多 seed 曲线展示同 epoch 的均值，阴影表示标准差，并同时输出 PNG 和 PDF。

确认配置完整后，仅对验证集均值选出的最优实验执行最终测试。若该实验有多个 seed，所有 seed checkpoint 都会评估并汇总均值/标准差，不会挑选最好 seed：

```bash
python scripts/summarize_experiments.py \
  --run-root runs/ablation \
  --output-dir results \
  --require-complete \
  --evaluate-test \
  --device cuda
```

没有 `--evaluate-test` 时脚本不会读取测试集。烟雾测试与正式实验应使用不同的 `run_root`，不得混合汇总。

## 实验约束

- 使用数据集官方 train/val/test 划分。
- 当前归档发布的 JSON 列表存在少量跨划分重复。后续加载器必须按 [数据说明](docs/data-notes.md) 中记录的策略显式处理，不能静默造成数据泄漏。
- 部件标签始终使用全局编号 0-49。
- 采样索引同步应用于 XYZ、Normal 和逐点标签。
- 中心化和单位球归一化只作用于 XYZ；几何增强时法向量必须同步旋转。
- 验证和测试使用确定性采样。
- 最佳模型只根据验证集 Instance mIoU 选择。
- 测试集只用于最终一次评估，不参与模型选择。
