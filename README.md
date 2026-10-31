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
- [ ] 实现实验汇总和正式消融脚本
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

## 实验约束

- 使用数据集官方 train/val/test 划分。
- 当前归档发布的 JSON 列表存在少量跨划分重复。后续加载器必须按 [数据说明](docs/data-notes.md) 中记录的策略显式处理，不能静默造成数据泄漏。
- 部件标签始终使用全局编号 0-49。
- 采样索引同步应用于 XYZ、Normal 和逐点标签。
- 中心化和单位球归一化只作用于 XYZ；几何增强时法向量必须同步旋转。
- 验证和测试使用确定性采样。
- 最佳模型只根据验证集 Instance mIoU 选择。
- 测试集只用于最终一次评估，不参与模型选择。
