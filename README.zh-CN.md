# PhosphoGAT

[English](README.md)

PhosphoGAT 用于预测蛋白质中丝氨酸、苏氨酸和酪氨酸的磷酸化位点。模型以候选位点为中心，取连续 31 个残基，根据 Cα 坐标构图，并为每个残基融合 ESM-2 表征和 8 项理化属性。经过两层 GATv2 后，分类器将中心残基的表征与整个窗口的注意力加权表征拼接，输出预测分数。

[使用对齐数据训练](#训练) · [提取特征](#特征提取) · [预测新样本](#预测)

## 安装环境

以下命令适用于 Python 3.10 和 CUDA 12.1。训练采用 CUDA 混合精度。其他 CUDA 版本的安装包可在 [PyTorch 版本列表](https://pytorch.org/get-started/previous-versions/)和 [PyG 扩展安装说明](https://pytorch-geometric.readthedocs.io/en/2.7.0/install/installation.html)中查找。

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install torch-scatter==2.1.2 torch-cluster==1.6.3 --only-binary=:all: -f https://data.pyg.org/whl/torch-2.5.0+cu121.html
python -m pip install -r requirements.txt
```

## 训练

[train.py](train.py) 包含 PhosphoGAT 模型、图构建和五折训练流程。将主程序中的 `BASE_DIR` 设为下表所列文件的根目录。四个文件中同一行必须对应同一个候选位点。`N` 表示具有完整坐标的窗口数。

| 相对于 `BASE_DIR` 的文件路径 | 内容 |
| --- | --- |
| `features/esm2_final_synced.npy` | ESM-2 第 33 层表征，形状为 `(N, 31, 1280)` |
| `features/physic_final_synced.npy` | 标准化后的理化特征，形状为 `(N, 31, 8)` |
| `data/pdb_coords_final.npy` | Cα 坐标，单位为 Å，形状为 `(N, 31, 3)` |
| `data/train_final_synced.csv` | 包含 `N` 行及二分类标签列 `Label`，每类至少有 5 个样本 |

已有这四个文件时，在仓库根目录执行 `python train.py`。从候选位点表开始时，先按[特征提取](#特征提取)中的步骤生成训练输入。

程序按候选位点进行分层五折划分，每折保存验证集 Matthews 相关系数（MCC）最高的模型。结果默认写入当前工作目录的 `results_new/` 文件夹。

| 输出文件 | 内容 |
| --- | --- |
| `best_model_fold{k}.pt` | 第 `k` 折的模型参数，`k` 取 1 至 5 |
| `fold{k}_val_preds.npz` | 按该折验证集顺序保存的真实标签 `y_true` 和正类分数 `y_prob` |
| `fold_level_metrics.csv` | 各折选定轮次的评价指标 |
| `summary_performance.csv` | 各项指标在五折上的均值和样本标准差 |

每折预测使用的验证集同时参与该折的模型选择。程序将 `y_prob >= 0.5` 的样本判为正类。

## 特征提取

在同一个数据根目录中创建 `data/`、`features/` 和 `weights/` 文件夹。将候选位点表保存为 `data/train_data_final_matched.csv`，每行对应一个候选位点。

| 字段 | 含义 |
| --- | --- |
| `Entry` | 与结构文件名一致的蛋白质登录号 |
| `Position` | 从 1 开始的残基编号，须与 PDB 中的编号一致 |
| `Fragment` | 由 31 个大写氨基酸单字母代码组成的窗口，候选位点位于第 16 位（下标 15） |
| `Label` | 训练标签，正样本为 1，负样本为 0 |

五个脚本共用同一数据根目录。运行前在脚本中设置以下路径。

| 脚本 | 路径及输入 |
| --- | --- |
| [extract_structure.py](extract_structure.py) | 设置 `BASE_DIR`，将 `PDB_DIR` 指向存放 `AF-{Entry}-F1-model_v6.pdb.gz` 的目录。 |
| [extract_physicochemical.py](extract_physicochemical.py) | 将 `CSV_PATH` 指向候选位点表，将 `SAVE_PATH` 设为数据根目录下 `features/physic_features.npy` 的完整路径。 |
| [extract_esm2.py](extract_esm2.py) | 设置 `BASE_DIR`，将 [ESM-2 650M 权重](https://dl.fbaipublicfiles.com/fair-esm/models/esm2_t33_650M_UR50D.pt)按原文件名放入 `weights/`。 |
| [align_features.py](align_features.py) | 设置 `BASE_DIR`，使脚本能读取结构筛选掩码、位点表和两组特征数组。 |
| [train.py](train.py) | 设置输入根目录 `BASE_DIR` 和训练输出目录 `SAVE_DIR`。 |

```bash
python extract_structure.py
python extract_physicochemical.py
python extract_esm2.py
python align_features.py
python train.py
```

结构提取脚本只保留具备全部 31 个 Cα 坐标的窗口，保存筛选后的坐标和布尔掩码 `data/success_mask.npy`。各步之间须保持候选位点表的行序不变。对齐脚本用同一掩码筛选位点表、ESM-2 特征和理化特征。

## 预测

训练时程序会自动保存每折的验证集预测。对新样本进行预测时，可直接加载已训练的模型。下例使用第 1 折的权重在 CPU 上计算分数，输出顺序与输入行序一致。

将已对齐的三组数组按[训练](#训练)中的形状分别保存为 `inference/esm.npy`、`inference/phy.npy` 和 `inference/coords.npy`。新样本需沿用训练数据的理化特征标准化参数。理化特征脚本会输出对齐前整张输入表上各项特征的均值和标准差。保留这两组数值，按 `(x - mean) / (std + 1e-6)` 转换新样本的原始理化特征。模型权重文件只保存网络参数。

`build_static_dataset` 要求每张图都有标签。下例用零占位，模型推理时不会读取这些标签。

```python
import numpy as np
import torch
from torch_geometric.loader import DataLoader
from train import PhosphoGAT, build_static_dataset

esm = np.load("inference/esm.npy")
phy = np.load("inference/phy.npy")
coords = np.load("inference/coords.npy")
assert len(esm) == len(phy) == len(coords) > 0

placeholders = np.zeros(len(esm), dtype=np.int64)
graphs = build_static_dataset(esm, phy, coords, placeholders)
loader = DataLoader(graphs, batch_size=64, shuffle=False)

model = PhosphoGAT()
state = torch.load("results_new/best_model_fold1.pt",
                   map_location="cpu", weights_only=True)
model.load_state_dict(state)
model.eval()

with torch.inference_mode():
    scores = torch.cat([model(batch).softmax(dim=1)[:, 1] for batch in loader]).numpy()
print(scores)
```
