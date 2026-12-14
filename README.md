# PhosphoGAT

[简体中文](README.zh-CN.md)

PhosphoGAT predicts whether the central serine, threonine or tyrosine in a 31-residue window is phosphorylated. It combines ESM-2 embeddings and eight physicochemical features on a graph built from Cα coordinates. Two GATv2 layers update residue representations. The classifier combines the central residue with an attention-weighted summary of the window.

[Train on aligned arrays](#training) · [Extract features](#feature-extraction) · [Score new windows](#prediction)

## Installation

The commands below use Python 3.10 and CUDA 12.1. Training uses CUDA mixed precision. For other CUDA builds, match the [PyTorch distribution](https://pytorch.org/get-started/previous-versions/) to the [PyG extension wheels](https://pytorch-geometric.readthedocs.io/en/2.7.0/install/installation.html).

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install torch-scatter==2.1.2 torch-cluster==1.6.3 --only-binary=:all: -f https://data.pyg.org/whl/torch-2.5.0+cu121.html
python -m pip install -r requirements.txt
```

## Training

[train.py](train.py) contains the PhosphoGAT model, graph construction and five-fold training loop. Set `BASE_DIR` in its main block to the directory containing the four files below. Each row must refer to the same candidate across all files. `N` is the number of windows with complete coordinates.

| File relative to `BASE_DIR` | Contents |
| --- | --- |
| `features/esm2_final_synced.npy` | ESM-2 layer 33 embeddings, `(N, 31, 1280)` |
| `features/physic_final_synced.npy` | Standardized physicochemical features, `(N, 31, 8)` |
| `data/pdb_coords_final.npy` | Cα coordinates in ångströms, `(N, 31, 3)` |
| `data/train_final_synced.csv` | `N` rows with a binary `Label` column. Include at least five rows per class. |

With these files in place, run `python train.py` from the repository root. To build them from a candidate table, follow [Feature extraction](#feature-extraction).

Training uses five stratified folds of candidate sites. Each fold selects the checkpoint with the highest validation Matthews correlation coefficient (MCC). The default output directory is `results_new/` under the working directory.

| Output | Contents |
| --- | --- |
| `best_model_fold{k}.pt` | Model state dictionary for fold `k` (1–5) |
| `fold{k}_val_preds.npz` | Validation labels (`y_true`) and positive-class scores (`y_prob`) in fold order |
| `fold_level_metrics.csv` | Metrics at the selected epoch of each fold |
| `summary_performance.csv` | Mean and sample standard deviation across folds |

The validation predictions use the same fold that selected the checkpoint. Binary classification uses `y_prob >= 0.5`.

## Feature extraction

Create `data/`, `features/` and `weights/` under a common data directory. Supply a CSV file named `data/train_data_final_matched.csv` with one row per candidate site.

| Column | Meaning |
| --- | --- |
| `Entry` | Protein accession matching the structure filename |
| `Position` | One-based residue number matching the PDB numbering |
| `Fragment` | 31 uppercase one-letter residue codes with the candidate at index 15 (zero-based) |
| `Label` | Training label, 1 for a positive example and 0 for a negative example |

Use the same data directory in all five scripts. The scripts read paths from the variables below.

| Script | Paths and inputs |
| --- | --- |
| [extract_structure.py](extract_structure.py) | Set `BASE_DIR` and set `PDB_DIR` to the directory containing `AF-{Entry}-F1-model_v6.pdb.gz` files. |
| [extract_physicochemical.py](extract_physicochemical.py) | Set `CSV_PATH` to the candidate CSV and `SAVE_PATH` to `features/physic_features.npy` inside the data directory. |
| [extract_esm2.py](extract_esm2.py) | Set `BASE_DIR`. Place the [ESM-2 650M checkpoint](https://dl.fbaipublicfiles.com/fair-esm/models/esm2_t33_650M_UR50D.pt) in `weights/` with its original filename. |
| [align_features.py](align_features.py) | Set `BASE_DIR` to apply the structure mask to the table and both feature arrays. |
| [train.py](train.py) | Set `BASE_DIR` for aligned inputs and `SAVE_DIR` for training outputs. |

```bash
python extract_structure.py
python extract_physicochemical.py
python extract_esm2.py
python align_features.py
python train.py
```

The structure extractor keeps windows with all 31 Cα coordinates. It writes the retained coordinates and a Boolean mask, `data/success_mask.npy`. Keep the input row order unchanged between steps. The alignment script applies this mask once to the other inputs.

## Prediction

Training writes validation predictions automatically. To score a separate set of windows, load a trained checkpoint and call the model as shown below. This example runs on CPU and returns one positive-class score per input row.

Place the three aligned arrays in `inference/` as `esm.npy`, `phy.npy` and `coords.npy` using the shapes in [Training](#training). Use the same physicochemical normalization as for training. The extractor prints the per-feature mean and standard deviation computed across the input table before alignment. Retain these values for new data and apply `(x - mean) / (std + 1e-6)` to the raw features. The checkpoint contains model weights only.

`build_static_dataset` requires a label for each graph. The zero placeholders below are ignored by the model during inference.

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
