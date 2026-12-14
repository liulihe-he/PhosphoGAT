# ============================================================
# 单元格 1：训练代码
# ============================================================
import os, copy, math, pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_scatter import scatter_softmax, scatter_sum
from torch_geometric.nn import GATv2Conv, GraphNorm
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_cluster import radius_graph
from sklearn.metrics import confusion_matrix, roc_auc_score, matthews_corrcoef
from sklearn.model_selection import StratifiedKFold
import random

# ========== 种子 ==========
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
set_seed(42)

# ========== AMP 加速 ==========
torch.set_float32_matmul_precision('high')
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ========================== 1. 预处理 ==========================
class PhosphoData(Data):
    def __inc__(self, key, value, *args, **kwargs):
        if key == 'center_idx':
            return self.num_nodes
        return super().__inc__(key, value, *args, **kwargs)
        
def precompute_rbf(pos, edge_index, centers, gamma=10.0):
    row, col = edge_index
    rel_pos = pos[row] - pos[col]
    dist = torch.norm(rel_pos, p=2, dim=-1, keepdim=True)
    rbf = torch.exp(-gamma * (dist - centers) ** 2)
    return torch.cat([rel_pos, rbf], dim=-1)

def build_static_dataset(esm, phy, pos, labels, cutoff=8.0):
    print(">>> Building static graphs (dynamic node indices)...")
    data_list = []
    rbf_centers = torch.linspace(0, cutoff, 16)
    for i in range(len(labels)):
        x = torch.cat([torch.from_numpy(esm[i]).float(),
                       torch.from_numpy(phy[i]).float()], dim=-1)
        coords = torch.from_numpy(pos[i]).float()
        edge_index = radius_graph(coords, r=cutoff, loop=True,
                                  max_num_neighbors=32, num_workers=8)
        edge_attr = precompute_rbf(coords, edge_index, rbf_centers)

        num_nodes = x.size(0)
        node_pos_idx = torch.arange(num_nodes, dtype=torch.long)
        # 磷酸化位点索引，根据实际数据调整
        center_idx = torch.tensor([15], dtype=torch.long)

        data = PhosphoData(x=x, pos=coords, edge_index=edge_index,
                    edge_attr=edge_attr,
                    y=torch.tensor(labels[i], dtype=torch.long),
                    node_pos_idx=node_pos_idx,
                    center_idx=center_idx)
        data_list.append(data)
    return data_list

# ========================== 2. 模型 ==========================
class PhosphoGAT(nn.Module):
    def __init__(self, esm_dim=1280, phy_dim=8, hidden_dim=256, phy_hidden_dim=32,
                 heads=4, dropout=0.4, edge_dropout=0.1):
        super().__init__()
        self.esm_proj = nn.Sequential(
            nn.Linear(esm_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(dropout))
        self.phy_proj = nn.Sequential(
            nn.Linear(phy_dim, phy_hidden_dim), nn.LayerNorm(phy_hidden_dim), nn.GELU())
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim + phy_hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(dropout))

        self.position_embedding = nn.Embedding(31, hidden_dim)  
        nn.init.xavier_uniform_(self.position_embedding.weight)

        self.edge_encoder = nn.Sequential(nn.Linear(19, 32), nn.GELU(), nn.Linear(32, 32))
        self.edge_dropout = edge_dropout

        self.conv1 = GATv2Conv(hidden_dim, hidden_dim // heads, heads=heads, edge_dim=32, dropout=dropout)
        self.norm1 = GraphNorm(hidden_dim)
        self.conv2 = GATv2Conv(hidden_dim, hidden_dim // heads, heads=heads, edge_dim=32, dropout=dropout)
        self.norm2 = GraphNorm(hidden_dim)

        self.attn_pool = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2), nn.Tanh(), nn.Linear(hidden_dim // 2, 1))

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.5),
            nn.Linear(256, 128), nn.GELU(), nn.Dropout(0.4),
            nn.Linear(128, 2))

    def forward(self, data):
        esm = self.esm_proj(data.x[:, :1280])
        phy = self.phy_proj(data.x[:, 1280:])
        h = self.fusion(torch.cat([esm, phy], dim=-1))

        h = h + self.position_embedding(data.node_pos_idx.to(h.device))

        edge_attr = self.edge_encoder(data.edge_attr)
        edge_index = data.edge_index
        if self.training and self.edge_dropout > 0:
            row, col = edge_index
            is_self = (row == col)
            rand_mask = torch.rand(edge_index.size(1), device=h.device) > self.edge_dropout
            final_mask = is_self | rand_mask
            edge_index = edge_index[:, final_mask]
            edge_attr = edge_attr[final_mask]

        h1 = F.gelu(self.norm1(self.conv1(h, edge_index, edge_attr), data.batch))
        h = h + h1
        h2 = F.gelu(self.norm2(self.conv2(h, edge_index, edge_attr), data.batch))
        h = h + h2

        center_h = h[data.center_idx]

        attn = scatter_softmax(self.attn_pool(h).squeeze(-1), data.batch)
        global_h = scatter_sum(attn.unsqueeze(-1) * h, data.batch, dim=0)

        return self.classifier(torch.cat([center_h, global_h], dim=-1))

# ========================== 3. 训练函数（带 save_dir） ==========================
def train_5fold(all_data, epochs=150, patience=20, base_lr=1e-4, weight_decay=1e-2,
                save_dir="results_new"):
    os.makedirs(save_dir, exist_ok=True)
    
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    labels_val = [d.y.item() for d in all_data]

    all_lbl = np.array(labels_val)
    n0 = (all_lbl == 0).sum()
    n1 = (all_lbl == 1).sum()
    w0 = len(all_lbl) / (2.0 * n0)
    w1 = len(all_lbl) / (2.0 * n1)
    class_weights = torch.tensor([w0, w1], device=device, dtype=torch.float32)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    fold_results = []
    logs_all = {}

    for fold, (train_idx, val_idx) in enumerate(skf.split(all_data, labels_val)):
        print(f"\n{'='*20} Fold {fold+1}/5 {'='*20}")
        train_data = [all_data[i] for i in train_idx]
        val_data = [all_data[i] for i in val_idx]

        train_loader = DataLoader(train_data, batch_size=256, shuffle=True,
                                  num_workers=8, pin_memory=True, persistent_workers=True, prefetch_factor=2)
        val_loader = DataLoader(val_data, batch_size=256, shuffle=False,
                                num_workers=8, pin_memory=True, persistent_workers=True, prefetch_factor=2)

        model = PhosphoGAT(dropout=0.4, edge_dropout=0.1).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=weight_decay)
        scaler = torch.amp.GradScaler('cuda')

        warmup_epochs = 10
        def lr_lambda(epoch):
            if epoch < warmup_epochs:
                return (epoch+1) / warmup_epochs
            progress = (epoch - warmup_epochs) / (epochs - warmup_epochs)
            return 0.5 * (1.0 + math.cos(math.pi * progress))
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

        logs = {"train_loss": [], "train_acc": [], "lr": [],
                "val_mcc": [], "val_auc": [], "val_acc": [], "val_sn": [], "val_sp": [], "val_f1": []}
        best_mcc = -1.0
        patience_cnt = 0
        best_state_dict = None
        best_epoch_info = {}

        for epoch in range(1, epochs+1):
            # --- 训练 ---
            model.train()
            total_loss = 0.0
            correct_train = 0
            total_train = 0
            for data in train_loader:
                data = data.to(device)
                optimizer.zero_grad()
                with torch.amp.autocast('cuda'):
                    out = model(data)
                    loss = criterion(out, data.y)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                total_loss += loss.item()
                preds = out.argmax(dim=1)
                correct_train += (preds == data.y).sum().item()
                total_train += data.y.size(0)
            avg_loss = total_loss / len(train_loader)
            train_acc = correct_train / total_train
            scheduler.step()
            current_lr = scheduler.get_last_lr()[0]

            # --- 验证（固定阈值 0.5）---
            model.eval()
            y_true_epoch, y_prob_epoch = [], []
            with torch.no_grad():
                for data in val_loader:
                    data = data.to(device)
                    probs = F.softmax(model(data), dim=1)[:, 1]
                    y_true_epoch.extend(data.y.cpu().numpy())
                    y_prob_epoch.extend(probs.cpu().numpy())
            y_true_epoch = np.array(y_true_epoch)
            y_prob_epoch = np.array(y_prob_epoch)
            y_pred_epoch = (y_prob_epoch >= 0.5).astype(int)

            tn, fp, fn, tp = confusion_matrix(y_true_epoch, y_pred_epoch).ravel()
            acc = (tp + tn) / (tp + tn + fp + fn + 1e-8)
            sn = tp / (tp + fn + 1e-8)
            sp = tn / (tn + fp + 1e-8)
            precision = tp / (tp + fp + 1e-8)
            recall = tp / (tp + fn + 1e-8)
            f1 = 2 * precision * recall / (precision + recall + 1e-8)
            mcc = matthews_corrcoef(y_true_epoch, y_pred_epoch)
            auc_val = roc_auc_score(y_true_epoch, y_prob_epoch)

            logs["train_loss"].append(avg_loss)
            logs["train_acc"].append(train_acc)
            logs["lr"].append(current_lr)
            logs["val_mcc"].append(mcc)
            logs["val_auc"].append(auc_val)
            logs["val_acc"].append(acc)
            logs["val_sn"].append(sn)
            logs["val_sp"].append(sp)
            logs["val_f1"].append(f1)

            if epoch % 10 == 0:
                print(f"Epoch{epoch:03d} | Loss:{avg_loss:.4f} LR:{current_lr:.2e} "
                      f"TAcc:{train_acc:.4f} VAcc:{acc:.4f} SN:{sn:.4f} SP:{sp:.4f} "
                      f"F1:{f1:.4f} MCC:{mcc:.4f} AUC:{auc_val:.4f}")

            if mcc > best_mcc:
                best_mcc = mcc
                patience_cnt = 0
                best_state_dict = copy.deepcopy(model.state_dict())
                best_epoch_info = {
                    "fold": fold+1, "epoch": epoch,
                    "mcc": mcc, "auc": auc_val, "acc": acc,
                    "sn": sn, "sp": sp, "f1": f1
                }
                # 保存最佳模型到新目录
                torch.save(best_state_dict, os.path.join(save_dir, f"best_model_fold{fold+1}.pt"))
            else:
                patience_cnt += 1
                if patience_cnt >= patience:
                    print(f"Early stopping at epoch {epoch}")
                    break

        # ─── Fold 结束后：用最佳模型预测整个验证集并保存 ───
        model.load_state_dict(best_state_dict)
        model.eval()
        final_y_true, final_y_prob = [], []
        with torch.no_grad():
            for data in val_loader:
                data = data.to(device)
                probs = F.softmax(model(data), dim=1)[:, 1]
                final_y_true.append(data.y.cpu().numpy())
                final_y_prob.append(probs.cpu().numpy())
        y_true_fold = np.concatenate(final_y_true)
        y_prob_fold = np.concatenate(final_y_prob)
        np.savez(os.path.join(save_dir, f"fold{fold+1}_val_preds.npz"),
                 y_true=y_true_fold, y_prob=y_prob_fold)

        logs_all[f"fold_{fold+1}"] = logs
        fold_results.append(best_epoch_info)

    # 汇总结果
    df_fold = pd.DataFrame(fold_results)
    metrics_list = ["mcc", "auc", "acc", "sn", "sp", "f1"]
    summary = []
    for m in metrics_list:
        summary.append({
            "Metric": m.upper(),
            "Mean": df_fold[m].mean(),
            "Std": df_fold[m].std(ddof=1)
        })
    df_summary = pd.DataFrame(summary)

    # 保存到新目录
    df_fold.to_csv(os.path.join(save_dir, "fold_level_metrics.csv"), index=False)
    df_summary.to_csv(os.path.join(save_dir, "summary_performance.csv"), index=False)
    with open(os.path.join(save_dir, "training_logs.pkl"), "wb") as f:
        pickle.dump(logs_all, f)

    return df_fold, df_summary

# ========================== 4. 主程序 ==========================
if __name__ == "__main__":
    # ----- 请修改为您的数据实际路径 -----
    BASE_DIR = "/root/autodl-tmp/PhosphoProject"
    SAVE_DIR = "results_new" 
    
    print(">>> Loading data...")
    esm = np.load(os.path.join(BASE_DIR, "features/esm2_final_synced.npy"))
    phy = np.load(os.path.join(BASE_DIR, "features/physic_final_synced.npy"))
    pos = np.load(os.path.join(BASE_DIR, "data/pdb_coords_final.npy"))
    labels = pd.read_csv(os.path.join(BASE_DIR, "data/train_final_synced.csv"))["Label"].values

    static_data = build_static_dataset(esm, phy, pos, labels)

    df_fold, df_summary = train_5fold(static_data, epochs=150, patience=20,
                                      base_lr=1e-4, weight_decay=1e-2,
                                      save_dir=SAVE_DIR)

    print("\n" + "="*50)
    print("FINAL RESULTS (Fixed Threshold = 0.5, ddof=1)")
    print(df_summary.to_string(index=False))
    print(f"\nAll outputs saved to '{SAVE_DIR}/'")
    print("Training Complete.")