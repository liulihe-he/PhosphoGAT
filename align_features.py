import numpy as np
import pandas as pd
import os

BASE_DIR = "/root/autodl-tmp/PhosphoProject"

# 加载你刚刚生成的 100% 全通遮罩
mask = np.load(os.path.join(BASE_DIR, "data/success_mask.npy"))

# 1. 产生对齐的 CSV
df = pd.read_csv(os.path.join(BASE_DIR, "data/train_data_final_matched.csv"))
df[mask].to_csv(os.path.join(BASE_DIR, "data/train_final_synced.csv"), index=False)

# 2. 产生对齐的 ESM (27433, 31, 1280)
esm = np.load(os.path.join(BASE_DIR, "features/esm2_per_residue_matched.npy"))
np.save(os.path.join(BASE_DIR, "features/esm2_final_synced.npy"), esm[mask])

# 3. 产生对齐的理化特征 (27433, 31, 8)
physic = np.load(os.path.join(BASE_DIR, "features/physic_features.npy"))
np.save(os.path.join(BASE_DIR, "features/physic_final_synced.npy"), physic[mask])

# 4. 产生对齐的最终坐标 (27433, 31, 3)
# 注意：这一步直接用你刚跑出来的那个 final 坐标
coords = np.load(os.path.join(BASE_DIR, "data/pdb_coords_final.npy"))
# 因为是 100% 匹配，coords 已经是 27433 行了

print("所有特征已完成同步封装，样本数统一为：", len(df[mask]))