import gzip, os
import numpy as np
import pandas as pd
from tqdm import tqdm # 进度条工具

# 1. 路径设置
BASE_DIR = "/root/autodl-tmp/PhosphoProject"
PDB_DIR = "/root/autodl-tmp/alphafold_v6_pdb"
CSV_PATH = os.path.join(BASE_DIR, "data/train_data_final_matched.csv")

df = pd.read_csv(CSV_PATH)
num_samples = len(df)

# 准备容器
final_coords = np.zeros((num_samples, 31, 3))
final_plddt = np.zeros((num_samples, 31))
success_mask = np.zeros(num_samples, dtype=bool)

print(f"开始提取坐标... 总样本数: {num_samples}")

for idx, row in tqdm(df.iterrows(), total=num_samples):
    uid = str(row['Entry'])
    center_pos = int(row['Position'])
    pdb_path = os.path.join(PDB_DIR, f"AF-{uid}-F1-model_v6.pdb.gz")
    
    if not os.path.exists(pdb_path): continue
        
    try:
        with gzip.open(pdb_path, 'rt') as f:
            current_coords = {}
            current_plddt = {}
            for line in f:
                if line.startswith("ATOM") and " CA " in line:
                    res_seq = int(line[22:26].strip())
                    # 严格 31 窗口逻辑
                    if abs(res_seq - center_pos) <= 15:
                        rel_idx = res_seq - (center_pos - 15)
                        if 0 <= rel_idx < 31:
                            x = float(line[30:38])
                            y = float(line[38:46])
                            z = float(line[46:54])
                            current_coords[rel_idx] = [x, y, z]
                            current_plddt[rel_idx] = float(line[60:66])
            
            # 只有拿满 31 个残基的坐标才算成功
            if len(current_coords) == 31:
                for r_idx in range(31):
                    final_coords[idx, r_idx] = current_coords[r_idx]
                    final_plddt[idx, r_idx] = current_plddt[r_idx]
                success_mask[idx] = True
    except:
        continue

# 2. 保存结果 (物理对齐的基准)
np.save(os.path.join(BASE_DIR, "data/pdb_coords_final.npy"), final_coords[success_mask])
np.save(os.path.join(BASE_DIR, "data/success_mask.npy"), success_mask)

print(f"\n提取完成！")
print(f"原始样本: {num_samples}")
print(f"成功匹配 (Final N): {np.sum(success_mask)}")
print(f"成功率: {100 * np.sum(success_mask) / num_samples:.2f}%")