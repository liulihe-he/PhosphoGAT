import torch
import esm
import pandas as pd
import numpy as np
import os
from tqdm import tqdm

# 配置路径
BASE_DIR = "/root/autodl-tmp/PhosphoProject"
DATA_PATH = os.path.join(BASE_DIR, "data/train_data_final_matched.csv")
SAVE_PATH = os.path.join(BASE_DIR, "features/esm2_per_residue_matched.npy")
MODEL_PATH = os.path.join(BASE_DIR, "weights/esm2_t33_650M_UR50D.pt")

def main():
    # 检查 GPU 状态
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # 加载模型
    print("Loading ESM-2 model...")
    model_data = torch.load(MODEL_PATH, map_location=device)
    model, alphabet = esm.pretrained.load_model_and_alphabet_core("esm2_t33_650M_UR50D", model_data)
    model.to(device).eval()
    batch_converter = alphabet.get_batch_converter()
    del model_data

    # 加载数据
    df = pd.read_csv(DATA_PATH)
    fragments = df['Fragment'].astype(str).tolist()
    num_samples = len(fragments)

    # 初始化特征存储矩阵 (27433, 31, 1280)
    all_esm_features = np.zeros((num_samples, 31, 1280), dtype='float32')

    # 开始提取
    batch_size = 10 
    print(f"Extracting features for {num_samples} samples...")
    
    with torch.no_grad():
        for i in tqdm(range(0, num_samples, batch_size)):
            batch_seqs = fragments[i : i + batch_size]
            # 统一长度为 31
            batch_labels_seqs = [("", s.ljust(31, '-')[:31]) for s in batch_seqs]
            
            _, _, tokens = batch_converter(batch_labels_seqs)
            tokens = tokens.to(device)
            
            # 提取第 33 层（最后一层）表示
            results = model(tokens, repr_layers=[33])
            token_representations = results["representations"][33]
            
            # 去除 cls 和 eos token，仅保留 1-31 位置的残基特征
            feat_batch = token_representations[:, 1:32, :].cpu().numpy()
            all_esm_features[i : i + feat_batch.shape[0]] = feat_batch

    # 保存结果
    os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)
    np.save(SAVE_PATH, all_esm_features)
    print(f"Success. Saved to: {SAVE_PATH}")
    print(f"Final shape: {all_esm_features.shape}")

if __name__ == "__main__":
    main()