import numpy as np
import pandas as pd

def generate_real_physic_features():
    # 1. 定义标准氨基酸的 8 种核心理化属性映射表 
    # 顺序：[疏水性, 分子量, 等电点, 极性, 氢键供体, 侧链体积, 亲水性, 范德华力]
    aa_properties = {
        'A': [1.8, 89.1, 6.00, 0, 0, 88.6, -0.5, 0.4],
        'R': [-4.5, 174.2, 10.76, 1, 4, 173.4, 3.0, 0.6],
        'N': [-3.5, 132.1, 5.41, 1, 2, 114.1, 0.2, 0.2],
        'D': [-3.5, 133.1, 2.77, 1, 0, 111.1, 3.0, 0.1],
        'C': [2.5, 121.2, 5.07, 0, 0, 108.5, -1.0, 0.5],
        'Q': [-3.5, 146.2, 5.65, 1, 2, 143.8, 0.2, 0.2],
        'E': [-3.5, 147.1, 3.22, 1, 0, 138.4, 3.0, 0.1],
        'G': [-0.4, 75.1, 5.97, 0, 0, 60.1, 0.0, 0.3],
        'H': [-3.2, 155.2, 7.59, 1, 1, 153.2, -0.5, 0.5],
        'I': [4.5, 131.2, 6.02, 0, 0, 166.7, -1.8, 0.9],
        'L': [3.8, 131.2, 5.98, 0, 0, 166.7, -1.8, 0.9],
        'K': [-3.9, 146.2, 9.74, 1, 2, 168.6, 3.0, 0.5],
        'M': [1.9, 149.2, 5.74, 0, 0, 162.9, -1.3, 0.7],
        'F': [2.8, 165.2, 5.48, 0, 0, 189.9, -2.5, 1.0],
        'P': [-1.6, 115.1, 6.30, 0, 0, 112.7, 0.0, 0.3],
        'S': [-0.8, 105.1, 5.68, 1, 1, 89.0, 0.3, 0.2],
        'T': [-0.7, 119.1, 5.60, 1, 1, 116.1, -0.4, 0.4],
        'W': [-0.9, 204.2, 5.89, 0, 1, 227.8, -3.4, 1.0],
        'Y': [-1.3, 181.2, 5.66, 1, 1, 193.6, -2.3, 1.0],
        'V': [4.2, 117.1, 5.96, 0, 0, 140.0, -1.5, 0.8],
        'X': [0, 0, 0, 0, 0, 0, 0, 0] # 填充位
    }

    # 2. 加载 CSV 获取序列
    CSV_PATH = "/root/autodl-tmp/PhosphoProject/data/train_data_final_matched.csv"
    df = pd.read_csv(CSV_PATH)
    sequences = df['Fragment'].values # 假设列名为 Fragment，且长度均为 31
    
    num_samples = len(sequences)
    window_size = 31
    feat_dim = 8 # 我们这里用了 8 种指标
    
    final_physic_feat = np.zeros((num_samples, window_size, feat_dim))
    
    # 3. 映射序列到数值
    for i, seq in enumerate(sequences):
        for j, aa in enumerate(seq):
            final_physic_feat[i, j, :] = aa_properties.get(aa, aa_properties['X'])
            
    # 4. Z-score 标准化 
    # 消除不同物理量纲（如分子量 100+ 与 电荷 0-1）之间的差异
    mean = np.mean(final_physic_feat, axis=(0, 1))
    std = np.std(final_physic_feat, axis=(0, 1))
    final_physic_feat = (final_physic_feat - mean) / (std + 1e-6)
    
    # 5. 保存
    SAVE_PATH = "/root/autodl-tmp/PhosphoProject/features/physic_features.npy"
    np.save(SAVE_PATH, final_physic_feat.astype(np.float32))
    print(f"真实理化特征已生成并标准化：{SAVE_PATH}")
    print(f"数据形状：{final_physic_feat.shape}")
    print(mean)
    print(std)

generate_real_physic_features()