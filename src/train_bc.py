import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split
import numpy as np
import os
import glob
import math
import argparse
import matplotlib.pyplot as plt

CONTEXT_LENGTH = 50

# --- Attention Policy 相关 ---
class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:x.size(0)]
        return self.dropout(x)

class AttentionBCPolicy(nn.Module):
    def __init__(self, obs_dim, action_dim, embed_dim=256, nhead=8, num_layers=3, dropout=0.1, max_context_length=CONTEXT_LENGTH): 
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.embed_dim = embed_dim
        self.max_context_length = max_context_length

        self.input_embed = nn.Linear(obs_dim, embed_dim)
        self.pos_encoder = PositionalEncoding(embed_dim, dropout, max_len=self.max_context_length)
        encoder_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=nhead, dim_feedforward=embed_dim*4, dropout=dropout, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.output_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.ReLU(),
            nn.Linear(embed_dim // 2, action_dim)
        )

    def forward(self, obs_sequence, src_key_padding_mask):
        embedded_obs = self.input_embed(obs_sequence)
        embedded_obs = embedded_obs.permute(1, 0, 2)
        pos_encoded_obs = self.pos_encoder(embedded_obs)
        pos_encoded_obs = pos_encoded_obs.permute(1, 0, 2)
        transformer_output = self.transformer_encoder(
            pos_encoded_obs, 
            src_key_padding_mask=src_key_padding_mask
        )
        last_token_embedding = transformer_output[:, -1, :]
        action = self.output_head(last_token_embedding)
        return action

def create_sequences_from_data(observations, actions, obs_dim):
    num_steps = len(observations)
    padding = np.zeros((CONTEXT_LENGTH - 1, obs_dim), dtype=np.float32)
    padded_obs = np.vstack([padding, observations])
    seq_list, mask_list, act_list = [], [], []
    for i in range(num_steps):
        obs_window = padded_obs[i : i + CONTEXT_LENGTH]
        target_action = actions[i]
        num_padding = max(0, CONTEXT_LENGTH - (i + 1))
        mask = [True] * num_padding + [False] * (CONTEXT_LENGTH - num_padding)
        seq_list.append(obs_window)
        mask_list.append(np.array(mask, dtype=bool))
        act_list.append(target_action)
    return seq_list, mask_list, act_list

# --- MLP Policy 相关 ---
class BehavioralCloningPolicy(nn.Module):
    def __init__(self, obs_dim, action_dim):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(obs_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, action_dim)
        )
    
    def forward(self, obs):
        return self.network(obs)

def train_mlp(data_dir, model_save_path, use_validation=True, val_ratio=0.1):
    print(f"扫描数据目录: '{data_dir}'...")
    file_paths = glob.glob(os.path.join(data_dir, "*.npz"))
    if not file_paths:
        print(f"错误: 在 '{data_dir}' 中没有找到任何 .npz 数据文件。")
        return

    print(f"找到 {len(file_paths)} 个演示文件。")

    all_observations = []
    all_actions = []

    for path in file_paths:
        try:
            data = np.load(path)
            all_observations.append(data['observation'])
            all_actions.append(data['action'])
        except Exception as e:
            print(f"警告: 加载文件 '{path}' 时出错: {e}。跳过此文件。")

    if not all_observations:
        print("错误：未能成功加载任何数据。")
        return
        
    observations = np.concatenate(all_observations, axis=0)
    actions = np.concatenate(all_actions, axis=0)
    
    print(f"\n数据加载并合并完毕: {observations.shape[0]} 个总样本。")
    print(f"观察维度 (obs_dim): {observations.shape[1]}")
    print(f"动作维度 (action_dim): {actions.shape[1]}") 

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"使用设备: {device}")
    
    obs_tensor = torch.from_numpy(observations).float().to(device)
    act_tensor = torch.from_numpy(actions).float().to(device)
    dataset = TensorDataset(obs_tensor, act_tensor)
    
    val_loader = None
    if use_validation and len(dataset) > 0:
        val_size = int(val_ratio * len(dataset))
        train_size = len(dataset) - val_size
        if train_size < 1:
            print("警告: 训练集大小为 0，将所有数据用于训练。")
            train_size = len(dataset)
            val_size = 0
            train_dataset = dataset
        else:
            train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
            val_loader = DataLoader(val_dataset, batch_size=256)
            print(f"数据集划分: 训练集={train_size}, 验证集={val_size}")
    else:
        train_size = len(dataset)
        train_dataset = dataset
        print(f"数据集划分: 训练集={train_size} (无验证集)")

    train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True)

    obs_dim = observations.shape[1]
    action_dim = actions.shape[1]
    
    policy = BehavioralCloningPolicy(obs_dim, action_dim).to(device)
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(policy.parameters(), lr=1e-4)
    
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
    
    epochs = 250
    best_val_loss = float('inf')
    train_loss_history = []
    val_loss_history = []
    print("\n--- 开始训练 ---")
    for epoch in range(epochs):
        policy.train()
        train_loss = 0.0
        for obs_batch, act_batch in train_loader:
            pred_act_batch = policy(obs_batch)
            loss = loss_fn(pred_act_batch, act_batch)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        avg_train_loss = train_loss / len(train_loader)
        train_loss_history.append(avg_train_loss)

        avg_val_loss_str = "N/A"
        if val_loader:
            policy.eval()
            val_loss = 0.0
            with torch.no_grad():
                for obs_batch, act_batch in val_loader:
                    pred_act_batch = policy(obs_batch)
                    loss = loss_fn(pred_act_batch, act_batch)
                    val_loss += loss.item()
            avg_val_loss = val_loss / len(val_loader)
            val_loss_history.append(avg_val_loss)
            avg_val_loss_str = f"{avg_val_loss:.6f}"
            is_best = avg_val_loss < best_val_loss
            if is_best:
                best_val_loss = avg_val_loss
        else:
            is_best = avg_train_loss < best_val_loss

        if (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch+1:03d}/{epochs} | 训练损失: {avg_train_loss:.6f} | 验证损失: {avg_val_loss_str}")

        if is_best:
            best_val_loss = avg_train_loss if not val_loader else best_val_loss
            torch.save(policy.state_dict(), model_save_path)
            if (epoch + 1) % 5 == 0:
                 print(f"  -> 新的最佳模型已保存至 '{model_save_path}'")

    print(f"\n--- 训练完成 --- \n最佳模型已保存在 '{model_save_path}'")
    plt.figure(figsize=(10, 5))
    plt.plot(train_loss_history, label='Training Loss')
    if val_loader:
        plt.plot(val_loss_history, label='Validation Loss')
    plt.title('Training and Validation Loss Over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plot_save_path = f"{os.path.splitext(model_save_path)[0]}_loss_curve.png"
    plt.savefig(plot_save_path)
    print(f"损失曲线图已保存至: '{plot_save_path}'")
    plt.close()

def train_attn(data_dir, model_save_path, use_validation=True, val_ratio=0.1):
    base, ext = os.path.splitext(model_save_path)
    model_save_path = f"{base}_{CONTEXT_LENGTH}{ext}"
    print(f"模型将保存到: '{model_save_path}' (上下文长度: {CONTEXT_LENGTH})")
    print(f"扫描数据目录: '{data_dir}'...")
    file_paths = glob.glob(os.path.join(data_dir, "*.npz"))
    if not file_paths:
        print(f"错误: 在 '{data_dir}' 中没有找到任何 .npz 数据文件。")
        return

    print(f"找到 {len(file_paths)} 个演示文件。")

    all_sequences, all_masks, all_actions = [], [], []
    temp_data = np.load(file_paths[0])
    obs_dim = temp_data['observation'].shape[1]
    action_dim = temp_data['action'].shape[1]

    for path in file_paths:
        try:
            data = np.load(path)
            ep_obs, ep_act = data['observation'], data['action']
            seq, mask, act = create_sequences_from_data(ep_obs, ep_act, obs_dim)
            all_sequences.extend(seq)
            all_masks.extend(mask)
            all_actions.extend(act)
        except Exception as e:
            print(f"警告: 加载文件 '{path}' 失败: {e}。已跳过。")

    if not all_sequences:
        print("错误: 未能成功加载任何有效数据。")
        return

    sequences = np.array(all_sequences, dtype=np.float32)
    masks = np.array(all_masks, dtype=bool)
    actions = np.array(all_actions, dtype=np.float32)

    print(f"\n数据处理完成: 共 {len(sequences)} 个样本。")
    print(f"序列形状: {sequences.shape}")
    print(f"动作形状: {actions.shape}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"使用设备: {device}")

    seq_tensor = torch.from_numpy(sequences).to(device)
    mask_tensor = torch.from_numpy(masks).to(device)
    act_tensor = torch.from_numpy(actions).to(device)
    dataset = TensorDataset(seq_tensor, mask_tensor, act_tensor)

    val_loader = None
    if use_validation and len(dataset) > 0:
        val_size = int(val_ratio * len(dataset))
        train_size = len(dataset) - val_size
        if train_size < 1:
            print("警告: 训练集大小为 0，将所有数据用于训练。")
            train_size = len(dataset)
            val_size = 0
            train_dataset = dataset
        else:
            train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
            val_loader = DataLoader(val_dataset, batch_size=128)
            print(f"数据集划分: 训练集={train_size}, 验证集={val_size}")
    else:
        train_size = len(dataset)
        train_dataset = dataset
        print(f"数据集划分: 训练集={train_size} (无验证集)")

    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)

    policy = AttentionBCPolicy(obs_dim, action_dim).to(device)
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(policy.parameters(), lr=1e-4)

    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)

    epochs = 350
    best_val_loss = float('inf')
    best_train_loss = float('inf')
    train_loss_history = []
    val_loss_history = []
    print("\n--- 开始训练 ---")
    for epoch in range(epochs):
        policy.train()
        train_loss = 0.0
        for seq_batch, mask_batch, act_batch in train_loader:
            pred_act_batch = policy(seq_batch, mask_batch)
            loss = loss_fn(pred_act_batch, act_batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        avg_train_loss = train_loss / len(train_loader)
        train_loss_history.append(avg_train_loss)

        avg_val_loss_str = "N/A"
        if val_loader:
            policy.eval()
            val_loss = 0.0
            with torch.no_grad():
                for seq_batch, mask_batch, act_batch in val_loader:
                    pred_act_batch = policy(seq_batch, mask_batch)
                    loss = loss_fn(pred_act_batch, act_batch)
                    val_loss += loss.item()

            avg_val_loss = val_loss / len(val_loader)
            val_loss_history.append(avg_val_loss)
            avg_val_loss_str = f"{avg_val_loss:.6f}"
            is_best = avg_val_loss < best_val_loss
            if is_best:
                best_val_loss = avg_val_loss
        else:
            is_best = avg_train_loss < best_train_loss

        if (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch+1:03d}/{epochs} | 训练损失: {avg_train_loss:.6f} | 验证损失: {avg_val_loss_str}")

        if is_best:
            best_train_loss = avg_train_loss
            torch.save(policy.state_dict(), model_save_path)
            if (epoch + 1) % 5 == 0:
                 print(f"  -> 新的最佳模型已保存至 '{model_save_path}'")

    print(f"\n--- 训练完成 --- \n最佳模型已保存在 '{model_save_path}'")
    plt.figure(figsize=(10, 5))
    plt.plot(train_loss_history, label='Training Loss')
    if val_loader:
        plt.plot(val_loss_history, label='Validation Loss')
    plt.title('Training and Validation Loss Over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plot_save_path = f"{os.path.splitext(model_save_path)[0]}_loss_curve.png"
    plt.savefig(plot_save_path)
    print(f"损失曲线图已保存至: '{plot_save_path}'")
    plt.close()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=['mlp', 'attn'], default='mlp', help='选择模型类型: mlp 或 attn')
    parser.add_argument('--data_dir', type=str, default='data/simple', help='数据目录')
    parser.add_argument('--model_save_path', type=str, default='models/bc_policy.pth', help='模型保存路径')
    parser.add_argument('--use_validation', action='store_true', help='Attention模式下是否使用验证集')
    parser.add_argument('--val_ratio', type=float, default=0.1, help='验证集比例')
    args = parser.parse_args()

    if args.model == 'mlp':
        print("使用MLP策略网络进行训练。")
        train_mlp(args.data_dir, args.model_save_path, use_validation=args.use_validation, val_ratio=args.val_ratio)
    else:
        print("使用Attention策略网络进行训练。")
        train_attn(args.data_dir, args.model_save_path, use_validation=args.use_validation, val_ratio=args.val_ratio)

if __name__ == "__main__":
    main()