import os
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from env.CementKilnEnv.CementKilnEnv import MODEL_CLASSES,load_data
from torch.utils.data import Dataset, DataLoader
import torch.optim as optim
import torch.nn as nn

# -------------------- 滑动窗口 Dataset --------------------
class KilnSequenceDataset(Dataset):
    def __init__(self, data, feature_cols, target_col, seq_len=60):
        self.features = data[feature_cols].values.astype(np.float64)
        self.targets = data[target_col].values.astype(np.float64)
        self.seq_len = seq_len

    def __len__(self):
        return len(self.features) - self.seq_len

    def __getitem__(self, idx):
        x = self.features[idx:idx + self.seq_len]
        y = self.targets[idx + self.seq_len]
        return torch.tensor(x, dtype=torch.float64), torch.tensor(y, dtype=torch.float64)

# -------------------- 模型训练函数 --------------------
def train_model(model, dataloader, optimizer, epochs=10, device='cpu'):
    model.to(device)
    model.train()
    loss_fn = nn.MSELoss()

    for epoch in range(epochs):
        total_loss = 0
        for x, y in dataloader:
            x, y = x.to(device), y.to(device).unsqueeze(1)
            optimizer.zero_grad()
            out = model(x)
            loss = loss_fn(out, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * x.size(0)

        avg_loss = total_loss / len(dataloader.dataset)
        print(f"Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.6f}")

# -------------------- 评估 + 绘图函数 --------------------
def evaluate_and_plot(model, dataloader, scaler, target_col, title, save_path, device='cpu'):
    model.eval()
    preds, trues = [], []

    with torch.no_grad():
        for x, y in dataloader:
            x = x.to(device)
            out = model(x).cpu().numpy().flatten()
            y = y.numpy().flatten()
            preds.extend(out)
            trues.extend(y)

    # 反归一化
    preds = scaler.inverse_transform(np.array(preds).reshape(-1, 1)).flatten()
    trues = scaler.inverse_transform(np.array(trues).reshape(-1, 1)).flatten()

    # 绘图
    plt.figure(figsize=(12, 6))
    plt.plot(trues, label='True', linewidth=2)
    plt.plot(preds, label='Predicted', linestyle='--')
    plt.title(title)
    plt.xlabel('Sample Index')
    plt.ylabel(target_col)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"[INFO] Saved plot to: {save_path}")


def load_model(file_name,base_checkpoint_path: str = 'checkpoint', 
               model_folder: str = 'models/predict_model'):
    parts = file_name.split('_')
    data_name = parts[0]
    model_name = parts[-1]
    file_path = os.path.join(base_checkpoint_path, f'{data_name}_{file_name}/checkpoint原始.pth')
    checkpoint = torch.load(file_path,weights_only=True)
    hyperparameters = checkpoint['hyperparameters']
    
    model_class = MODEL_CLASSES.get(model_name)
    if model_class is None:
        raise ValueError(f"Model class {model_name} not found.")

    # 使用超参数实例化模型
    model = model_class(**hyperparameters)
        
    # 加载模型参数
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to('cpu')    
    model.eval()  # 设置为评估模式
    # logger.info(f"模型从{file_path}加载成功")
    
    # print(model)
    return model, hyperparameters

def save_model(model, model_name,hyperparameters):
        # file_path = os.path.join(path, f'{model_name}.pth')
        file_path = f'{model_name}_checkpoint.pth'
        checkpoint = {
            'model_state_dict': model.state_dict(),  # 模型权重
            'hyperparameters': hyperparameters       # 模型超参数
        }
        torch.save(checkpoint,file_path)


# -------------------- 主流程 --------------------
if __name__ == '__main__':
    seq_len = 60
    batch_size = 64
    # epochs = 1
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 加载数据和模型
    raw_dataset = load_data('回转窑decisiondata')
    energy_model, energy_hyperparameters = load_model('双输出_TCN')
    quality_model, quality_hyperparameters = load_model('双输出_TCN')

    # 特征与目标
    feature_cols = raw_dataset.columns.tolist()
    target_energy_col = '吨熟料实物煤耗'
    target_quality_col = 'f_cao'
    
    feature_cols_ = [col for col in feature_cols if col not in [target_energy_col, target_quality_col]]

    # 特征归一化
    feature_scaler = MinMaxScaler()
    raw_dataset[feature_cols_] = feature_scaler.fit_transform(raw_dataset[feature_cols_])

    # 目标列归一化并覆盖至新列（供模型训练）
    energy_scaler = MinMaxScaler()
    quality_scaler = MinMaxScaler()
    raw_dataset[target_energy_col] = energy_scaler.fit_transform(raw_dataset[[target_energy_col]])
    raw_dataset[target_quality_col] = quality_scaler.fit_transform(raw_dataset[[target_quality_col]])

    # 构建数据集（使用归一化后的目标列）
    dataset_energy = KilnSequenceDataset(raw_dataset, feature_cols, target_energy_col, seq_len)
    dataset_quality = KilnSequenceDataset(raw_dataset, feature_cols, target_quality_col, seq_len)

    loader_energy = DataLoader(dataset_energy, batch_size=batch_size, shuffle=False)
    loader_quality = DataLoader(dataset_quality, batch_size=batch_size, shuffle=False)    
    
    test_loader_energy = DataLoader(dataset_energy, batch_size=batch_size, shuffle=False)
    test_loader_quality = DataLoader(dataset_quality, batch_size=batch_size, shuffle=False)

    # 优化器
    optimizer_energy = optim.Adam(energy_model.parameters(), lr=1e-4)
    optimizer_quality = optim.Adam(quality_model.parameters(), lr=1e-4)

    # 模型训练
    print("\n[INFO] Fine-tuning energy model...")
    train_model(energy_model, loader_energy, optimizer_energy, epochs=1000, device=device)

    print("\n[INFO] Fine-tuning quality model...")
    train_model(quality_model, loader_quality, optimizer_quality, epochs=1000, device=device)
    
    save_model(energy_model,'energy',energy_hyperparameters)
    save_model(quality_model,'quality',quality_hyperparameters)
    


    # # 保存 energy_model
    # energy_hyperparams = extract_tcn_hyperparameters(energy_model)
    # torch.save({
    #     'model_state_dict': energy_model.state_dict(),
    #     'hyperparameters': energy_hyperparams
    # }, 'finetuned_energy_model_full.pth')

    # # 保存 quality_model
    # quality_hyperparams = extract_tcn_hyperparameters(quality_model)
    # torch.save({
    #     'model_state_dict': quality_model.state_dict(),
    #     'hyperparameters': quality_hyperparams
    # }, 'finetuned_quality_model_full.pth')

    # 评估并绘图
    print("\n[INFO] Plotting energy prediction...")
    evaluate_and_plot(energy_model, test_loader_energy, energy_scaler, target_energy_col,
                      "Energy Prediction vs True", "energy_model_comparison.png", device)

    print("\n[INFO] Plotting quality prediction...")
    evaluate_and_plot(quality_model, test_loader_quality, quality_scaler, target_quality_col,
                      "Quality Prediction vs True", "quality_model_comparison.png", device)
