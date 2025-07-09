import pandas as pd
from MORL_stablebaselines3.utility_function.utility_function_parameterized import Utility_Function_Parameterized
from MORL_stablebaselines3.utility_function.utility_function_programmed import Utility_Function_Programmed
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import os
import glob
from IPython import embed
import sys
import argparse
from sklearn.preprocessing import MinMaxScaler, StandardScaler

parser = argparse.ArgumentParser(description="Generating a set of utility functions")
parser.add_argument(
    '--reward_shape',
    help="Dimension of reward function",
    type=int,
    default=2,
)
parser.add_argument(
    '--num_utility_function',
    help="Number of generated utility functions",
    type=int,
    default=50,
)

args = parser.parse_args()

reward_shape, num_utility_function = args.reward_shape, args.num_utility_function

model_dir = f'utility-model/'
plot_dir = f'utility-plot/'

try:
    data = pd.read_csv('/mnt/data/zxz/datasets/回转窑decisiondata/data.csv')
except:
    data = pd.read_csv('datasets/回转窑decisiondata/data.csv')

# data = pd.read_csv('/mnt/data/zxz/datasets/回转窑decisiondata/data.csv')
print(f"数据形状：{data.shape}")

try:
    limits = {
        '吨熟料实物煤耗': (20, 150),
        '窑系统单位电耗': (20, 50),
        'f_cao': (0, 5)
        }
    # 遍历需要剔除异常值的列并根据上下限剔除异常值
    for column, (lower_limit, upper_limit) in limits.items():
        if column in data.columns:
            data.loc[(data[column] <= lower_limit) | (data[column] >= upper_limit), column] = np.nan

    # 删除包含NaN值的行
    # data.dropna(inplace=True)
    data.dropna(inplace=True)
    print("已知目标范围，去除异常值成功！")
    print(f"去除异常值后的数据形状：{data.shape}")
except Exception as e:
    print(f"已知目标范围，去除异常值失败，原因：{e}！")

'''fCaO先归一化再做差'''
# datasets = data[['吨熟料实物煤耗','f_cao']]
# fCaO_max = datasets['f_cao'].max()
# fCaO_min = datasets['f_cao'].min()
# fCaO_standard = 1.3
# fCaO_standard_scaled = (fCaO_standard - fCaO_min) / (fCaO_max - fCaO_min)
# print("fCaO_standard_scaled：",fCaO_standard_scaled)
# # 使用sklearn将datasets归一化
# scaler = MinMaxScaler()
# datasets_scaled = scaler.fit_transform(datasets)
# datasets = pd.DataFrame(datasets_scaled, columns=datasets.columns, index=datasets.index)
# print("数据最大值：",[datasets.max()])
# print("数据最小值：",[datasets.min()])
# # 将datasets中的'吨熟料实物煤耗'列的值乘以-1，
# datasets['吨熟料实物煤耗'] = -datasets['吨熟料实物煤耗']
# # 计算datasets中的'f_cao'列的值与1.3的差值
# datasets['f_cao'] = -np.abs(datasets['f_cao'] - fCaO_standard_scaled)
# print("数据最大值：",[datasets.max()])
# print("数据最小值：",[datasets.min()])

'''fCaO先做差再归一化'''
datasets = data[['吨熟料实物煤耗','f_cao']]
fCaO_standard = 1.3
coal_standard = 80
datasets['f_cao'] = np.abs(datasets['f_cao'] - fCaO_standard)
datasets['吨熟料实物煤耗'] = np.abs(datasets['吨熟料实物煤耗'] - coal_standard)
scaler = MinMaxScaler()
datasets_scaled = scaler.fit_transform(datasets)
datasets = pd.DataFrame(datasets_scaled, columns=datasets.columns, index=datasets.index)
# datasets['吨熟料实物煤耗'] = -datasets['吨熟料实物煤耗']
# datasets['f_cao'] = -datasets['f_cao']

# 把dataset转成numpy数组
datasets = datasets.values
# 获取dataset的最大最小值
dataset_min = datasets.min(axis=0)
dataset_max = datasets.max(axis=0)
# 扰动数据集
data_range = dataset_max - dataset_min
datasets_delta = np.random.uniform(low=-0.1 * data_range, high=0.1 * data_range, size=[datasets.shape[0], datasets.shape[1]])

# scale = 100
# # 数据集
# datasets = np.random.uniform(low=0.1 * scale, high=0.9 * scale, size=[1000, reward_shape])
# # 扰动数据集
# datasets_delta = np.random.uniform(low=-0.1 * scale, high=0.1 * scale, size=[1000, reward_shape])
# 扰动数据集的L2范数
norm_delta = np.linalg.norm(datasets_delta, axis=-1)
min_val = dataset_min
max_val = dataset_max

def compute_grads(utility_function):
    """
    计算效用函数的梯度
    :param utility_function: 效用函数
    :return: 原始值、扰动后的值和梯度
    """
    with torch.no_grad():
        # 计算原始数据点的效用值
        value = utility_function(datasets, scale_back=False)
        # 计算扰动后数据点的效用值
        value_near = utility_function(datasets + datasets_delta, scale_back=False)
        results = []
        # 计算每个维度的梯度
        for i in range(reward_shape):
            delta = np.zeros_like(datasets_delta)
            delta[:, i] = 0.1 * data_range[i]  # 使用对应维度的范围
            values_near = utility_function(datasets + delta, scale_back=False)
            results.append((values_near - value) / (0.1 * data_range[i]))
    grad = np.stack(results, axis=-1)
    return value, value_near, grad

def train_utility(utility_function, values, values_near, values_grad):
    """
    训练效用函数
    :param utility_function: 要训练的效用函数
    :param values: 已有效用函数的原始值
    :param values_near: 已有效用函数的扰动值
    :param values_grad: 已有效用函数的梯度
    :return: 训练损失
    """
    print(f'Start Training #{len(values)}')
    learning_rate = 5e-3
    optim = torch.optim.Adam(utility_function.parameters(), lr=learning_rate)
    epochs = 3000
        
    value_tensor = torch.as_tensor(values).cuda()  # [num_others, dataset_size]
    value_near_tensor = torch.as_tensor(values_near).cuda()
    value_grad_tensor = torch.as_tensor(values_grad).cuda()
    value_grad_tensor = value_grad_tensor / (value_grad_tensor.norm(dim=-1).unsqueeze(-1) + 1e-6)
    
    # 计算距离和角度
    dist_tensor = torch.as_tensor(norm_delta).cuda()
    # 使用data_range的平均值来归一化距离
    avg_data_range = np.mean(data_range)
    degree_tensor = torch.atan2(value_tensor - value_near_tensor, dist_tensor.unsqueeze(0) / avg_data_range)
    
    # 训练循环
    for _ in range(epochs):
        # 计算当前效用函数的值
        value_current = utility_function(datasets, return_numpy=False, scale_back=False)
        # print(value_current)
        value_near_current = utility_function(datasets + datasets_delta, return_numpy=False, scale_back=False)
        
        # 计算当前角度
        degree_current = torch.atan2(value_current - value_near_current, dist_tensor / avg_data_range)
        
        # 计算各种距离
        dist_value = ((value_tensor - value_current.unsqueeze(0)) ** 2).sum(1)
        dist_degree = ((degree_tensor - degree_current.unsqueeze(0)) ** 2).sum(1)
        dist_grad = torch.zeros_like(dist_degree)

        # 计算损失
        loss_value = torch.logsumexp(-dist_value, 0)
        loss_degree = torch.logsumexp(-dist_degree, 0)
        loss_grad = torch.logsumexp(-dist_grad, 0)
        loss = 0.1 * loss_value + 0.5 * loss_degree + 0.0 * loss_grad
        
        # 打印训练信息
        if (_+1) % 20 == 0:
            print(f'epoch {_+1}: loss: {loss.item()}, loss_value: {loss_value.item()}, loss_degree: {loss_degree.item()}, loss_grad: {loss_grad.item()}')

        # 优化步骤
        optim.zero_grad()
        loss.backward()
        optim.step()

        # 确保权重为正
        utility_function.make_monotone()
        
    print(f'End Training #{len(values)}')
    
    # 计算最终梯度
    with torch.no_grad():
        value, value_near, grad = compute_grads(utility_function)
        values.append(value)
        values_near.append(value_near)
        values_grad.append(grad)
        
    return loss.item()

def generate_utility():
    """
    生成效用函数的主函数
    """
    # 创建确定性效用函数
    dummy_utility_function = Utility_Function_Programmed(reward_shape=reward_shape, function_choice=0)
    
    num_deterministic_utility = len(dummy_utility_function.utility_functions)
    utility_function_list = []
    loss_list = []
    
    # 添加确定性效用函数
    for i in range(num_deterministic_utility):
        utility_function = Utility_Function_Programmed(reward_shape=reward_shape, lamda=0.0, function_choice=i)
        utility_function.min_val = min_val.copy()
        utility_function.max_val = max_val.copy()
        utility_function_list.append(utility_function)
        loss_list.append(0.0)
    
    # 初始化值列表
    values = []
    values_near = []
    values_grad = []
    
    # 计算确定性效用函数的值和梯度
    for utility_function in utility_function_list:
        with torch.no_grad():
            value, value_near, grad = compute_grads(utility_function)
            values.append(value)
            values_near.append(value_near)
            values_grad.append(grad)
    
    # 生成参数化效用函数
    for _ in range(num_utility_function):
        utility_function = Utility_Function_Parameterized(reward_shape=reward_shape, lamda=0.1, max_weight=0.5, size_factor=2).cuda()
        utility_function.min_val = min_val.copy()
        utility_function.max_val = max_val.copy()
        loss = train_utility(utility_function, values, values_near, values_grad)
        utility_function_list.append(utility_function)
        loss_list.append(loss)
    
    # 绘制和保存效用函数
    plot_utility(utility_function_list[num_deterministic_utility:], loss_list)
    save_utility(utility_function_list[num_deterministic_utility:], start=0)

def plot_utility(utility_function_list, loss_list):
    """
    绘制效用函数
    :param utility_function_list: 效用函数列表
    :param loss_list: 损失列表
    """
    # 创建网格点
    X, Y = np.meshgrid(np.linspace(min_val[0], max_val[0], 256), np.linspace(min_val[1], max_val[1], 256))
    XY = np.stack([X, Y], -1).reshape(256 * 256, 2)
    
    # 处理高维情况
    if reward_shape >= 3:
        others = np.zeros([256 * 256, reward_shape - 2])
        XY = np.concatenate([XY, others], 1)
    
    # 绘制每个效用函数
    for i, (utility, loss) in enumerate(zip(utility_function_list, loss_list)):
        if i % 10 == 0:
            print(f'Plotting utility function #{i}/{len(utility_function_list)}')
        utility.eval()
        with torch.no_grad():
            Z = utility(XY)
        Z = Z.reshape(256, 256)
        levels = np.linspace(Z.min()-0.01, Z.max()+0.01, 60)
        
        # 绘制等高线图
        plt.clf()
        plt.contourf(X, Y, Z, levels=levels, cmap='plasma')
        plt.colorbar()
        plt.title(f'Utility function #{i}')
        os.makedirs(f'{plot_dir}/dim-{reward_shape}', exist_ok=True)
        plt.savefig(f'{plot_dir}/dim-{reward_shape}/utility-{i}.png', dpi=800)

def save_utility(utility_function_list, start):
    """
    保存效用函数
    :param utility_function_list: 效用函数列表
    :param start: 起始索引
    """
    os.makedirs(f'{model_dir}/dim-{reward_shape}', exist_ok=True)
    for i in range(start, len(utility_function_list)):
        torch.save(utility_function_list[i].state_dict(), f'{model_dir}/dim-{reward_shape}/utility-{i}.pt')

if __name__ == '__main__':
    generate_utility()