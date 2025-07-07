import importlib
import os
import re
import numpy as np
import pandas as pd
import torch
def read_pt():
    # 加载 .pt 文件
    data = torch.load("utility-model-selected/dim-2/utility-0.pt")

    # 查看内容（可能是模型、张量或字典）
    print(data)
    
def read_npz():
    # 加载 .npz 文件
    data = np.load("experiments/dpmorl/DPMORL.MountainCar.LossNormLamda_0.01/test_returns_policy_pretrain-0.npz")

    # 查看内容（可能是模型、张量或字典）
    print(data)

def load_model(file_name: str, base_checkpoint_path: str = 'checkpoint', 
               model_folder: str = 'models/predict_model', config_path: str = 'algo_config/algo_parameter.csv'):
    # 1. 解析 file_name
    parts = file_name.split('_')
    data_name = parts[0]
    algo_name = parts[-1]

    # 2. 加载 checkpoint
    checkpoint_path = os.path.join(base_checkpoint_path, f'{data_name}_{file_name}/checkpoint.pth')
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"未找到 checkpoint 文件: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location='cpu')

    # 3. 加载模型类
    model_file = os.path.join(model_folder, f'{algo_name}.py')
    if not os.path.exists(model_file):
        raise FileNotFoundError(f"未找到模型文件: {model_file}")
    
    spec = importlib.util.spec_from_file_location(algo_name, model_file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model_class = getattr(module, algo_name)

    # 4. 读取 config 配置文件
    config = pd.read_csv(config_path)
    if file_name not in config['project_name'].values:
        raise ValueError(f"配置文件中找不到项目: {file_name}")
    
    param_str = config.loc[config['project_name'] == file_name, 'parameter'].values[0]
    param_str = re.sub(r'(?<!\")(\b[a-zA-Z_]+\b)(?=\s*:)', r'"\1"', param_str)
    # 处理 value
    def repl_value(match):
        value = match.group(1)
        # 如果是数字（整数或者小数），保持原样
        if re.fullmatch(r'[-+]?\d+(\.\d+)?', value):
            return f':{value}'
        else:
            # 不是纯数字，则加引号
            return f':"{value}"'
    
    param_str = re.sub(r':\s*([^,]+)', repl_value, param_str)
    # 加上大括号
    param_str = '{' + param_str + '}'
    # 参数一般是字典格式的字符串，安全起见用ast.literal_eval解析
    import ast
    model_params = ast.literal_eval(param_str)

    # 5. 实例化 model
    model = model_class(model_params)
    
    # 6. 加载权重
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)

    model.eval()  # 设置为评估模式
    print(model)
    return model
    
# 加载数据，使用load_model()加载的模型进行预测
def load_data(file_name: str, model: torch.nn.Module, data_path: str = 'datasets',):
    # 1. 解析 file_name
    data_name = file_name.split('_')[0]
    data_path = os.path.join(data_path, f'{data_name}')
    data = pd.read_csv(os.path.join(data_path, 'data_in.csv'))
    # 删除DateTime列，获取前60行
    data = data.drop(columns=['DateTime'])
    data = data.iloc[:60, :]
    
    data = torch.tensor(data.values, dtype=torch.float32)
    data = data.unsqueeze(0)  # 添加一个维度，使其形状为 (1, 60, 16)

    # 2. 预测
    pred = model(data)

    # 3. 保存
    # data.to_csv(os.path.join(data_path, 'data_pred.csv'), index=False)
    print(pred)

    return pred

def generate_fcaodata(data1, data2):
    # data_in = ['DateTime', '烟室NOX反馈',  '四级筒下料温度',  '四级筒下料温度左',  '喂料量反馈',  '分解炉出口温度2',  '窑尾温度',  '窑电流平均值',  '二次风温平均值',  '吨熟料实物煤耗',  '窑系统单位电耗']
    # data1 = pd.read_csv('datasets/二线回转窑电耗样本/data_in.csv')
    # data2 = pd.read_csv('datasets/二线回转窑煤耗样本/data_in.csv')
    # data1 = data1
    # data2 = data2
    # 将data2中与data1中列名相同的列删除，但是保留DateTime列
    data2 = data2.drop(columns=[col for col in data2.columns if col in data1.columns and col != 'DateTime'])
    # 将data1和data2中的DateTime列相等的行合并
    data = pd.merge(data1, data2, on='DateTime')
    print(len(data.columns))
    # 从data中获取data_in列
    # data = data[data_in]
    print(data.shape)
    data.to_csv('datasets/二线窑fcao样本alter/data_in_zuhe.csv', index=False)
    # data = data.drop(columns=['DateTime'])
    # data = data.iloc[:60, :]
    # data.to_csv('datasets/二线窑fcao样本alter/data_in_60.csv', index=False)
def piejie(filename):
    data1 = pd.read_csv(f'datasets/{filename}/data_in.csv')
    data2 = pd.read_csv(f'datasets/{filename}/data_in241011.csv')
    data2['DateTime'] = pd.to_datetime(data2['DateTime'], format='%d/%m/%Y %H:%M:%S.%f', errors='coerce').dt.strftime('%Y-%m-%dT%H:%M:%S.%f').str.rstrip('0')
    print(data1.shape)
    print(data1.columns)
    print(data2.shape)
    print(data2.columns)
    # 将data2中与data1中列名相同的列拼接
    # 获取 data1 的列名
    data1_columns = data1.columns

    # 获取 data2 中与 data1 列名相同的列
    common_columns = [col for col in data2.columns if col in data1_columns]
    data1_common = data1[common_columns]
    data3 = pd.concat([data1_common, data2], axis=0)
    to_nan_list = [np.nan, None, "null", ""]
    data3.fillna(0)
    data3.replace(to_nan_list, np.nan,inplace=True)
    data3.dropna(axis=0, how='any', inplace=True)
    print(data3.shape)
    print(data3.columns)
    data3.to_csv(f'datasets/{filename}/data.csv', index=False)
    
    return data3
    
if __name__ == '__main__':
    # read_pt()
    # read_npz()   二线窑fcao样本alter    二线回转窑电耗样本  二线回转窑煤耗样本
    # model = load_model('二线回转窑电耗样本_CNN')
    # pred = load_data('二线窑fcao样本alter_CNN', model)
    
    
    # import gym
    # import torch
    # from stable_baselines3 import PPO
    # from stable_baselines3.common.vec_env import DummyVecEnv

    # env = DummyVecEnv([lambda: gym.make("CartPole-v1")])
    # model = PPO("MlpPolicy", env, device="cuda:1", verbose=2)

    # print("Using device:", model.device)
    # model.learn(total_timesteps=100000)
    
    # generate_fcaodata()
    
    data1 = piejie(filename='二线回转窑电耗样本')
    data2 = piejie(filename='二线回转窑煤耗样本')
    generate_fcaodata(data1, data2)

