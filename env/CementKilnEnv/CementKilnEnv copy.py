import importlib
import os
import re
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Optional

import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import torch

# 导入强化学习库
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

import gymnasium as gym
from gymnasium.envs.registration import register

import numpy as np


# from model import *
from env.CementKilnEnv.model import *


MODEL_CLASSES = {
            'LSTM': LSTM,
            'LSTM_ekan': LSTM_ekan,
            'CNN': CNN,
            'CNN_LSTM': CNN_LSTM,
            'BiLSTM': BiLSTM,
            'BiLSTM_ekan': BiLSTM_ekan,
            'GRU': GRU,
            'GRU_ekan': GRU_ekan,
            'TCN': TemporalConvNet,
            'CNN_TCN':Cnn_TemporalConvNet,
            'TCN_ekan': TemporalConvNet_ekan,
            'Transformer': TimeSeriesTransformer,
            'Transformer_ekan': TimeSeriesTransformer_ekan, 
            'DenseRMoK': DenseRMoK
        }
  
class CementKilnEnvV2(gym.Env):
    def __init__(self, energy_model, quality_model, data, num_states, num_actions, reward_dim, window_size=60, use_real_data=False):
        super(CementKilnEnvV2, self).__init__()

        # 参数
        self.energy_model = energy_model
        self.quality_model = quality_model
        self.datasets = data  # 真实生产数据, shape = [total_steps, 16]
        self.window_size = window_size
        self.use_real_data = use_real_data  # 是否使用真实数据更新state
        self.num_actions = num_actions
        self.num_states = num_states
        self.seed_value = None
        self.reward_dim = reward_dim
        self.max_steps = None  # 最大步数

        # 将self.dataset归一化
        fCaO_max = self.datasets['f_cao'].max()
        fCaO_min = self.datasets['f_cao'].min()
        fCaO_standard = 1.3
        self.fCaO_standard_scaled = (fCaO_standard - fCaO_min) / (fCaO_max - fCaO_min)

        # 使用sklearn将datasets归一化
        self.scaler = MinMaxScaler()
        datasets_scaled = self.scaler.fit_transform(self.datasets)
        self.datasets = pd.DataFrame(datasets_scaled, columns=self.datasets.columns, index=self.datasets.index)
        
        self.scaler_energy = MinMaxScaler()
        self.scaler_quality = MinMaxScaler()
        self.scalered_energy = self.scaler_energy.fit_transform(self.datasets['吨熟料实物煤耗'].values.reshape(-1, 1))
        self.scalered_quality = self.scaler_quality.fit_transform(self.datasets['f_cao'].values.reshape(-1, 1))

        

        # 动作空间：10个动作，归一化在[0,1]
        self.action_space = spaces.Box(low=0.0, high=1.0, shape=(self.num_actions,), dtype=np.float32)

        # 状态空间：10个状态，归一化在[0,1]
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(self.num_states,), dtype=np.float32)

        # 初始化buffer
        self.reset()

    def reset(self, seed=None, **kwargs):
        if seed is not None:
            np.random.seed(seed)
        # 从数据中随机取一个起点（避免都从同一个地方训练）
        self.start_idx = np.random.randint(0, self.datasets.shape[0] - self.window_size - 1)
        self.current_step_idx = self.start_idx + self.window_size  # 第一个可控step
        self.max_steps = min(len(self.datasets)-self.current_step_idx, 200)

        # 初始化窗口buffer
        # self.window_buffer = self.dataset[self.start_idx:self.start_idx + self.window_size]  # shape=[60,16]
        self.window_buffer = self.datasets.iloc[self.start_idx:self.current_step_idx]  # shape=[60,16]     self.dataset.iloc[self.start_idx:self.start_idx + self.window_size]

        # 当前state
        # self.state = self.dataset[self.current_step_idx, :self.num_states]  # 前10列是state
        self.state = self.datasets.iloc[self.current_step_idx][:self.num_states]
        self.current_step=0

        return self.state, {}

    def step(self, action):
        """
        全部决策，状态即动作
        truncated: 是否达到认为设定的最大步数
        terminated: 是否达到dataset的最后一行
        """
        action = np.clip(action, 0.0, 1.0)
        self.state = action

        # 更新滑动窗口,将新的状态加入滑动窗口的最后一行
        self.window_buffer = np.vstack([self.window_buffer[1:], self.state])  # shape=[60,16]

        # 准备输入tensor
        input_tensor = torch.tensor(self.window_buffer, dtype=torch.float32).unsqueeze(0)  # shape=[1,60,16]

        # 模型预测
        with torch.no_grad():
            predicted_energy = self.energy_model(input_tensor).cpu().numpy().squeeze(0)  # 标量或一维数组
            predicted_quality = self.quality_model(input_tensor).cpu().numpy().squeeze(0)
        
        # # 反归一化
        # predicted_energy = self.denormalize_energy(predicted_energy)
        # predicted_quality = self.denormalize_quality(predicted_quality)


        reward = np.array([-predicted_energy, -np.abs(predicted_quality - self.fCaO_standard_scaled)], dtype=np.float32).reshape(-1)
        
        self.current_step += 1
        terminated = False
        truncated = False
        if self.current_step >= self.max_steps:
            truncated = True
        else:
            truncated = False 
        
        if self.use_real_data:
            if self.current_step_idx >= len(self.datasets) - 1:
                terminated = True
            else:
                terminated = False
                self.state = self.datasets.iloc[self.current_step_idx][:self.num_states]
        else:
            terminated = False


        return self.state, reward, terminated, truncated, {}


    def stepbeifen(self, action):
        action = np.clip(action, 0.0, 1.0)

        # 拼接 state + action
        # current_input = np.concatenate([self.state, action], axis=-1)
        current_input = action

        # 更新滑动窗口
        self.window_buffer = np.vstack([self.window_buffer[1:], current_input])  # shape=[60,16]

        # 准备输入tensor
        input_tensor = torch.tensor(self.window_buffer, dtype=torch.float64).unsqueeze(0)  # shape=[1,60,16]

        # 模型预测
        with torch.no_grad():
            predicted_energy = self.energy_model(input_tensor).cpu().numpy().squeeze(0)  # 标量或一维数组
            predicted_quality = self.quality_model(input_tensor).cpu().numpy().squeeze(0)

        # 计算reward（这里简单示例：reward是能耗的负数，可以加权结合质量指标）
        # reward = -predicted_energy + predicted_quality
        reward = np.array([-predicted_energy, predicted_quality], dtype=np.float32).reshape(-1)

        # reward = np.array([-predicted_energy, predicted_quality], dtype=np.float32)
        # 更新state
        if self.use_real_data:
            self.current_step_idx += 1
            if self.current_step_idx >= len(self.datasets) - 1:
                terminated = True
            else:
                terminated = False
                self.state = self.datasets.iloc[self.current_step_idx][:self.num_states]
                # self.state = self.dataset[self.current_step_idx, :self.num_states]  # 下一步state
        else:
            # 如果未来不用真实数据，可以在这里添加state预测逻辑
            terminated = False
            # self.state = your_prediction_function()
        # 按照max_steps设置最大步数终止
        if self.current_step_idx - self.start_idx >= self.max_steps:
            truncated = True
        else:
            truncated = False 
         

        return self.state, reward, terminated, truncated, {}



    def render(self, mode='human'):
        pass

    def close(self):
        pass
 
    
def load_data(file_name: str, data_path: str = 'datasets'):
    # 1. 解析 file_name
    data_name = file_name.split('_')[0]
    data_path = os.path.join(data_path, f'{data_name}')
    data = pd.read_csv(os.path.join(data_path, 'data.csv'))
    # 删除DateTime列，获取前60行
    data = data.drop(columns=['DateTime'])
    data = data.iloc[:6000, :]
    
    # data = torch.tensor(data.values, dtype=torch.float32)
    
    return data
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
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)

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
    # print(model)
    return model
def make_env():
    return CementKilnEnvV2(energy_model=energy_model, quality_model=quality_model, data=dataset, num_states=19, num_actions=19, reward_dim=2)

# def save_model(self, model, model_name, path):
#         file_path = os.path.join(path, f'{model_name}.pth')
#         checkpoint = {
#             'model_state_dict': model.state_dict(),  # 模型权重
#             'hyperparameters': self.hyperparameters       # 模型超参数
#         }
#         torch.save(checkpoint,file_path)
def load_model_(file_name,base_checkpoint_path: str = 'checkpoint', 
               model_folder: str = 'models/predict_model'):
    parts = file_name.split('_')
    data_name = parts[0]
    model_name = parts[-1]
    file_path = os.path.join(base_checkpoint_path, f'{data_name}_{file_name}/checkpoint.pth')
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
    return model

def predict_(self, model_name,file_path, data):
    checkpoint = torch.load(file_path,weights_only=True)
    hyperparameters = checkpoint['hyperparameters']
    
    model_class = self.MODEL_CLASSES.get(model_name)
    if model_class is None:
        raise ValueError(f"Model class {model_name} not found.")

    # 使用超参数实例化模型
    model = model_class(**hyperparameters)
        
    # 加载模型参数
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(self.args.device)
    
    model.eval()  # 设置为评估模式
    # logger.info(f"模型从{file_path}加载成功")
    with torch.no_grad():
        y_pre = model(data)
    return y_pre

    

    
if __name__ == '__main__':

    # dataset = load_data('回转窑decisiondata_TCN')
    # energy_model = load_model_('二线回转窑煤耗样本_TCN')
    # # quality_model = load_model('二线回转窑煤耗样本_CNN')
    # quality_model = load_model_('二线窑fcao样本alter_TCN')
    # # 1. 注册环境
    # register(
    #     id='CementKiln-v0',  # id必须唯一
    #     entry_point='CementKilnEnv',
    # )
    # # sb3要求用make_vec_env封装成并行环境，这里只开一个 n_envs=1
    # env = make_vec_env(make_env, n_envs=1)
    # # rl_model = PPO("MlpPolicy", env, device='cuda:1', verbose=2)
    # rl_model = PPO("MlpPolicy", env, device='cuda', verbose=2)
    # rl_model.learn(total_timesteps=100000)
    # rl_model.save("ppo_cementkiln")
    # env.close()
    # print("Training finished.")
    # # env = CementKilnEnv(energy_model=energy_model, quality_model=quality_model)
    # # reset = env.reset()
    # # state, reward, terminated, truncated, {} = env.step()

    dataset = load_data('回转窑decisiondata')
    energy_model = load_model_('二线回转窑煤耗样本_TCN')
    quality_model = load_model_('二线窑fcao样本alter_TCN')
        # 模型推理函数
    def predict_in_chunks(dataset, chunk_size=60):
        results_energy = []
        results_quality = []

        for i in range(0, len(dataset) - chunk_size + 1):
            chunk = dataset.iloc[i:i+chunk_size]  # 取连续60行
            tensor_input = torch.tensor(chunk.values, dtype=torch.float32).unsqueeze(0)  # shape: [1, 60, features]

            with torch.no_grad():
                energy_out = energy_model(tensor_input)
                quality_out = quality_model(tensor_input)

            results_energy.append(energy_out.cpu().numpy())
            results_quality.append(quality_out.cpu().numpy())

        return results_energy, results_quality

    # 执行预测
    results_energy, results_quality = predict_in_chunks(dataset)
    true_energy = dataset['吨熟料实物煤耗']
    true_quality = dataset['f_cao']
    # 绘制曲线图
    
