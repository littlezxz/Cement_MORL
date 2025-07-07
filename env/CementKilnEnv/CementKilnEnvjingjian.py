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
from collections import deque

# from model import *
from env.CementKilnEnv.model import *


MODEL_CLASSES = {
            'LSTM': LSTM,
            'LSTM_ekan': LSTM_ekan,
            'CNN': CNN,
            'CNNLSTM': CNN_LSTM,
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
'''
    加载npz文件
    全部决策，即state=action
'''
class CementKilnEnvV2(gym.Env):
    def __init__(self, energy_model, quality_model, data, num_states, num_actions, reward_dim, window_size=60, use_real_data=True):
        super(CementKilnEnvV2, self).__init__()
        columns = ['烟室NOX反馈', '一级筒O2反馈', '一级筒CO反馈', '四级筒下料温度', '四级筒下料温度左',
       '分解炉出口温度2', '窑尾温度', '窑电流平均值', '二次风温平均值', '喂料量反馈', '吨熟料实物煤耗', '窑系统单位电耗']

        # 参数
        self.energy_model = energy_model
        self.quality_model = quality_model
        # self.datasets = data  # 真实生产数据, shape = [total_steps, 16]
        self.datasets,fCaO = load_data_npz('回转窑decisiondata_data')
        self.window_size = window_size
        self.use_real_data = use_real_data  # 是否使用真实数据更新state
        self.num_actions = num_actions
        self.num_states = num_states
        self.seed_value = None
        self.reward_dim = reward_dim
        self.max_steps = None  # 最大步数

        # 将self.dataset归一化
        # fCaO_max = self.datasets['f_cao'].max()
        # fCaO_min = self.datasets['f_cao'].min()
        fCaO_max = 1.99
        fCaO_min = 0.29
        fCaO_standard = 1.3
        self.fCaO_standard_scaled = (fCaO_standard - fCaO_min) / (fCaO_max - fCaO_min)

        num_samples, time_window, feature_dim = self.datasets.shape
        self.datasets = self.datasets.reshape(-1, feature_dim)
        self.datasets_with_columns = pd.DataFrame(self.datasets, columns=columns)
        # 使用sklearn将datasets归一化
        self.scaler = MinMaxScaler()
        datasets_scaled = self.scaler.fit_transform(self.datasets)
        # self.datasets = pd.DataFrame(datasets_scaled, columns=self.datasets.columns, index=self.datasets.index)
        self.datasets = datasets_scaled.reshape(num_samples, time_window, feature_dim)
        
        self.scaler_energy = MinMaxScaler()
        self.scaler_quality = MinMaxScaler()
        self.scalered_energy = self.scaler_energy.fit_transform(self.datasets_with_columns['吨熟料实物煤耗'].values.reshape(-1, 1))
        self.scalered_quality = self.scaler_quality.fit_transform(fCaO.reshape(-1, 1))

        

        # 动作空间：10个动作，归一化在[0,1]
        self.action_space = spaces.Box(low=0.0, high=1.0, shape=(self.num_actions,), dtype=np.float32)

        # 状态空间：10个状态，归一化在[0,1]   self.window_size
        # self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(self.num_states,), dtype=np.float32)
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(self.window_size, self.num_states), dtype=np.float32)

        # 初始化奖励队列
        self.reward_energy_queue = deque(maxlen=5)
        self.reward_quality_queue = deque(maxlen=5)
        # 设定阈值
        self.reward_energy_threshold = -0.5
        self.reward_quality_threshold = -0.08

        # 初始化buffer
        self.reset()

    def reset(self, seed=None, **kwargs):
        if seed is not None:
            np.random.seed(seed)
            
        while True:
            new_idx = np.random.randint(0, self.datasets.shape[0])
            if not hasattr(self, 'last_idx') or new_idx != self.last_idx:
                break
            
        self.start_idx = new_idx
        self.last_idx = new_idx
        
        # # 从数据中随机取一个起点（避免都从同一个地方训练）
        # self.start_idx = np.random.randint(0, self.datasets.shape[0] - self.window_size - 1)
        self.current_step_idx = (self.start_idx + 1) * self.window_size  # 第一个可控step,self.current_step_idx最大值是len(self.dataset)-1,最小是self.window_size+1
        self.max_steps = min(self.datasets.shape[0] * self.window_size - self.current_step_idx, self.window_size)   # len(self.datasets)-self.current_step_idx最小是1,最大是len(self.datasets)-self.window_size
        # print("max_steps:", self.max_steps)

        # 初始化窗口buffer
        self.window_buffer = self.datasets[self.start_idx]  # shape=[60,16]     
        
        # 当前state
        self.state = self.window_buffer[-1:,:]
        self.current_step=0

        self.reward_energy_queue.clear()
        self.reward_quality_queue.clear()

        return self.state, {}

    def step(self, action):
        
        action = np.clip(action, 0.0, 1.0)
        self.state = action

        # 更新滑动窗口,将新的状态加入滑动窗口的最后一行
        self.window_buffer = np.vstack([self.window_buffer[1:], self.state])  # shape=[60,16]

        # 准备输入tensor
        input_tensor = torch.tensor(self.window_buffer, dtype=torch.float64).unsqueeze(0).to("cpu") # shape=[1,60,16]


        # 模型预测
        with torch.no_grad():
            predicted_energy = self.energy_model(input_tensor).cpu().numpy().squeeze(0)  # 标量或一维数组
            predicted_quality = self.quality_model(input_tensor).cpu().numpy().squeeze(0)
        
        # # 反归一化
        # predicted_energy = self.denormalize_energy(predicted_energy)
        # predicted_quality = self.denormalize_quality(predicted_quality)

        reward_energy = -predicted_energy
        reward_quality = -np.abs(predicted_quality - self.fCaO_standard_scaled)

        reward = np.array([reward_energy, reward_quality], dtype=np.float32).reshape(-1)

        # 记录奖励
        self.reward_quality_queue.append(reward_quality)
        self.reward_energy_queue.append(reward_energy)
        
        self.current_step += 1
        truncated = False
        terminated = False

        if self.current_step >= self.max_steps or self.current_step_idx >= self.datasets.shape[0]*self.window_size - 1:
            terminated = True

        if len(self.reward_quality_queue) == 5 and len(self.reward_energy_queue) == 5:
            if all(r > self.reward_quality_threshold for r in self.reward_quality_queue) and all(r > self.reward_energy_threshold for r in self.reward_energy_queue):
                truncated = True
            else:
                truncated = False


        return self.window_buffer, reward, terminated, truncated, {}

'''
    加载npz文件
    部分决策，action为操作变量，
    state为被控变量，
    reward根据目标变量计算
'''
class CementKilnEnvV3(gym.Env):
    def __init__(self, energy_model, quality_model, data, num_states, num_actions, reward_dim, window_size=60, use_real_data=True):
        super(CementKilnEnvV3, self).__init__()
        # self.state_columns = ['分解炉煤反馈', '高温风机转速反馈', '窑头煤反馈', '喂料量反馈', '窑转速反馈',
        #                         '窑头排风机变频转速反馈', '烟室CO反馈', '烟室O2反馈', '一级筒CO反馈', '一级筒O2反馈',
        #                         'C11A出口压力反馈', 'C11B出口压力反馈', '高温风机电流反馈', '烟室NOX反馈', '二次风温平均值',
        #                         '窑电流反馈', 'C4A出口温度', 'C4B出口温度','吨熟料实物煤耗', '窑系统单位电耗']
        # self.action_columns = ['分解炉煤反馈', '高温风机转速反馈', '窑头煤反馈', '喂料量反馈', '窑转速反馈', '窑头排风机变频转速反馈']

        self.state_columns = ['烟室NOX反馈', '一级筒O2反馈', '一级筒CO反馈', '四级筒下料温度', '四级筒下料温度左', '分解炉出口温度2', '窑尾温度', '窑电流平均值', '二次风温平均值', '喂料量反馈', '吨熟料实物煤耗', '窑系统单位电耗']
        self.action_columns = ['烟室NOX反馈', '一级筒O2反馈', '一级筒CO反馈', '四级筒下料温度', '四级筒下料温度左', '分解炉出口温度2', '窑尾温度', '窑电流平均值', '二次风温平均值', '喂料量反馈', '吨熟料实物煤耗']
        # 参数
        self.energy_model = energy_model
        self.quality_model = quality_model
        # 状态转移模型
        self.s_transfer_model = load_model_('煤fCaO状态转移_TCN')
        # self.datasets = data  # 真实生产数据, shape = [total_steps, 16]   /mnt/data/zxz/train_data/二线窑fcao样本alter/data.npz/data.npz
        self.datasets,fCaO = load_data_npz(file_name='/二线窑fcao样本alter', data_path='/mnt/data/zxz/train_data/')
        self.window_size = window_size
        self.use_real_data = use_real_data  # 是否使用真实数据更新state
        self.num_actions = num_actions
        self.num_states = num_states
        self.seed_value = None
        self.reward_dim = reward_dim
        self.max_steps = 200

        # 将self.dataset归一化
        # fCaO_max = self.datasets['f_cao'].max()
        # fCaO_min = self.datasets['f_cao'].min()
        fCaO_max = 1.99
        fCaO_min = 0.29
        fCaO_standard = 1.3
        self.fCaO_standard_scaled = (fCaO_standard - fCaO_min) / (fCaO_max - fCaO_min)

        num_samples, time_window, feature_dim = self.datasets.shape
        self.datasets = self.datasets.reshape(-1, feature_dim)
        self.datasets_with_columns = pd.DataFrame(self.datasets, columns=self.state_columns)
        # 使用sklearn将datasets归一化
        self.scaler = MinMaxScaler()
        datasets_scaled = self.scaler.fit_transform(self.datasets)
        # self.datasets = pd.DataFrame(datasets_scaled, columns=self.datasets.columns, index=self.datasets.index)
        self.datasets = datasets_scaled.reshape(num_samples, time_window, feature_dim)
        
        self.scaler_energy = MinMaxScaler()
        self.scaler_quality = MinMaxScaler()
        self.scalered_energy = self.scaler_energy.fit_transform(self.datasets_with_columns['吨熟料实物煤耗'].values.reshape(-1, 1))
        self.scalered_quality = self.scaler_quality.fit_transform(fCaO.reshape(-1, 1))


        self.action_space = spaces.Box(low=0.0, high=1.0, shape=(self.num_actions,), dtype=np.float32)

        # 状态空间：10个状态，归一化在[0,1]   self.window_size
        # self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(self.num_states,), dtype=np.float32)
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(self.window_size, self.num_states), dtype=np.float32)

        # 初始化奖励队列
        self.reward_energy_queue = deque(maxlen=5)
        self.reward_quality_queue = deque(maxlen=5)
        # 设定阈值
        self.reward_energy_threshold = -0.55
        self.reward_quality_threshold = -0.15
        


        # 初始化buffer
        self.reset()

    def reset(self, seed=None, **kwargs):
        if seed is not None:
            np.random.seed(seed)
            
        while True:
            new_idx = np.random.randint(0, self.datasets.shape[0])
            if not hasattr(self, 'last_idx') or new_idx != self.last_idx:
                break
            
        self.start_idx = new_idx
        self.last_idx = new_idx


        # 初始化窗口buffer
        self.window_buffer = self.datasets[self.start_idx]  # shape=[60,16]     
        
        # 当前state
        self.state = self.window_buffer[:,self.num_actions:]
        self.action = self.window_buffer[:, :self.num_actions]
        self.current_step=0

        self.reward_energy_queue.clear()
        self.reward_quality_queue.clear()

        return self.window_buffer, {}

    def step(self, action):
        self.current_step += 1
        
        action = np.clip(action, 0.0, 1.0)
        # 将action拼接到self.action的最后一行，并删除第一行
        self.action = np.vstack([self.action[1:], action.reshape(-1, self.num_actions)])
        # 使用状态转移模型更新state
        new_state = self.s_transfer_model(torch.tensor(self.window_buffer, dtype=torch.float64).unsqueeze(0).to("cpu"))
        # 将新的state拼接到self.state的最后一行，并删除第一行
        self.state = np.vstack([self.state[1:], new_state.detach().cpu().numpy()])
        self.window_buffer = np.hstack([self.action, self.state])
        # 使用self.energy_model和self.quality_model预测新的energy和quality
        with torch.no_grad():
            predicted_energy = self.energy_model(torch.tensor(self.window_buffer, dtype=torch.float64).unsqueeze(0).to("cpu")).cpu().numpy().squeeze(0)  # 标量或一维数组
            predicted_quality = self.quality_model(torch.tensor(self.window_buffer, dtype=torch.float64).unsqueeze(0).to("cpu")).cpu().numpy().squeeze(0)

        # # 反归一化
        # predicted_energy = self.denormalize_energy(predicted_energy)
        # predicted_quality = self.denormalize_quality(predicted_quality)

        reward_energy = -predicted_energy
        reward_quality = -np.abs(predicted_quality - self.fCaO_standard_scaled)

        reward = np.array([reward_energy, reward_quality], dtype=np.float32).reshape(-1)

        # 记录奖励
        self.reward_quality_queue.append(reward_quality)
        self.reward_energy_queue.append(reward_energy)
        

        truncated = False
        terminated = False
        
        # 若 reward 某一维达到失败阈值 → 自然终止
        if len(self.reward_quality_queue) == 5 and len(self.reward_energy_queue) == 5:
            if all(r < self.reward_quality_threshold for r in self.reward_quality_queue) and all(r < self.reward_energy_threshold for r in self.reward_energy_queue):
                terminated = True

        if self.current_step >= self.max_steps:
            truncated = True



        return self.window_buffer, reward, terminated, truncated, {}



 
    
def load_data(file_name: str, data_path: str = '/mnt/data/zxz/datasets'):
    # 1. 解析 file_name
    data_name = file_name.split('_')[0]
    data_path = os.path.join(data_path, f'{data_name}')
    data = pd.read_csv(os.path.join(data_path, 'data.csv'))
    # 删除DateTime列，获取前60行
    data = data.drop(columns=['DateTime'])
    data = data.iloc[:6000, :]
    
    # data = torch.tensor(data.values, dtype=torch.float32)
    
    return data

def load_data_npz(file_name: str = '回转窑decisiondata_data/', data_path: str = '/mnt/data/zxz/train_data/'):
    data = np.load(f'{data_path+file_name}/data.npz')
    x = data['x']
    y = data['y']
    
    return x, y

def load_model_(file_name,base_checkpoint_path: str = 'checkpoint', 
               model_folder: str = 'models/predict_model'):
    parts = file_name.split('_')
    data_name = parts[0]
    model_name = parts[-1]
    file_path = os.path.join(base_checkpoint_path, f'{data_name}_{file_name}/checkpoint.pth')
    checkpoint = torch.load(file_path,weights_only=True)
    # checkpoint = torch.load(file_path,map_location='cpu')
    hyperparameters = checkpoint['hyperparameters']
    
    model_class = MODEL_CLASSES.get(model_name)
    if model_class is None:
        raise ValueError(f"Model class {model_name} not found.")

    # 使用超参数实例化模型
    model = model_class(**hyperparameters)
        
    # 加载模型参数
    model.load_state_dict(checkpoint['model_state_dict'])
    # model = model.to(torch.double)
    model.to('cpu')
    model.eval()  # 设置为评估模式
    # logger.info(f"模型从{file_path}加载成功")
    
    # print(model)
    return model
