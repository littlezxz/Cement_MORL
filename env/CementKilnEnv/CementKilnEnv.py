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
import platform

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

class CementKilnEnv(gym.Env):
    """
    水泥回转窑运行过程环境。

    动作空间：10个归一化控制变量 [0,1]
    状态空间：10个归一化观测变量 [0,1]
    
    状态转移通过能耗预测模型和质量预测模型共同决定。
    """

    metadata = {
        "render_modes": [],
        "render_fps": 30,
    }

    def __init__(self, energy_model, quality_model):
        super().__init__()

        self.num_actions = 8
        self.num_states = 8

        self.action_space = spaces.Box(
            low=0.0, high=1.0, shape=(self.num_actions,), dtype=np.float32
        )
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(self.num_states,), dtype=np.float32
        )

        self.energy_model = energy_model
        self.quality_model = quality_model

        self.state = np.zeros(self.num_states, dtype=np.float32)  # 

    def step(self, action: np.ndarray):
        action = np.clip(action, 0.0, 1.0)
        
        input_data = np.concatenate([self.state, action], axis=-1)
        input_tensor = torch.tensor(input_data, dtype=torch.float32).unsqueeze(0)

        # 调用能耗模型、质量模型
        energy_pred = self.energy_model(input_tensor).detach().cpu().numpy().squeeze()
        quality_pred = self.quality_model(input_tensor).detach().cpu().numpy().squeeze()

        # 根据预测结果定义新的状态，这里简单示例为能耗和质量加噪声后的值作为部分新状态
        next_state = np.clip(np.random.normal(loc=0.5 * (energy_pred + quality_pred), scale=0.05, size=(self.num_states,)), 0.0, 1.0)

        self.state = next_state.astype(np.float32)

        # 定义奖励：既希望能耗低，又希望质量高
        reward = -energy_pred + quality_pred

        terminated = False
        truncated = False

        return self.state, reward, terminated, truncated, {}

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        self.state = np.random.uniform(low=0.0, high=1.0, size=(self.num_states,)).astype(np.float32)
        return self.state, {}

    def render(self):
        pass  # 不需要可视化

    def close(self):
        pass
    
class CementKilnEnvV2_beifen(gym.Env):
    def __init__(self, energy_model, quality_model,data,num_states,num_actions,reward_dim, window_size=60, use_real_data=True):
        super(CementKilnEnvV2, self).__init__()

        # 参数
        self.energy_model = energy_model
        self.quality_model = quality_model
        self.dataset = data  # 真实生产数据, shape = [total_steps, 16]
        self.window_size = window_size
        self.use_real_data = use_real_data  # 是否使用真实数据更新state
        self.num_actions = num_actions
        self.num_states = num_states
        self.seed_value = None
        self.reward_dim = reward_dim
        self.max_steps = None  # 最大步数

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
        self.start_idx = np.random.randint(0, self.dataset.shape[0] - self.window_size - 1)
        self.current_step_idx = self.start_idx + self.window_size  # 第一个可控step
        self.max_steps = min(len(self.dataset)-self.current_step_idx, 60)

        # 初始化窗口buffer
        self.window_buffer = self.dataset[self.start_idx:self.start_idx + self.window_size, :]  # shape=[60,16]

        # 当前state
        self.state = self.dataset[self.current_step_idx, :self.num_states]  # 前10列是state

        return self.state, {}

    def step(self, action):
        action = np.clip(action, 0.0, 1.0)

        # 拼接 state + action
        current_input = np.concatenate([self.state, action], axis=-1)  # shape=[16,]

        # 更新滑动窗口
        self.window_buffer = np.vstack([self.window_buffer[1:], current_input])  # shape=[60,16]

        # 准备输入tensor
        input_tensor = torch.tensor(self.window_buffer, dtype=torch.float32).unsqueeze(0)  # shape=[1,60,16]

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
            if self.current_step_idx >= len(self.dataset) - 1:
                terminated = True
            else:
                terminated = False
                self.state = self.dataset[self.current_step_idx, :self.num_states]  # 下一步state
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
    
    
    
class CementKilnEnvV2(gym.Env):
    def __init__(self, energy_model, quality_model, data, num_states, num_actions, reward_dim, window_size=60, use_real_data=True):
        super(CementKilnEnvV2, self).__init__()

        # 参数
        self.energy_model = energy_model
        self.quality_model = quality_model
        self.datasets = data  # 真实生产数据, shape = [total_steps, 16]
        # print("self.datasets.shape: ", self.datasets.shape)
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

        self.fCaO_max = 1.99
        self.fCaO_min = 0.29
        self.fCaO_standard = 1.3
        self.coal_standard = 80
        self.fCaO_standard_scaled = (self.fCaO_standard - self.fCaO_min) / (self.fCaO_max - self.fCaO_min)
        # self.fCaO_standard = 1.3
        
        

        # num_samples, time_window, feature_dim = self.datasets.shape
        # self.datasets = self.datasets.reshape(-1, feature_dim)
        # 使用sklearn将datasets归一化
        self.scaler = MinMaxScaler()
        datasets_scaled = self.scaler.fit_transform(self.datasets)
        self.datasets = pd.DataFrame(datasets_scaled, columns=self.datasets.columns, index=self.datasets.index)
        
        self.scaler_energy = MinMaxScaler()
        self.scaler_quality = MinMaxScaler()
        self.scaler_quality_fCaO_standard = MinMaxScaler()
        self.scaler_energy_coal_standard = MinMaxScaler()
        self.scalered_energy = self.scaler_energy.fit_transform(data['吨熟料实物煤耗'].values.reshape(-1, 1))
        self.scalered_quality = self.scaler_quality.fit_transform(data['f_cao'].values.reshape(-1, 1))
        self.scalered_quality_fCaO_standard = self.scaler_quality_fCaO_standard.fit_transform(np.abs(data['f_cao'] - self.fCaO_standard).values.reshape(-1, 1))
        self.scalered_energy_coal_standard = self.scaler_energy_coal_standard.fit_transform(np.abs(data['吨熟料实物煤耗'] - self.coal_standard).values.reshape(-1, 1))
        

        # 动作空间：10个动作，归一化在[0,1]
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(self.num_actions,), dtype=np.float32)

        # 状态空间：10个状态，归一化在[0,1]   self.window_size
        # self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(self.num_states,), dtype=np.float32)
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(self.window_size, self.num_states), dtype=np.float32)

        # 初始化奖励队列
        self.reward_energy_queue = deque(maxlen=5)
        self.reward_quality_queue = deque(maxlen=5)
        # 设定阈值
        self.reward_energy_threshold = -0.55
        self.reward_quality_threshold = -0.55

        # 初始化buffer
        self.reset()

    def reset(self, seed=None, **kwargs):
        if seed is not None:
            np.random.seed(seed)
            
        while True:
            new_idx = np.random.randint(0, self.datasets.shape[0] - self.window_size - 1)
            if not hasattr(self, 'last_idx') or new_idx != self.last_idx:
                break
            
        self.start_idx = new_idx
        self.last_idx = new_idx
        
        # # 从数据中随机取一个起点（避免都从同一个地方训练）
        # self.start_idx = np.random.randint(0, self.datasets.shape[0] - self.window_size - 1)
        self.current_step_idx = self.start_idx + self.window_size  # 第一个可控step,self.current_step_idx最大值是len(self.dataset)-1,最小是self.window_size+1
        # self.max_steps = min(len(self.datasets)-self.current_step_idx, self.window_size)   # len(self.datasets)-self.current_step_idx最小是1,最大是len(self.datasets)-self.window_size
        self.max_steps = 200
        # print("max_steps:", self.max_steps)

        # 初始化窗口buffer
        # self.window_buffer = self.dataset[self.start_idx:self.start_idx + self.window_size]  # shape=[60,16]
        self.window_buffer = self.datasets.iloc[self.start_idx:self.current_step_idx]  # shape=[60,16]     self.dataset.iloc[self.start_idx:self.start_idx + self.window_size]

        # 当前state
        # self.state = self.dataset[self.current_step_idx, :self.num_states]  # 前10列是state
        self.state = self.datasets.iloc[self.current_step_idx][:self.num_states]
        self.current_step = 0

        self.reward_energy_queue.clear()
        self.reward_quality_queue.clear()

        return self.window_buffer, {}

    def step(self, action):
        """
        全部决策，状态即动作
        truncated(截断）: 系统已经接近目标，提前完成或者达到max_step
        terminated(终止): 系统远离目标，提前终止
        """
        
        self.current_step += 1
        truncated = False
        terminated = False

        '''
        约束：
            1.动作范围约束到上一个窗口的最大最小值之间
            2.动作不宜调整过大，限制到上一个窗口的平均值上下10%以内，目的是延长self.current_step，使系统缓慢稳定地逼近目标
        '''
        # 约束1
        min_bounds = np.min(self.window_buffer, axis=0)[:self.num_actions]
        max_bounds = np.max(self.window_buffer, axis=0)[:self.num_actions]
        action = min_bounds + (action + 1) / 2 * (max_bounds - min_bounds)   # [-1,1] -> [0,1] -> [min, max]
        action = np.clip(action, min_bounds, max_bounds)
        
        # # 约束2
        # action_mean = np.mean(self.window_buffer, axis=0)[:self.num_actions]
        # action_up = action_mean * 1.2
        # action_down = action_mean * 0.8
        
        # # 根据约束1和约束2调整动作
        # action_min = np.maximum(min_bounds, action_down)
        # action_max = np.minimum(max_bounds, action_up)
        # action = np.clip(action, action_min, action_max)

        
        
        
        # action = np.clip(action, 0.0, 1.0)
        self.state = action

        # 更新滑动窗口,将新的状态加入滑动窗口的最后一行
        self.window_buffer = np.vstack([self.window_buffer[1:], self.state])  # shape=[60,16]

        # 准备输入tensor
        input_tensor = torch.tensor(self.window_buffer, dtype=torch.float32).unsqueeze(0)  # shape=[1,60,16]

        # 模型预测
        with torch.no_grad():
            # predicted_energy = self.energy_model(input_tensor).cpu().numpy().squeeze(0)  # 标量或一维数组
            # predicted_quality = self.quality_model(input_tensor).cpu().numpy().squeeze(0)
            predicted_energy = self.energy_model(input_tensor).cpu().numpy()[0:1,1:2]
            predicted_quality = self.quality_model(input_tensor).cpu().numpy()[0:1,0:1]
        
        # # 使用self.scaler_energy和self.scaler_quality反归一化
        predicted_energy = self.scaler_energy.inverse_transform(predicted_energy)
        predicted_quality = self.scaler_quality.inverse_transform(predicted_quality)

        # if np.abs(predicted_energy - self.coal_standard) < 5 or np.abs(predicted_quality - self.fCaO_standard) < 0.1:
        #     truncated = True
        # elif np.abs(predicted_energy - self.coal_standard) > 10 or np.abs(predicted_quality - self.fCaO_standard) > 0.5:
        #     terminated = True
        # elif self.current_step >= self.max_steps:
        #     truncated = True
        # if self.current_step % 10 == 0:
        #     print("predicted_energy: ", predicted_energy)
        #     print("predicted_quality: ", predicted_quality)
            
        if 0 < (predicted_energy - self.coal_standard) < 5 and np.abs(predicted_quality - self.fCaO_standard) < 0.05:
            truncated = True
        elif self.current_step >= self.max_steps:
            truncated = True
        # elif (predicted_energy - self.coal_standard) < 0 or np.abs(predicted_quality - self.fCaO_standard) > 0.2:
        #     terminated = True
            
        # if terminated or truncated:
        #     print(f"此轮交互次数: {self.current_step}   predicted_energy: {predicted_energy}   predicted_quality: {predicted_quality}")


        # 取绝对值
        predicted_energy = np.abs(predicted_energy - self.coal_standard)
        predicted_quality = np.abs(predicted_quality - self.fCaO_standard)
        # print("predicted_energy: ", predicted_energy)
        # print("predicted_quality: ", predicted_quality)
        
        # 使用self.scalered_quality_fCaO_standard归一化
        predicted_energy = self.scaler_energy_coal_standard.transform(predicted_energy.reshape(-1, 1))
        predicted_quality = self.scaler_quality_fCaO_standard.transform(predicted_quality.reshape(-1, 1))

        # reward_energy = -predicted_energy
        # reward_quality = -predicted_quality
        reward_energy = predicted_energy
        reward_quality = predicted_quality
        # reward_quality = -(predicted_quality - self.fCaO_standard)


        reward = np.array([reward_energy, reward_quality], dtype=np.float32).reshape(-1)

        # 记录奖励
        self.reward_quality_queue.append(reward_quality)
        self.reward_energy_queue.append(reward_energy)
        


        # 若 reward 某一维达到失败阈值 → 自然终止
        # if len(self.reward_quality_queue) == 5 and len(self.reward_energy_queue) == 5:
        #     if all(r < self.reward_quality_threshold for r in self.reward_quality_queue) and all(r < self.reward_energy_threshold for r in self.reward_energy_queue):
        #         terminated = True      
        
        # if np.min(reward) < -0.4:
        #     terminated = True
        # elif np.max(reward) > -0.05:
        #     truncated = True
        # elif self.current_step >= self.max_steps:
        #     truncated = True
            
        # # 计算self.reward_quality_queue和self.reward_energy_queue的均值
        # reward_quality_mean = np.mean(np.array(self.reward_quality_queue,dtype=np.float32))
        # reward_energy_mean = np.mean(np.array(self.reward_energy_queue,dtype=np.float32))
        # if min(reward_quality_mean, reward_energy_mean) < -0.4:
        #     terminated = True
        # elif max(reward_quality_mean, reward_energy_mean) > -0.01:
        #     truncated = True
        # elif self.current_step >= self.max_steps:
        #     truncated = True

        # if self.current_step >= self.max_steps:
        #     truncated = True

        return self.window_buffer, reward, terminated, truncated, {}

    def step0(self, action):
        """
        全部决策，状态即动作
        truncated(截断）: 系统已经接近目标，提前完成或者达到max_step
        terminated(终止): 系统远离目标，提前终止
        
        约束：
            1.动作范围约束到上一个窗口的最大最小值之间
            2.动作不宜调整过大，限制到上一个窗口的平均值上下10%以内，目的是延长self.current_step，使系统缓慢稳定地逼近目标
        """
        
        self.current_step += 1
        truncated = False
        terminated = False

        # 约束1
        min_bounds = np.min(self.window_buffer, axis=0)[:self.num_actions]
        max_bounds = np.max(self.window_buffer, axis=0)[:self.num_actions]
        action = min_bounds + (action + 1) / 2 * (max_bounds - min_bounds)   # [-1,1] -> [0,1] -> [min, max]
        action = np.clip(action, min_bounds, max_bounds)
        
        # # 约束2
        # action_mean = np.mean(self.window_buffer, axis=0)[:self.num_actions]
        # action_up = action_mean * 1.2
        # action_down = action_mean * 0.8
        
        # # 根据约束1和约束2调整动作
        # action_min = np.maximum(min_bounds, action_down)
        # action_max = np.minimum(max_bounds, action_up)
        # action = np.clip(action, action_min, action_max)

        self.state = action

        # 更新滑动窗口,将新的状态加入滑动窗口的最后一行
        self.window_buffer = np.vstack([self.window_buffer[1:], self.state])  # shape=[60,16]

        # 准备输入tensor
        input_tensor = torch.tensor(self.window_buffer, dtype=torch.float32).unsqueeze(0)  # shape=[1,60,16]

        # 模型预测
        with torch.no_grad():
            # predicted_energy = self.energy_model(input_tensor).cpu().numpy().squeeze(0)  # 标量或一维数组
            # predicted_quality = self.quality_model(input_tensor).cpu().numpy().squeeze(0)
            predicted_energy = self.energy_model(input_tensor).cpu().numpy()[0:1,1:2]
            predicted_quality = self.quality_model(input_tensor).cpu().numpy()[0:1,0:1]
        
        # # 使用self.scaler_energy和self.scaler_quality反归一化
        predicted_energy = self.scaler_energy.inverse_transform(predicted_energy)
        predicted_quality = self.scaler_quality.inverse_transform(predicted_quality)

            
        if 0 < (predicted_energy - self.coal_standard) < 5 and np.abs(predicted_quality - self.fCaO_standard) < 0.05:
            truncated = True
        elif self.current_step >= self.max_steps:
            truncated = True
    

        # 取绝对值
        predicted_energy = np.abs(predicted_energy - self.coal_standard)
        predicted_quality = np.abs(predicted_quality - self.fCaO_standard)
        # print("predicted_energy: ", predicted_energy)
        # print("predicted_quality: ", predicted_quality)
        
        # 使用self.scalered_quality_fCaO_standard归一化
        predicted_energy = self.scaler_energy_coal_standard.transform(predicted_energy.reshape(-1, 1))
        predicted_quality = self.scaler_quality_fCaO_standard.transform(predicted_quality.reshape(-1, 1))

        # reward_energy = -predicted_energy
        # reward_quality = -predicted_quality
        reward_energy = predicted_energy
        reward_quality = predicted_quality
        # reward_quality = -(predicted_quality - self.fCaO_standard)


        reward = np.array([reward_energy, reward_quality], dtype=np.float32).reshape(-1)

        # 记录奖励
        self.reward_quality_queue.append(reward_quality)
        self.reward_energy_queue.append(reward_energy)

        return self.window_buffer, reward, terminated, truncated, {}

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
 

# # 加载npz文件
# class CementKilnEnvV2(gym.Env):
#     def __init__(self, energy_model, quality_model, data, num_states, num_actions, reward_dim, window_size=60, use_real_data=True):
#         super(CementKilnEnvV2, self).__init__()
#         columns = ['烟室NOX反馈', '一级筒O2反馈', '一级筒CO反馈', '四级筒下料温度', '四级筒下料温度左',
#        '分解炉出口温度2', '窑尾温度', '窑电流平均值', '二次风温平均值', '喂料量反馈', '吨熟料实物煤耗', '窑系统单位电耗']

#         # 参数
#         self.energy_model = energy_model
#         self.quality_model = quality_model
#         # self.datasets = data  # 真实生产数据, shape = [total_steps, 16]
#         self.datasets,fCaO = load_data_npz('111')
#         self.window_size = window_size
#         self.use_real_data = use_real_data  # 是否使用真实数据更新state
#         self.num_actions = num_actions
#         self.num_states = num_states
#         self.seed_value = None
#         self.reward_dim = reward_dim
#         self.max_steps = None  # 最大步数

#         # 将self.dataset归一化
#         # fCaO_max = self.datasets['f_cao'].max()
#         # fCaO_min = self.datasets['f_cao'].min()
#         fCaO_max = 1.99
#         fCaO_min = 0.29
#         fCaO_standard = 1.3
#         self.fCaO_standard_scaled = (fCaO_standard - fCaO_min) / (fCaO_max - fCaO_min)

#         num_samples, time_window, feature_dim = self.datasets.shape
#         self.datasets = self.datasets.reshape(-1, feature_dim)
#         self.datasets_with_columns = pd.DataFrame(self.datasets, columns=columns)
#         # 使用sklearn将datasets归一化
#         self.scaler = MinMaxScaler()
#         datasets_scaled = self.scaler.fit_transform(self.datasets)
#         # self.datasets = pd.DataFrame(datasets_scaled, columns=self.datasets.columns, index=self.datasets.index)
#         self.datasets = datasets_scaled.reshape(num_samples, time_window, feature_dim)
        
#         self.scaler_energy = MinMaxScaler()
#         self.scaler_quality = MinMaxScaler()
#         self.scalered_energy = self.scaler_energy.fit_transform(self.datasets_with_columns['吨熟料实物煤耗'].values.reshape(-1, 1))
#         self.scalered_quality = self.scaler_quality.fit_transform(fCaO.reshape(-1, 1))

        

#         # 动作空间：10个动作，归一化在[0,1]
#         self.action_space = spaces.Box(low=0.0, high=1.0, shape=(self.num_actions,), dtype=np.float32)

#         # 状态空间：10个状态，归一化在[0,1]   self.window_size
#         # self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(self.num_states,), dtype=np.float32)
#         self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(self.window_size, self.num_states), dtype=np.float32)

#         # 初始化奖励队列
#         self.reward_energy_queue = deque(maxlen=5)
#         self.reward_quality_queue = deque(maxlen=5)
#         # 设定阈值
#         self.reward_energy_threshold = -0.5
#         self.reward_quality_threshold = -0.08

#         # 初始化buffer
#         self.reset()

#     def reset(self, seed=None, **kwargs):
#         if seed is not None:
#             np.random.seed(seed)
            
#         while True:
#             new_idx = np.random.randint(0, self.datasets.shape[0])
#             if not hasattr(self, 'last_idx') or new_idx != self.last_idx:
#                 break
            
#         self.start_idx = new_idx
#         self.last_idx = new_idx
        
#         # # 从数据中随机取一个起点（避免都从同一个地方训练）
#         # self.start_idx = np.random.randint(0, self.datasets.shape[0] - self.window_size - 1)
#         self.current_step_idx = (self.start_idx + 1) * self.window_size  # 第一个可控step,self.current_step_idx最大值是len(self.dataset)-1,最小是self.window_size+1
#         self.max_steps = min(self.datasets.shape[0] * self.window_size - self.current_step_idx, self.window_size)   # len(self.datasets)-self.current_step_idx最小是1,最大是len(self.datasets)-self.window_size
#         # print("max_steps:", self.max_steps)

#         # 初始化窗口buffer
#         self.window_buffer = self.datasets[self.start_idx]  # shape=[60,16]     
        
#         # 当前state
#         self.state = self.window_buffer[-1:,:]
#         self.current_step=0

#         self.reward_energy_queue.clear()
#         self.reward_quality_queue.clear()

#         return self.state, {}

#     def step(self, action):
#         """
#         全部决策，状态即动作
#         truncated(截断）: 连续n步奖励均大于阈值，提前终止
#         terminated(终止): 是否达到dataset的最后一行或者是否达到self.max_steps
#         """
#         action = np.clip(action, 0.0, 1.0)
#         self.state = action

#         # 更新滑动窗口,将新的状态加入滑动窗口的最后一行
#         self.window_buffer = np.vstack([self.window_buffer[1:], self.state])  # shape=[60,16]

#         # 准备输入tensor
#         input_tensor = torch.tensor(self.window_buffer, dtype=torch.float64).unsqueeze(0).to("cpu") # shape=[1,60,16]


#         # 模型预测
#         with torch.no_grad():
#             predicted_energy = self.energy_model(input_tensor).cpu().numpy().squeeze(0)  # 标量或一维数组
#             predicted_quality = self.quality_model(input_tensor).cpu().numpy().squeeze(0)
        
#         # # 反归一化
#         # predicted_energy = self.denormalize_energy(predicted_energy)
#         # predicted_quality = self.denormalize_quality(predicted_quality)

#         reward_energy = -predicted_energy
#         reward_quality = -np.abs(predicted_quality - self.fCaO_standard_scaled)

#         reward = np.array([reward_energy, reward_quality], dtype=np.float32).reshape(-1)

#         # 记录奖励
#         self.reward_quality_queue.append(reward_quality)
#         self.reward_energy_queue.append(reward_energy)
        
#         self.current_step += 1
#         truncated = False
#         terminated = False

#         if self.current_step >= self.max_steps or self.current_step_idx >= self.datasets.shape[0]*self.window_size - 1:
#             terminated = True

#         # # if self.use_real_data:
#         # if self.current_step_idx >= self.datasets.shape[0]*self.window_size - 1:
#         #     terminated = True
#         # else:
#         #     terminated = False
#         #     # self.state = self.datasets.iloc[self.current_step_idx][:self.num_states]

#         # 连续n步奖励都大于阈值
#         if len(self.reward_quality_queue) == 5 and len(self.reward_energy_queue) == 5:
#             if all(r > self.reward_quality_threshold for r in self.reward_quality_queue) and all(r > self.reward_energy_threshold for r in self.reward_energy_queue):
#                 truncated = True
#             else:
#                 truncated = False


#         return self.window_buffer, reward, terminated, truncated, {}


#     def render(self, mode='human'):
#         pass

#     def close(self):
#         pass
 
    
def load_data(file_name: str, data_path: str = '/mnt/data/zxz/datasets'):
    # 判断data_path是否存在
    system = platform.system()
    if system == "Windows":
        data_path = f'datasets'  # 实验结果保存路径
    # 1. 解析 file_name
    data_name = file_name.split('_')[0]
    data_path = os.path.join(data_path, f'{data_name}')
    data = pd.read_csv(os.path.join(data_path, 'data.csv'))
    # 删除DateTime列，获取前60行
    data = data.drop(columns=['DateTime'])
    data = data.iloc[:6000, :]
    
    # data = torch.tensor(data.values, dtype=torch.float32)
    
    return data

def load_data_npz(file_name: str, data_path: str = '/mnt/data/zxz/train_data/二线窑fcao样本alter/data.npz'):
    data = np.load(data_path)
    x = data['x']
    y = data['y']
    
    return x, y

# def load_model(file_name: str, base_checkpoint_path: str = 'checkpoint', 
#                model_folder: str = 'models/predict_model', config_path: str = 'algo_config/algo_parameter.csv'):
#     # 1. 解析 file_name
#     parts = file_name.split('_')
#     data_name = parts[0]
#     algo_name = parts[-1]

#     # 2. 加载 checkpoint
#     checkpoint_path = os.path.join(base_checkpoint_path, f'{data_name}_{file_name}/checkpoint.pth')
#     if not os.path.exists(checkpoint_path):
#         raise FileNotFoundError(f"未找到 checkpoint 文件: {checkpoint_path}")
#     checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)

#     # 3. 加载模型类
#     model_file = os.path.join(model_folder, f'{algo_name}.py')
#     if not os.path.exists(model_file):
#         raise FileNotFoundError(f"未找到模型文件: {model_file}")
    
#     spec = importlib.util.spec_from_file_location(algo_name, model_file)
#     module = importlib.util.module_from_spec(spec)
#     spec.loader.exec_module(module)
#     model_class = getattr(module, algo_name)

#     # 4. 读取 config 配置文件
#     config = pd.read_csv(config_path)
#     if file_name not in config['project_name'].values:
#         raise ValueError(f"配置文件中找不到项目: {file_name}")
    
#     param_str = config.loc[config['project_name'] == file_name, 'parameter'].values[0]
#     param_str = re.sub(r'(?<!\")(\b[a-zA-Z_]+\b)(?=\s*:)', r'"\1"', param_str)
#     # 处理 value
#     def repl_value(match):
#         value = match.group(1)
#         # 如果是数字（整数或者小数），保持原样
#         if re.fullmatch(r'[-+]?\d+(\.\d+)?', value):
#             return f':{value}'
#         else:
#             # 不是纯数字，则加引号
#             return f':"{value}"'
    
#     param_str = re.sub(r':\s*([^,]+)', repl_value, param_str)
#     # 加上大括号
#     param_str = '{' + param_str + '}'
#     # 参数一般是字典格式的字符串，安全起见用ast.literal_eval解析
#     import ast
#     model_params = ast.literal_eval(param_str)

#     # 5. 实例化 model
#     model = model_class(model_params)
    
#     # 6. 加载权重
#     if 'model_state_dict' in checkpoint:
#         model.load_state_dict(checkpoint['model_state_dict'])
#     else:
#         model.load_state_dict(checkpoint)

#     model.eval()  # 设置为评估模式
#     # print(model)
#     return model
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
    if torch.cuda.is_available():
        checkpoint = torch.load(file_path,weights_only=True)
    else:
        checkpoint = torch.load(file_path, weights_only=True, map_location=torch.device('cpu'))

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
    
