import IPython
import numpy as np
import torch
from typing import Optional
from gym import Env
import gym
import gymnasium
from MORL_stablebaselines3.envs.utils import Array
import math
# from MORL_stablebaselines3.morl.utility_function_torch import Utility_Function
import sys
from stable_baselines3.common.vec_env import VecEnv, VecEnvWrapper
import ipdb

class ObsInfoWrapper(gym.Wrapper):
    def __init__(
            self,
            env, 
            reward_dim, 
            reward_dim_indices
    ):
        super().__init__(env)

        self.cur_timesteps = 0
        self.reward_dim = reward_dim
        self.reward_dim_indices = reward_dim_indices
        # self.actual_reward_dim = self.env.reward_dim
        self.actual_reward_dim = self.reward_dim
        self.zt = np.zeros(self.actual_reward_dim)
        if isinstance(self.action_space, gymnasium.spaces.Box):
            self.action_space = gym.spaces.Box(low=self.action_space.low, high=self.action_space.high,
                                           shape=self.action_space.shape, dtype=self.action_space.dtype)
        elif isinstance(self.action_space, gymnasium.spaces.Discrete):
            self.action_space = gym.spaces.Discrete(self.action_space.n)
        if isinstance(self.observation_space, gymnasium.spaces.Box):
            self.obs_high = np.array(self.observation_space.high, dtype=np.float32)
            self.obs_low = np.array(self.observation_space.low, dtype=np.float32)
            self.observation_space = gym.spaces.Box(low=self.observation_space.low, high=self.observation_space.high,
                                                   shape=self.observation_space.shape,
                                                   dtype=self.observation_space.dtype)
        elif isinstance(self.observation_space, gymnasium.spaces.Discrete):
            # self.observation_space = gym.spaces.Discrete(self.observation_space.n + 2)
            self.observation_space = gym.spaces.Discrete(self.observation_space.n)

        self.episode_actions = []
        self.episode_next_obs = []
        self.max_steps = env.env.max_steps

    def reset(self) -> np.ndarray:
        """Resets the environment."""
        obs, info = super().reset()
        self.zt = np.zeros(self.actual_reward_dim)
        self.cur_timesteps = 0
        return obs

    def _augment_state(self, state: np.ndarray, returns: np.ndarray):
        """Augmenting the state with the safety state, if needed"""
        augmented_state = np.hstack([state, returns])
        return augmented_state

    def step(self, action):
        """ Step through the environment. """
        next_obs, reward, terminated, truncated, info = super().step(action)
        done = terminated or truncated

        zt_next = self.zt + reward
        info['true_reward'] = reward
        info['zt'] = zt_next

        # 收集每一步的 action 和 next_obs
        self.episode_actions.append(action)
        self.episode_next_obs.append(next_obs)

        self.cur_timesteps += 1
        self.zt = zt_next
        if hasattr(self.env, "_max_episode_steps") and self.cur_timesteps >= self.env._max_episode_steps:
            done = True
            info['max_steps_reached'] = True
        # if done:
        #     ep_rew = self.zt
        #     ep_len = self.cur_timesteps
        #     ep_info = {"r": ep_rew, "l": ep_len, "a":np.array(self.episode_actions), "n_s":np.array(self.episode_next_obs)}
        #     info["episode"] = ep_info

        #     # 重置记录
        #     self.episode_actions.clear()
        #     self.episode_next_obs.clear()
        
        # 修改版
        if done:
            info['muti_reward'] = self.zt
            info['episode_actions'] = np.array(self.episode_actions)
            info['episode_next_obs'] = np.array(self.episode_next_obs)
            info['episode_length'] = self.cur_timesteps
            info['episode_zt_final'] = self.zt

            # 重置记录
            self.episode_actions.clear()
            self.episode_next_obs.clear()

        # augmented_state = self._augment_state(next_obs, self.zt)
        return next_obs, reward[self.reward_dim_indices], done, info

class MultiEnv_UtilityFunction(VecEnvWrapper):
    def __init__(
            self,
            venv: VecEnv,    # VecEnv： Vectorized Environment 向量环境，多环境并行训练
            utility_function,
            discount_factor=0.99,
            reward_dim=2,
            augment_state=False,
            **kwargs
    ):
        # 初始化父类VecEnv
        super().__init__(venv)
        # 获取环境数量
        self.num_envs = venv.num_envs
        # 获取效用函数
        self.utility_function = utility_function
        # 获取奖励维度
        self.reward_dim = reward_dim
        # 获取是否增强状态
        self.augment_state = augment_state

        # 初始化zt为全零矩阵
        self.zt = np.zeros([self.num_envs, self.reward_dim])
        # 设置折扣因子
        self.gamma = discount_factor  # same to gamma for RL
        # 获取动作空间
        self.action_space = venv.action_space
        
        # 如果增强状态
        if self.augment_state:
            # 获取观测空间
            low = np.hstack([venv.observation_space.low, np.full((self.reward_dim, ), -np.inf)])
            high = np.hstack([venv.observation_space.high, np.full((self.reward_dim, ), np.inf)])
            
            # 设置增强后的观测空间
            self.observation_space = gym.spaces.Box(low=low, high=high,
                                                    shape=low.shape,
                                                    dtype=venv.observation_space.dtype)
            # 获取效用函数的最小值
            self.min_val = self.utility_function.min_val[np.newaxis, :]
            # 获取效用函数的最大值
            self.max_val = self.utility_function.max_val[np.newaxis, :]
        else:
            # 否则，设置观测空间为原始观测空间
            self.observation_space = venv.observation_space
        
            
    # 定义一个名为step_wait的方法
    def step_wait(self):
        # 返回self.venv.step_wait()的值
        return self.venv.step_wait()

    def update_utility_function(self, func):
        self.utility_function = func
        self.utility_function.eval()

    def reset(self) -> np.ndarray:
        """Resets the environment."""
        # 重置环境
        obs = self.venv.reset()
        # 初始化zt为全零数组
        self.zt = np.zeros([self.num_envs, self.reward_dim])
        # 初始化total_reward为全零数组
        self.total_reward = np.zeros([self.num_envs])
        # 如果需要增强状态
        if self.augment_state:
            # 将zt归一化
            normalized_return = (self.zt - self.min_val) / (self.max_val - self.min_val)
            # 增强状态
            obs = self._augment_state(obs, normalized_return)
        # 返回增强后的状态
        return obs

    def _augment_state(self, state: np.ndarray, returns: np.ndarray):
        """Augmenting the state with the safety state, if needed"""
        augmented_state = np.hstack([state, returns])
        return augmented_state

    def step(self, action):
        # ipdb.set_trace()
        """ Step through the environment. """
        # 调用父类的step方法，获取下一步的观察值、奖励、是否完成、信息
        next_obs, reward, done, info = super().step(action)

        # 计算下一步的zt值
        zt_next = self.zt + reward
        # 计算新奖励
        with torch.no_grad():
            new_reward = (-self.utility_function(zt_next) - (-self.utility_function(self.zt))) * 100
            # print(f"new_reward: {new_reward}")
            # 根据ep_len占据的环境max_steps的比例，增加一个"生存奖励"，以鼓励生存
            # 由于new_reward是负的，所以生存奖励按照比例增加。
            new_reward = new_reward * (1 - self.venv.envs[0].cur_timesteps / self.venv.envs[0].max_steps)
        # 累加总奖励
        self.total_reward += new_reward
        # 更新zt值
        self.zt = zt_next
        # 如果有完成的，则更新zt和总奖励
        if done.any():
            # ==================== 升级版修改 ====================
            for i, env_done in enumerate(done):
                if env_done:
                    # 对于每个结束的环境, info[i] 是其专属的info字典
                    ep_rew = self.total_reward[i] # 1. 使用new_reward的累积和作为最终奖励
                    
                    
                    # 2. 从内层传递的info中获取其他信息
                    ep_muti_reward = info[i].get('muti_reward')
                    ep_len = info[i].get('episode_length')
                    ep_actions = info[i].get('episode_actions', np.array([]))
                    ep_next_obs = info[i].get('episode_next_obs', np.array([]))
                    
                    # 当回合结束，根据ep_len占据的环境max_steps的比例，增加一个生存奖励，以鼓励生存
                    # 由于new_reward是负的，所以生存奖励按照比例增加
                    new_reward = new_reward * (1 -  ep_len / 200)
                    # print(f"回合结束增加生存奖励new_reward: {new_reward}")
                    
                    # print(f"ep_rew: {ep_rew}  ep_len: {ep_len}  ep_rew_mean: {ep_rew / ep_len}")
                    
                    # 3. 在这里组装最终的、完整的日志包   
                    ep_info = {
                        "r": ep_rew, 
                        "l": ep_len, 
                        "a": ep_actions, 
                        "n_s": ep_next_obs,
                        "m_r": ep_muti_reward                                         
                    }
                    info[i]["episode"] = ep_info
            # ====================================================
            
            
            if self.augment_state:
                # 归一化奖励
                normalized_return = (self.zt - self.min_val) / (self.max_val - self.min_val)
                # 将归一化奖励添加到info中
                for index, info_env in enumerate(info):
                    if 'terminal_observation' in info_env:
                        assert done[index]
                        info_env['terminal_observation'] = np.concatenate([info_env['terminal_observation'], normalized_return[index]], 0)
            
            # 将完成的奖励置为0
            self.total_reward[done] = 0.0
            # 将完成的zt置为0
            self.zt[done] = 0.0
        # Augment state with reward gained
        if self.augment_state:
            normalized_return = (self.zt - self.min_val) / (self.max_val - self.min_val)
            next_obs = self._augment_state(next_obs, normalized_return)

        return next_obs, new_reward, done, info


    def step修改成单个step的效用值(self, action):
        # ipdb.set_trace()
        """ Step through the environment. """
        # 调用父类的step方法，获取下一步的观察值、奖励、是否完成、信息
        next_obs, reward, done, info = super().step(action)

        # 使用效用函数直接评估当前步的 reward，得到标量奖励
        with torch.no_grad():
            # scalar_reward_for_step = self.utility_function(torch.as_tensor(reward).float().to(self.utility_function.device)) # 假设 utility_function 需要 tensor
            scalar_reward_for_step = self.utility_function(reward) # 直接传递 numpy 数组 reward，utility_function 内部应能处理

        # self.zt 仍然可以按原方式累积，用于日志记录或可选的状态增强
        zt_next = self.zt + reward
        self.zt = zt_next

        # 累积新的标量奖励
        self.total_reward += scalar_reward_for_step # 注意：self.total_reward 现在累积的是 scalar_reward_for_step

        # 处理 episode 结束
        if done.any():
            # 如果开启状态增强，并且需要在 terminal_observation 中加入 zt
            if self.augment_state:
                # 归一化 zt (或者 zt_next，取决于您想在最终观测中包含哪个)
                # 注意：这里的 self.min_val 和 self.max_val 应该对应 zt 的范围，如果 zt 仍用于增强
                normalized_zt_for_augmentation = (self.zt - self.utility_function.min_val_orig_zt) / (self.utility_function.max_val_orig_zt - self.utility_function.min_val_orig_zt) # 假设有专门为zt增强用的min/max_val
                for index, info_env in enumerate(info):
                    if 'terminal_observation' in info_env and done[index]:
                        # 将归一化的 zt（或原始zt）附加到最终观测上
                        info_env['terminal_observation'] = np.concatenate([info_env['terminal_observation'], normalized_zt_for_augmentation[index]], axis=-1) # 假设观测是一维的

            # 重置已完成环境的累积标量奖励和累积原始多维奖励zt
            self.total_reward[done] = 0.0
            self.zt[done] = 0.0
        # 如果开启状态增强（用 zt 增强）
        if self.augment_state:
            # 这里的 self.min_val 和 self.max_val 也应对应 zt 的范围
            normalized_zt_for_augmentation = (self.zt - self.utility_function.min_val_orig_zt) / (self.utility_function.max_val_orig_zt - self.utility_function.min_val_orig_zt)
            next_obs = self._augment_state(next_obs, normalized_zt_for_augmentation)

        # 返回的是基于单步原始奖励计算出的标量效用值
        return next_obs, scalar_reward_for_step, done, info



if __name__ == "__main__":
    pass