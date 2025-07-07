# main_policy改.py 的开头
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'env'))

# import CementKilnEnv  # 确保注册逻辑被执行

from functools import partial
import logging
import gym
import numpy as np

import matplotlib
import stable_baselines3
matplotlib.rcParams.update({'font.size': 22})

from stable_baselines3 import *
from stable_baselines3 import TD3, PPO, SAC, A2C, DQN
from stable_baselines3.common.vec_env import SubprocVecEnv
from utils import DummyVecEnv
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.utils import set_random_seed
import matplotlib.pyplot as plt
import mo_gymnasium
import gymnasium
from gym.envs.classic_control.continuous_mountain_car import Continuous_MountainCarEnv
import math
from os import path
from typing import Callable, List, Dict, Tuple
import torch
from gym import spaces
from gym.utils import seeding
import time
import argparse
from datetime import date
import glob

from stable_baselines3.common.vec_env.vec_normalize import VecNormalize

from mo_gymnasium.envs.breakable_bottles.breakable_bottles import BreakableBottles
from mo_gymnasium.envs.deep_sea_treasure.deep_sea_treasure import DeepSeaTreasure
from mo_gymnasium.envs.fishwood.fishwood import FishWood
from mo_gymnasium.envs.four_room.four_room import FourRoom
from mo_gymnasium.envs.fruit_tree.fruit_tree import FruitTreeEnv
from mo_gymnasium.envs.highway.highway import MOHighwayEnv
from mo_gymnasium.envs.lunar_lander.lunar_lander import MOLunarLander
from mo_gymnasium.envs.mario.mario import MOSuperMarioBros
from mo_gymnasium.envs.mujoco.half_cheetah_v4 import MOHalfCheehtahEnv
from mo_gymnasium.envs.mujoco.hopper_v4 import MOHopperEnv
from mo_gymnasium.envs.mujoco.reacher_v4 import MOReacherEnv
# from mo_gymnasium.envs.reacher.reacher import ReacherBulletEnv
from mo_gymnasium.envs.minecart.minecart import Minecart
from mo_gymnasium.envs.resource_gathering.resource_gathering import ResourceGathering
from mo_gymnasium.envs.water_reservoir.dam_env import DamEnv
from mo_gymnasium.envs.continuous_mountain_car.continuous_mountain_car import MOContinuousMountainCar

from env.CementKilnEnv.CementKilnEnv import CementKilnEnvV2, load_data, load_data_npz, load_model_

from MORL_stablebaselines3.envs.wrappers.morl_env_wrapper import morl_env_wrapper
from MORL_stablebaselines3.envs.wrappers.utility_env_wrapper import MultiEnv_UtilityFunction, ObsInfoWrapper
# from mo_gymnasium.utils import MONormalizeReward, MORecordEpisodeStatistics, MOSyncVectorEnv
from MORL_stablebaselines3.envs.wrappers.scalar_reward_wrapper import ScalarRewardEnv
from MORL_stablebaselines3.utility_function.utility_function_parameterized import Utility_Function_Parameterized
from MORL_stablebaselines3.utility_function.utility_function_programmed import Utility_Function_Programmed,Utility_Function_Linear, Utility_Function_Diverse_Goal
from DIPG.diverse_goal_env import DiverseGoalEnv
import copy
from loguru import logger
import multiprocessing
import gc

from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed

def make_env(env_name, rank, utility_function, reward_dim, reward_dim_indices,args, seed=None):
    """
    Utility function for multiprocessed env.

    :param env_id: (str) the environment ID
    :param num_env: (int) the number of environments you wish to have in subprocesses
    :param seed: (int) the inital seed for RNG
    :param rank: (int) index of the subprocess
    """
    def _init():
        dataset = load_data(args.data_name)
        # dataset = load_data_npz(args.data_name)
        energy_model = load_model_(args.energy_model)
        quality_model = load_model_(args.quality_model)
        num_states = len(args.state_name)
        num_actions = len(args.action_name)
        reward_dim = len(args.target_name)
        if type(env_name) == str:
            if env_name == 'CementKiln-v2':
                env = mo_gymnasium.make(env_name, energy_model=energy_model,quality_model=quality_model,data=dataset,num_states=num_states,num_actions=num_actions,reward_dim=reward_dim)
                env.name = env_name
            else:
                env = mo_gymnasium.make(env_name)
                env.name = env_name
        else:
            env = env_name()
        env = ObsInfoWrapper(env, reward_dim=reward_dim, reward_dim_indices=reward_dim_indices)
        
        # 确保动作空间是gymnasium库中的类型
        if isinstance(env.action_space, gym.spaces.Box):
            env.action_space = gymnasium.spaces.Box(
                low=env.action_space.low,
                high=env.action_space.high,
                shape=env.action_space.shape,
                dtype=env.action_space.dtype
            )
        if isinstance(env.observation_space, gym.spaces.Box):
            env.observation_space = gymnasium.spaces.Box(
                low=env.observation_space.low,
                high=env.observation_space.high,
                shape=env.observation_space.shape,
                dtype=env.observation_space.dtype
            )
        
        return env
    set_random_seed(seed)
    return _init

def choose_gpu(args):
    import os, socket, pynvml
    pynvml.nvmlInit()
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.connect(('8.8.8.8', 80))
    ip = s.getsockname()[0]
    s.close()
    if args.gpu == "all":
        memory_gpu = []
        masks = np.ones(pynvml.nvmlDeviceGetCount())
        for gpu_id, mask in enumerate(masks):
            if mask == -1:
                continue
            else:
                handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_id)
                meminfo = pynvml.nvmlDeviceGetMemoryInfo(handle)
                memory_gpu.append(meminfo.free / 1024 / 1024)
        gpu1 = np.argmax(memory_gpu)
    else:
        gpu1 = args.gpu
    logger.info(f"使用GPU: {gpu1} 运行算法")
    # logger.info("****************************Choosen GPU : {}****************************".format(gpu1))
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu1)
    if args.total_timesteps == 0:
        os.environ['CUDA_VISIBLE_DEVICES'] = ""
    os.environ['TF_AUTO_MIXED_PRECISION_GRAPH_REWRITE_IGNORE_PERFORMANCE'] = '1'
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

def env_functions(env_name):
    """
    根据环境名称返回对应的环境类。

    :param env_name: 环境名称
    :return: 对应的环境类
    """
    if env_name == "MountainCar":
        return MOContinuousMountainCar
    elif env_name == "BreakableBottles":
        return BreakableBottles
    elif env_name == "DeepSeaTreasure":
        return DeepSeaTreasure
    elif env_name == "FishWood":
        return FishWood
    elif env_name == "FourRoom":
        return FourRoom
    elif env_name == "FruitTree":
        return FruitTreeEnv
    elif env_name == "Highway":
        return MOHighwayEnv
    elif env_name == "LunarLander":
        return MOLunarLander
    elif env_name == "SuperMarioBros":
        return MOSuperMarioBros
    elif env_name == "HalfCheetah":
        return MOHalfCheehtahEnv
    elif env_name == "Hopper":
        return MOHopperEnv
    elif env_name == "Reacher":
        return MOReacherEnv
    # elif env_name == "ReacherBullet":
    #     return ReacherBulletEnv
    elif env_name == "ResourceGathering":
        return ResourceGathering
    elif env_name == "WaterReservoir":
        return DamEnv
    elif env_name == "Minecart":
        return Minecart
    elif env_name == "DiverseGoal":
        return DiverseGoalEnv
    elif env_name == "CementKilnEnv":
        return CementKilnEnvV2
    else:
        raise NotImplementedError("请写入正确且实现的环境名称！")


def get_id_name(env_name):
    """
    根据环境名称返回对应的环境ID。

    :param env_name: 环境名称
    :return: 对应的环境ID
    """
    if env_name == "MountainCar":
        return "mo-mountaincarcontinuous-v0"
    elif env_name == "BreakableBottles":
        return "breakable-bottles-v0"
    elif env_name == "DeepSeaTreasure":
        return "deep-sea-treasure-v0"
    elif env_name == "FishWood":
        return "fishwood-v0"
    elif env_name == "FourRoom":
        return "four-room-v0"
    elif env_name == "FruitTree":
        return "fruit-tree-v0"
    elif env_name == "Highway":
        return "mo-highway-v0"
    elif env_name == "LunarLander":
        return "mo-lunar-lander-v2"
    elif env_name == "SuperMarioBros":
        return "mo-supermario-v0"
    elif env_name == "HalfCheetah":
        return "mo-halfcheetah-v4"
    elif env_name == "Hopper":
        return "mo-hopper-v4"
    elif env_name == "Reacher":
        return "mo-reacher-v4"
    elif env_name == "ReacherBullet":
        return "mo-reacher-v0"
    elif env_name == "ResourceGathering":
        return "resource-gathering-v0"
    elif env_name == "WaterReservoir":
        return "water-reservoir-v0"
    elif env_name == 'Minecart':
        return "minecart-v0"
    elif env_name == "DiverseGoal":
        return DiverseGoalEnv
    elif env_name == "CementKilnEnv":
        return "CementKiln-v2"
    else:
        raise NotImplementedError("Please write the right and implemented env name!")

import os
import json
from stable_baselines3.common.callbacks import BaseCallback

# 记录训练过程中的回报的类
class ReturnLogger(BaseCallback):
    def __init__(self, save_dir, env_name, algo_name, policy_id, iter, seed, verbose=0):
        super(ReturnLogger, self).__init__(verbose)
        self.episode_vec_returns = []
        self.episode_vec_ep_lens = []
        self.episode_vec_actions = []
        self.episode_vec_next_obss = []
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        self.env_name = env_name
        self.algo_name = algo_name
        self.seed = seed
        self.iter = iter
        self.policy_id = policy_id

    def _on_step(self) -> bool:
        # vec env
        if isinstance(self.locals.get("infos"), tuple) or isinstance(self.locals.get("infos"), list):
            for info in self.locals.get("infos"):
                if "episode" in info:
                    self.episode_vec_returns.append(info["episode"]["r"])
                    self.episode_vec_ep_lens.append(info["episode"]["l"])
                    self.episode_vec_actions.append(info["episode"]["a"])
                    self.episode_vec_next_obss.append(info["episode"]["n_s"])

                    if len(self.episode_vec_returns) % 1000 == 0:
                        # 每隔100轮打印一次当前轮的累积奖励
                        logger.info(f'当前轮奖励数量：{info["episode"]["l"]} 累积奖励：{info["episode"]["r"]} 平均奖励：{info["episode"]["r"]/info["episode"]["l"]}')
                        # logger.info(f'return: {info["episode"]["r"]/info["episode"]["l"]}')
        else:
            if self.locals.get("done") and "episode" in self.locals.get("infos"):
                self.episode_vec_returns.append(self.locals.get("infos")["episode"]["r"])
                self.episode_vec_ep_lens.append(self.locals.get("infos")["episode"]["l"])
                self.episode_vec_actions.append(self.locals.get("infos")["episode"]["a"])
                self.episode_vec_next_obss.append(self.locals.get("infos")["episode"]["n_s"])
        
        # # ✅ 执行 early stopping 判断
        # if len(self.episode_vec_ep_lens) >= 2000:
        #     last_50 = self.episode_vec_ep_lens[-2000:]
        #     if all(int(ep_len) < 6 for ep_len in last_50):
        #         print("满足早停条件，终止训练。")
        #         self.model.stop_training = True
        #         return False  # ← 训练立即停止
        
        # 决策值反归一化
        # self.locals['env'].venv.unwrapped.envs[0].env.env.scaler.inverse_transform([info['action']])[0]
        
        return True

    def _on_training_end(self) -> None:
        file_name = f"MORL_{self.env_name}_{self.algo_name}_policy_{self.policy_id}_seed{self.seed}_{self.iter}.npz"
        file_path = os.path.join(self.save_dir, file_name)

        np.savez_compressed(file_path, episode_vec_returns=self.episode_vec_returns, episode_vec_actions=np.array(self.episode_vec_actions, dtype=object), episode_vec_next_obss=np.array(self.episode_vec_next_obss, dtype=object))
        # np.savez_compressed(file_path, episode_vec_returns=self.episode_vec_returns)

        logger.info(f"向 {file_path} 添加了 {len(self.episode_vec_returns)} 条奖励信息")
        
    # def _on_rollout_end(self) -> None:
    #     # 获取self.episode_vec_ep_lens中的最后1000条数据，如果少于1000条，则全部获取，否则只获取最后1000条，判断这1000条数据是否均小于6，如果是，则停止训练
    #     if len(self.episode_vec_ep_lens) >= 1000:
    #         last_1000_ep_lens = self.episode_vec_ep_lens[-50:]
    #         if all(ep_len < 6 for ep_len in last_1000_ep_lens):
    #             print("满足早停条件，终止训练。")
    #             self.model.stop_training = True
    #     else: 
    #         pass
        

# class ReturnLogger(BaseCallback):
#     def __init__(self, save_dir, env_name, algo_name, policy_id, iter, seed, verbose=0):
#         super(ReturnLogger, self).__init__(verbose)
#         self.episode_vec_returns = []
#         self.episode_vec_ep_lens = []
#         self.episode_vec_actions = []
#         self.episode_vec_next_obss = []

#         self.save_dir = save_dir
#         os.makedirs(save_dir, exist_ok=True)

#         self.env_name = env_name
#         self.algo_name = algo_name
#         self.seed = seed
#         self.iter = iter
#         self.policy_id = policy_id

#         # ✅ 用于 early stopping 的标志
#         self.should_stop = False

#     def _on_step(self) -> bool:
#         infos = self.locals.get("infos")

#         # VecEnv 情况
#         if isinstance(infos, (tuple, list)):
#             for info in infos:
#                 if "episode" in info:
#                     self._record_episode(info)

#         # 非 VecEnv 情况
#         elif self.locals.get("done") and "episode" in infos:
#             self._record_episode(infos)

#         # ✅ 执行 early stopping 判断
#         if len(self.episode_vec_ep_lens) >= 1000:
#             last_50 = self.episode_vec_ep_lens[-50:]
#             if all(ep_len < 6 for ep_len in last_50):
#                 print("满足早停条件，终止训练。")
#                 self.model.stop_training = True
#                 return False  # ← 训练立即停止

#         return True

#     def _record_episode(self, info):
#         self.episode_vec_returns.append(info["episode"]["r"])
#         self.episode_vec_ep_lens.append(info["episode"]["l"])
#         self.episode_vec_actions.append(info["episode"]["a"])
#         self.episode_vec_next_obss.append(info["episode"]["n_s"])

#         if len(self.episode_vec_returns) % 100 == 0:
#             logger.info(
#                 f'当前轮 episode 长度：{info["episode"]["l"]} 累积奖励：{info["episode"]["r"]} '
#                 f'平均奖励：{info["episode"]["r"] / info["episode"]["l"]:.2f}'
#             )

#     def _on_training_end(self) -> None:
#         file_name = f"MORL_{self.env_name}_{self.algo_name}_policy_{self.policy_id}_seed{self.seed}_{self.iter}.npz"
#         file_path = os.path.join(self.save_dir, file_name)

#         np.savez_compressed(
#             file_path,
#             episode_vec_returns=self.episode_vec_returns,
#             episode_vec_actions=np.array(self.episode_vec_actions, dtype=object),
#             episode_vec_next_obss=np.array(self.episode_vec_next_obss, dtype=object)
#         )

#         logger.info(f"向 {file_path} 添加了 {len(self.episode_vec_returns)} 条奖励信息")


# 将gymnasium库中的环境转换为gym库中的环境
def gymnasium2gym(env):
    if isinstance(env.action_space, gymnasium.spaces.Box):
        env.action_space = gym.spaces.Box(low=env.action_space.low, high=env.action_space.high,
                                           shape=env.action_space.shape, dtype=env.action_space.dtype)
    elif isinstance(env.action_space, gymnasium.spaces.Discrete):
        env.action_space = gym.spaces.Discrete(env.action_space.n)
    if isinstance(env.observation_space, gymnasium.spaces.Box):
        env.obs_high = np.array(np.hstack([env.observation_space.high, np.full((env.observation_space.high.shape[0], env.envs[0].zt.shape[0]), np.inf)]),
                                 dtype=np.float32)
        env.obs_low = np.array(np.hstack([env.observation_space.low, np.full((env.observation_space.high.shape[0], env.envs[0].zt.shape[0]), -np.inf)]),
                                dtype=np.float32)
        env.observation_space = gym.spaces.Box(low=env.obs_low, high=env.obs_high,
                                                shape=(env.observation_space.shape[0], env.observation_space.shape[1] + env.envs[0].zt.shape[0],),
                                                dtype=env.observation_space.dtype)
    elif isinstance(env.observation_space, gymnasium.spaces.Discrete):
        env.observation_space = gym.spaces.Discrete(env.observation_space.n + 2)
    return env

# 评估策略的函数
def evaluate_policy(model, env, num_test_episodes):
    """
    评估策略的性能。

    :param model: 策略模型
    :param env: 环境
    :param num_test_episodes: 测试回合数
    :return: 测试回合的回报和轨迹
    """
    episode_returns = []
    obs = env.reset()
    trajectories = []
    current_trajectory = []
    
    while True:
        action, _ = model.predict(obs, deterministic=False)
        obs, reward, done, infos = env.step(action)
        for info in infos:
            if "episode" in info:
                episode_returns.append(info["episode"]["r"])
                if len(episode_returns) % 10 == 0:
                    logger.info(f'progress: {len(episode_returns)}/{num_test_episodes}')
        if done[0]:
            current_trajectory.append(np.array(infos[0]['terminal_observation']).copy())
            trajectories.append(np.array(current_trajectory))
            current_trajectory = []
        current_trajectory.append(obs[0].copy())
        if len(episode_returns) >= num_test_episodes:
            break
    episode_returns = episode_returns[:num_test_episodes]
    return np.array(episode_returns), trajectories

def get_utility(policy_idx, num_utility_programmed, pretrained_utility_functions, utility_class_programmed, reward_shape, norm, args):     
    """根据策略索引获取效用函数"""
    if policy_idx < num_utility_programmed:
        utility_function = utility_class_programmed(reward_shape=reward_shape, norm=norm, lamda=args.lamda, function_choice=policy_idx, keep_scale=args.keep_scale)
    else:
        utility_function = pretrained_utility_functions[policy_idx - num_utility_programmed]
    return utility_function

def get_alg(alg_name):
    """根据算法名称返回对应的算法类"""
    try:
        alg_class = getattr(stable_baselines3, alg_name)
        return alg_class
    except AttributeError:
        raise ValueError(f"在stable_baselines3中未找到算法: {alg_name}")

def train_single_policy(args,policy_idx,utility_dir,num_utility_programmed,pretrained_utility_functions,
                             utility_class_programmed,reward_shape,norm,reward_dim_indices,num_cpu,
                             gym_id_name,normalization_data,total_steps):
    """
    训练单个策略的函数。
    """
    # from stable_baselines3.common.vec_env import SubprocVecEnv
    # 1. 获取效用函数
    utility_function = get_utility(policy_idx, num_utility_programmed, pretrained_utility_functions, utility_class_programmed, reward_shape, norm, args)
    
    # 2. 如果有归一化数据，则应用归一化
    if args.env in normalization_data:
        utility_function.min_val = normalization_data[args.env]['min'][0][reward_dim_indices]
        utility_function.max_val = normalization_data[args.env]['max'][0][reward_dim_indices]
        logger.info(f'Normalization data: {normalization_data[args.env]}')
    else:
        logger.info('No normalization data available.')
    
    # 3. 创建环境
    env = DummyVecEnv(
        [make_env(gym_id_name, i, utility_function, reward_dim=reward_shape, reward_dim_indices=reward_dim_indices, args=args, seed=args.seed+policy_idx) for i in range(num_cpu)], 
        reward_dim=reward_shape
    )
    env = MultiEnv_UtilityFunction(env, utility_function, reward_dim=reward_shape, augment_state=args.augment_state)
    env.update_utility_function(utility_function)
    
    # 4. 设置策略
    # policy = get_alg(args.alg_name)("MlpPolicy", env, verbose=0, device='cpu', n_epochs=10,clip_range=0.15, n_steps=600, batch_size=64,vf_coef=1, tensorboard_log=utility_dir)   # PPO     
    # policy = get_alg(args.alg_name)("MlpPolicy", env, verbose=0, device='cpu', n_epochs=10,clip_range=0.15, n_steps=600, batch_size=64,vf_coef=2, tensorboard_log=utility_dir)   # PPO
    # policy = get_alg(args.alg_name)("MlpPolicy", env, verbose=0, device='cpu', n_epochs=10,clip_range=0.15, n_steps=600, batch_size=64,vf_coef=5, tensorboard_log=utility_dir)   # PPO
    # policy = get_alg(args.alg_name)("MlpPolicy", env, verbose=0, device='cpu', n_epochs=10,clip_range=0.15, n_steps=600, batch_size=64,vf_coef=5, policy_kwargs=dict(net_arch=[dict(pi=[128, 128], vf=[256, 256])]), tensorboard_log=utility_dir)   # PPO
    # policy = get_alg(args.alg_name)("MlpPolicy", env, verbose=0, device='cpu', n_epochs=10,clip_range=0.05, n_steps=600, batch_size=64,vf_coef=5, ent_coef=0.0005, learning_rate = 5e-5, policy_kwargs=dict(net_arch=[dict(pi=[128, 128], vf=[256, 256])]), tensorboard_log=utility_dir)   # PPO   
    # policy = get_alg(args.alg_name)("MlpPolicy", env, verbose=0, device='cpu', n_epochs=10,clip_range=0.01, n_steps=600, batch_size=64,vf_coef=5, ent_coef=0.01, learning_rate = 5e-5, policy_kwargs=dict(net_arch=[dict(pi=[128, 128], vf=[256, 256])]), tensorboard_log=utility_dir)   # PPO   
    # policy = get_alg(args.alg_name)("MlpPolicy", env, verbose=0, device='cpu', n_epochs=10,clip_range=0.01, n_steps=768, batch_size=256,vf_coef=5, ent_coef=0.1, learning_rate = 1e-5, policy_kwargs=dict(net_arch=[dict(pi=[128, 128], vf=[256, 256])]), tensorboard_log=utility_dir)   # PPO  
    policy = get_alg(args.alg_name)("MlpPolicy", env, verbose=0, device='cpu', n_epochs=10,clip_range=0.01, n_steps=768, batch_size=256,vf_coef=5, ent_coef=0.1, learning_rate = 1e-4, policy_kwargs=dict(net_arch=[dict(pi=[512, 256], vf=[512, 256])]), tensorboard_log=utility_dir)   # PPO  
    
    # policy = get_alg(args.alg_name)("MlpPolicy", env, verbose=0, device='cpu', tensorboard_log=utility_dir)   # PPO

    # policy = get_alg(args.alg_name)("MlpPolicy", env, verbose=0, device='cuda')   # TD3
    
    # policy = PPO("MlpPolicy", env, verbose=2, device='cpu', n_epochs=5, batch_size=256)
    # policy.learn(total_timesteps=total_steps, callback=return_logger, progress_bar=True)

    # 5. 设置策略名称
    if policy_idx < num_utility_programmed:
        policy_name = f'program-{policy_idx}'
    else:
        policy_name = f'pretrain-{policy_idx - num_utility_programmed}'
    
    logger.info(f"Training policy {policy_idx + 1} with {total_steps} steps...")
    
    # 6. 训练策略
    curtime = time.time()
    return_logger = ReturnLogger(utility_dir, args.env, args.alg_name, policy_name, args.seed, 0)
    policy.learn(total_timesteps=total_steps, callback=return_logger,log_interval=1, progress_bar=True)
    
    logger.info(f"Training of policy {policy_name} took {time.time() - curtime:.2f} seconds.")
    
    # 7. 保存策略
    policy.save(f'{utility_dir}/policy-{policy_name}')
    logger.info(f"Policy {policy_name} saved to {utility_dir}/policy-{policy_name}")

def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')
    
    
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Training a set of Policies with DPMORL")
    parser.add_argument('--env', help="env name", type=str,
        choices=["MountainCar", "BreakableBottles", "DeepSeaTreasure",
                 "FishWood", "FourRoom", "FruitTree",
                 "Highway", "LunarLander", "SuperMarioBros",
                 "HalfCheetah", "Hopper", "Reacher",
                 "ReacherBullet", "ResourceGathering", "WaterReservoir", "Minecart", "DiverseGoal","CementKilnEnv"],
        default="CementKilnEnv")
    parser.add_argument('--exp_name',type=str,default='dpmorl')
    parser.add_argument('--alg_name', type=str,choices=['A2C','DDPG','DQN','PPO','SAC','TD3','HerReplayBuffer','get_system_info'],
        default='PPO')
    parser.add_argument('--clip_loss',help="TODO: Add clip loss to maintain the Lipschitz continuity of the utility function",
        action='store_true')
    
    # 训练数据和预测模型
    parser.add_argument('--data_name',help="数据集名称",type=str,default='回转窑decisiondata_data')
    parser.add_argument('--energy_model',help="",type=str,default='二线回转窑煤耗样本_TCN')
    parser.add_argument('--quality_model',help="",type=str,default='二线窑fcao样本alter_TCN')
   
    # 串行or并行
    parser.add_argument('--training_mode',help="",type=int,default=0)   # help="0:串行 1:并行"
    
    parser.add_argument('--utility_epochs',help="每个效用函数训练的轮数",type=int,default=3000)
    parser.add_argument('--seed',help="random seed",type=int,default=0)
    parser.add_argument('--lr',help="每个效用函数训练的学习率",type=float,default=5e-3)
    parser.add_argument('--lamda',help="使用环境奖励的参数",type=float,default=1e-2)
    parser.add_argument('--norm',help="标准化效用函数的输入（返回值）",type=str2bool, nargs='?', const=True)
    parser.add_argument("--keep_scale", type=str2bool, nargs='?',const=True, default=True)
    parser.add_argument("--reward_two_dim", type=str2bool, nargs='?',const=True, default=False)
    parser.add_argument("--reward_dim_indices", type=str, default='')
    parser.add_argument("--linear_utility", type=str2bool, nargs='?',const=True, default=False)
    parser.add_argument("--augment_state", type=str2bool, nargs='?', const=True, default=False)
    parser.add_argument("--test_only", type=str2bool, nargs='?', const=True, default=False)
    parser.add_argument('--num_envs',help="The number of envs for vecenv",type=int,default=3)
    parser.add_argument('--n_steps',help="The number of steps per env per update",type=int,default=2048)
    parser.add_argument('--num_test_episodes',help="测试的轮数",type=int,default=1000)
    parser.add_argument('--num_policies',help="MORL优化的策略数量",type=int,default=1)
    parser.add_argument('--max_num_policies',help="MORL优化的最大策略数量",type=int,default=20)
    parser.add_argument('--total_timesteps',help="训练和评估一个策略的总步数",type=float,default=2048)
    parser.add_argument('--iters',help="策略评估/效用函数训练的迭代次数",type=int,default=50)
    parser.add_argument('--gpu',help="选择特定的GPU进行训练",type=str,default='all',)
    args = parser.parse_args()
    # args.total_timesteps = args.num_envs * args.n_steps
    args.total_timesteps = 3000 * args.n_steps

    # 加载csv文件
    dataset = load_data(args.data_name)
    # 加载npz文件
    # dataset,fCaO = load_data_npz(args.data_name)
    
    energy_model = load_model_(args.energy_model)
    quality_model = load_model_(args.quality_model)
    
    args.target_name = ['f_cao','吨熟料实物煤耗']
    args.state_name = [col for col in dataset.columns]
    # args.state_name = ['f_cao','吨熟料实物煤耗','f_cao','吨熟料实物煤耗','f_cao','吨熟料实物煤耗','f_cao','吨熟料实物煤耗','f_cao','吨熟料实物煤耗','f_cao','吨熟料实物煤耗']
    args.action_name = args.state_name
    
    

    import pickle
    with open('normalization_data/data.pickle', 'rb') as file:
        normalization_data = pickle.load(file)    # 各环境的动作最大最小值

    
    args.test_only = False
    curtime = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    # args.test_only = True
    # curtime = '20250529_100947'
    
    # choose_gpu(args)  # 选择GPU
    base_env_name = env_functions(args.env)  # 根据环境名称返回对应的环境类
    alg_name = args.alg_name  # 算法名称
    test_env = base_env_name(energy_model=energy_model, quality_model=quality_model,data=dataset,num_states = len(args.state_name),num_actions = len(args.action_name),reward_dim = len(args.target_name))  # 创建环境实例

    logger.info(f"env: {args.env}, env reward dim: {test_env.reward_dim}")  # 打印环境名称和环境奖励维度
    gym_id_name = get_id_name(args.env)  # 根据环境名称返回对应的环境ID
    num_cpu = args.num_envs  # 使用的进程数
    # epochs = args.utility_epochs   # 每个效用函数训练的轮数
    learning_rate = args.lr   # 每个效用函数训练的学习率
    utility_dir = f'/mnt/data/zxz/0.Logs/decision/{args.exp_name}'  # 实验结果保存路径
    os.makedirs(utility_dir, exist_ok=True)
    reward_shape = test_env.reward_dim  # 环境奖励维度
    if args.reward_two_dim:
        reward_shape = 2  # 环境奖励维度为2
    if args.reward_dim_indices == '':
        reward_dim_indices = list(range(reward_shape))  # 环境奖励维度索引
    else:
        reward_dim_indices = eval(args.reward_dim_indices)  # 环境奖励维度索引
        reward_shape = len(reward_dim_indices)  # 环境奖励维度
    logger.info(f'{reward_dim_indices = }, {reward_shape = }')  # 打印环境奖励维度索引和环境奖励维度
    # DEVICE = "cuda" if torch.cuda.is_available() else "cpu"  # 设备选择
    
    if args.linear_utility:
        utility_class_programmed = Utility_Function_Linear  # 线性效用函数类
    else:
        utility_class_programmed = Utility_Function_Programmed  # 参数化效用函数类
    
    norm = True  # 标准化效用函数
    if args.env == 'DiverseGoal':
        args.total_timesteps //= 20
        utility_class_programmed = Utility_Function_Diverse_Goal  # 多样性目标效用函数类
        norm = False
        logger.info('Using Diverse Goal Utility Function')
    
    utility_function = utility_class_programmed(reward_shape=reward_shape, norm=norm, lamda=args.lamda, function_choice=0, keep_scale=args.keep_scale)
    num_utility_programmed = len(utility_function.utility_functions)
    
    # 加载预训练的效用函数
    assert os.path.isdir(f'utility-model-selected/dim-{reward_shape}'), '没有提供预训练的效用函数。'
    num_pretrained_utility = len(glob.glob(f'utility-model-selected/dim-{reward_shape}/*'))  # 预训练的效用函数数量
    pretrained_utility_paths = [f'utility-model-selected/dim-{reward_shape}/utility-{i}.pt'  # 预训练的效用函数路径
                                for i in range(num_pretrained_utility)]
    
    pretrained_utility_functions = []  # 预训练的效用函数列表
    # 加载预训练的效用函数
    for path in pretrained_utility_paths:
        # 新训练的size_factor=2，使用原始效用函数size_factor=1
        model = Utility_Function_Parameterized(reward_shape=reward_shape, norm=norm, lamda=args.lamda, max_weight=0.5, keep_scale=args.keep_scale, size_factor=2)
        model.load_state_dict(torch.load(path))
        model.eval()
        model = model.cuda()
        pretrained_utility_functions.append(model)
    num_utility_pretrained = len(pretrained_utility_functions)
    
    if args.linear_utility or args.env == 'DiverseGoal':
        num_utility_pretrained = 0

    policies = []  # 策略列表
    utility_functions_optims = []  # 效用函数优化器列表
    
    total_steps = args.total_timesteps  # 总步数
    iterations = args.iters  # 迭代次数
    pre_zts = None  # 预训练的zts
    
    
    task_name = f"{curtime}.DPMORL.{args.env}.{'no_norm.' if args.norm == False else ''}LossNormLamda_{args.lamda}"  # 任务名称
    utility_dir = os.path.join(utility_dir, task_name)  # 效用函数保存路径
    
    # num_utility_programmed=reward_shape + 1; num_utility_pretrained = len(pretrained_utility_functions)
    num_total_policies = min(num_utility_programmed + num_utility_pretrained, args.max_num_policies)  # 总策略数量
    # num_total_policies = min(num_utility_programmed + num_utility_pretrained, args.max_num_policies)  # 总策略数量
    # num_total_policies = 1
    logger.info(f'{num_total_policies = }')
    # num_total_policies = 5
    


    if not args.test_only:
        multiprocessing.set_start_method('spawn', force=True)
        if args.training_mode == 1:
            logger.info(f"并行训练 {num_total_policies} 个策略")
            processes = []
            for policy_idx in range(num_total_policies):
                logger.info(f"Starting policy {policy_idx + 1}/{num_total_policies}")
                p = multiprocessing.Process(target=train_single_policy, 
                                            args=(args,policy_idx,utility_dir,num_utility_programmed,
                                                    pretrained_utility_functions,utility_class_programmed,
                                                    reward_shape,norm,reward_dim_indices,num_cpu,gym_id_name,
                                                    normalization_data,total_steps))
                p.start()
                processes.append(p)
                time.sleep(1)  # 启动下一个进程前等待5秒
            
            # 等待所有进程完成
            for p in processes:
                p.join()
                logger.info(f"Completed policy {processes.index(p) + 1}/{num_total_policies}")
                
        else:
            logger.info(f"串行训练 {num_total_policies} 个策略")
            for policy_idx in range(num_total_policies):
                logger.info(f"Starting policy {policy_idx + 1}/{num_total_policies} (sequential)")
                p = multiprocessing.Process(target=train_single_policy, 
                                            args=(args, policy_idx, utility_dir, num_utility_programmed,
                                                pretrained_utility_functions, utility_class_programmed,
                                                reward_shape, norm, reward_dim_indices, num_cpu, gym_id_name,
                                                normalization_data, total_steps))
                p.start()
                p.join()  # 等待当前训练进程完成
                logger.info(f"Completed policy {policy_idx + 1}/{num_total_policies}")
            
    # if args.test_only:
    for policy_idx in range(0, num_total_policies):
        if policy_idx < num_utility_programmed:
            policy_name = f'program-{policy_idx}'
        else:
            policy_name = f'pretrain-{policy_idx-num_utility_programmed}'
        logger.info(f"Evaluating policy {policy_idx+1} with {args.num_test_episodes} episodes...")
        if not os.path.exists(f'{utility_dir}/policy-{policy_name}.zip'):
            logger.info(f'{policy_name} does not exist')
            continue
        
        
        policy = get_alg(args.alg_name).load(f'{utility_dir}/policy-{policy_name}')
        
        
        curtime = time.time()
        env = DummyVecEnv(
            [make_env(gym_id_name, i, utility_function, reward_dim=reward_shape, reward_dim_indices=reward_dim_indices, args=args, seed=args.seed) for i in range(10)], 
            reward_dim=reward_shape
        )
        env = MultiEnv_UtilityFunction(env, utility_function, reward_dim=reward_shape, augment_state=args.augment_state)
        test_returns, trajectories = evaluate_policy(policy, env, args.num_test_episodes)
        np.savez_compressed(os.path.join(utility_dir,
                                            f"test_returns_policy_{policy_name}.npz"),
                            test_returns=test_returns)
        if args.env == 'DiverseGoal':
            from DIPG.diverse_goal_env import plot_env
            plot_name = rf'Trajectory of Policy $\pi_{policy_idx}$'
            plot_env(test_env, trajectories[:20], plot_name, f'{utility_dir}/trajectory-{policy_name}.png')

