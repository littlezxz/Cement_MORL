from collections import OrderedDict
from copy import deepcopy
from typing import Any, Callable, List, Optional, Sequence, Type, Union

import gym
import numpy as np

from stable_baselines3.common.vec_env.base_vec_env import VecEnv, VecEnvIndices, VecEnvObs, VecEnvStepReturn
from stable_baselines3.common.vec_env.util import copy_obs_dict, dict_to_obs, obs_space_info
import importlib
import os
import re
import numpy as np
import pandas as pd
import torch
import torch.nn


class DummyVecEnv(VecEnv):
    """
    矢量化环境包装类
    
    Creates a simple vectorized wrapper for multiple environments, calling each environment in sequence on the current
    Python process. This is useful for computationally simple environment such as ``cartpole-v1``,
    as the overhead of multiprocess or multithread outweighs the environment computation time.
    This can also be used for RL methods that
    require a vectorized environment, but that you want a single environments to train with.

    :param env_fns: a list of functions
        that return environments to vectorize
    :raises ValueError: If the same environment instance is passed as the output of two or more different env_fn.
    """

    def __init__(self, env_fns: List[Callable[[], gym.Env]], reward_dim=2):
        # 创建一个环境列表，每个环境由env_fns中的函数返回
        self.envs = [fn() for fn in env_fns]
        # 检查是否有重复的环境实例
        if len(set([id(env.unwrapped) for env in self.envs])) != len(self.envs):
            raise ValueError(
                "You tried to create multiple environments, but the function to create them returned the same instance "
                "instead of creating different objects. "
                "You are probably using `make_vec_env(lambda: env)` or `DummyVecEnv([lambda: env] * n_envs)`. "
                "You should replace `lambda: env` by a `make_env` function that "
                "creates a new instance of the environment at every call "
                "(using `gym.make()` for instance). You can take a look at the documentation for an example. "
                "Please read https://github.com/DLR-RM/stable-baselines3/issues/1151 for more information."
            )
        # 获取第一个环境
        env = self.envs[0]
        # 初始化父类VecEnv
        VecEnv.__init__(self, len(env_fns), env.observation_space, env.action_space)
        # 获取观察空间信息
        obs_space = env.observation_space
        self.keys, shapes, dtypes = obs_space_info(obs_space)

        # 初始化缓冲区
        self.buf_obs = OrderedDict([(k, np.zeros((self.num_envs, *tuple(shapes[k])), dtype=dtypes[k])) for k in self.keys])
        self.buf_dones = np.zeros((self.num_envs,), dtype=bool)
        self.buf_rews = np.zeros((self.num_envs,reward_dim), dtype=np.float32)
        self.buf_infos = [{} for _ in range(self.num_envs)]
        self.actions = None
        self.metadata = env.metadata

    def step_async(self, actions: np.ndarray) -> None:
        # 保存动作
        self.actions = actions

    def step_wait(self) -> VecEnvStepReturn:
        # 对每个环境执行动作
        for env_idx in range(self.num_envs):
            obs, self.buf_rews[env_idx], self.buf_dones[env_idx], self.buf_infos[env_idx] = self.envs[env_idx].step(
                self.actions[env_idx]
            )
            # 如果环境结束，保存最终观察值并重置环境
            if self.buf_dones[env_idx]:
                # save final observation where user can get it, then reset
                self.buf_infos[env_idx]["terminal_observation"] = obs
                obs = self.envs[env_idx].reset()
            # 保存观察值
            self._save_obs(env_idx, obs)
        # 返回观察值、奖励、是否结束、信息
        return (self._obs_from_buf(), np.copy(self.buf_rews), np.copy(self.buf_dones), deepcopy(self.buf_infos))

    def seed(self, seed: Optional[int] = None) -> List[Union[None, int]]:
        # 设置随机种子
        if seed is None:
            seed = np.random.randint(0, 2**32 - 1)
        seeds = []
        for idx, env in enumerate(self.envs):
            seeds.append(env.seed(seed + idx))
        return seeds

    def reset(self) -> VecEnvObs:
        # 重置所有环境
        for env_idx in range(self.num_envs):
            obs = self.envs[env_idx].reset()
            self._save_obs(env_idx, obs)
        # 返回观察值
        return self._obs_from_buf()

    def close(self) -> None:
        # 关闭所有环境
        for env in self.envs:
            env.close()

    def get_images(self) -> Sequence[np.ndarray]:
        # 获取所有环境的图像
        return [env.render(mode="rgb_array") for env in self.envs]

    def render(self, mode: str = "human") -> Optional[np.ndarray]:
        """
        Gym environment rendering. If there are multiple environments then
        they are tiled together in one image via ``BaseVecEnv.render()``.
        Otherwise (if ``self.num_envs == 1``), we pass the render call directly to the
        underlying environment.

        Therefore, some arguments such as ``mode`` will have values that are valid
        only when ``num_envs == 1``.

        :param mode: The rendering type.
        """
        if self.num_envs == 1:
            return self.envs[0].render(mode=mode)
        else:
            return super().render(mode=mode)

    def _save_obs(self, env_idx: int, obs: VecEnvObs) -> None:
        # 保存观察值
        for key in self.keys:
            if key is None:
                self.buf_obs[key][env_idx] = obs
            else:
                self.buf_obs[key][env_idx] = obs[key]

    def _obs_from_buf(self) -> VecEnvObs:
        # 从缓冲区获取观察值
        return dict_to_obs(self.observation_space, copy_obs_dict(self.buf_obs))

    def get_attr(self, attr_name: str, indices: VecEnvIndices = None) -> List[Any]:
        """Return attribute from vectorized environment (see base class)."""
        # 获取目标环境
        target_envs = self._get_target_envs(indices)
        # 返回属性
        return [getattr(env_i, attr_name) for env_i in target_envs]

    def set_attr(self, attr_name: str, value: Any, indices: VecEnvIndices = None) -> None:
        """Set attribute inside vectorized environments (see base class)."""
        # 获取目标环境
        target_envs = self._get_target_envs(indices)
        # 设置属性
        for env_i in target_envs:
            setattr(env_i, attr_name, value)

    def env_method(self, method_name: str, *method_args, indices: VecEnvIndices = None, **method_kwargs) -> List[Any]:
        """Call instance methods of vectorized environments."""
        # 获取目标环境
        target_envs = self._get_target_envs(indices)
        # 调用方法
        return [getattr(env_i, method_name)(*method_args, **method_kwargs) for env_i in target_envs]

    def env_is_wrapped(self, wrapper_class: Type[gym.Wrapper], indices: VecEnvIndices = None) -> List[bool]:
        """Check if worker environments are wrapped with a given wrapper"""
        # 获取目标环境
        target_envs = self._get_target_envs(indices)
        # Import here to avoid a circular import
        from stable_baselines3.common import env_util

        # 检查是否被包装
        return [env_util.is_wrapped(env_i, wrapper_class) for env_i in target_envs]

    def _get_target_envs(self, indices: VecEnvIndices) -> List[gym.Env]:
        # 获取索引
        indices = self._get_indices(indices)
        # 返回目标环境
        return [self.envs[i] for i in indices]


# 加载训练好的预测模型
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
    # print(model)
    return model


    