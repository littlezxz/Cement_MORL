import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.policies import ActorCriticPolicy
# (已移除) 不再需要导入 register_policy
# from stable_baselines3.common.utils import register_policy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

print(f"PyTorch 设备: {torch.device('cuda' if torch.cuda.is_available() else 'cpu')}")

# ==============================================================================
# 1. 自定义环境 (Mock Environment) - [此部分无变化]
# ==============================================================================

class DummyStockEnv(gym.Env):
    """
    一个模拟的股票/时序数据环境。
    """
    metadata = {'render_modes': ['human']}

    def __init__(self):
        super(DummyStockEnv, self).__init__()
        
        self.time_steps = 60
        self.n_features = 19
        self.current_step = 0
        self.max_steps = 200 # 每个 episode 的最大长度

        # 状态空间: 60个时间步, 19个变量
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.time_steps, self.n_features), dtype=np.float32
        )
        
        # 动作空间: 策略将输出19个在[-1, 1]范围内的值
        self.action_space = gym.spaces.Box(
            low=-1, high=1, shape=(self.n_features,), dtype=np.float32
        )
        
        self.current_obs = None
        print("模拟环境已初始化。")

    def _generate_observation(self):
        # 生成一个随机的模拟时序数据作为状态
        t = np.arange(self.current_step, self.current_step + self.time_steps)
        sin_waves = np.sin(t[:, np.newaxis] * 0.1 + np.arange(self.n_features) * np.pi / self.n_features)
        noise = np.random.randn(self.time_steps, self.n_features) * 0.1
        return (sin_waves + noise).astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.current_obs = self._generate_observation()
        info = {}
        return self.current_obs, info

    def step(self, action: np.ndarray):
        # 核心逻辑：动态范围缩放
        min_vals = np.min(self.current_obs, axis=0)
        max_vals = np.max(self.current_obs, axis=0)
        real_action = min_vals + (action + 1.0) * (max_vals - min_vals) / 2.0
        real_action = np.clip(real_action, min_vals, max_vals)

        self.current_step += 1
        
        # 模拟执行动作后的效果
        mean_vals = np.mean(self.current_obs, axis=0)
        reward = -np.mean(np.square(real_action - mean_vals))
        
        self.current_obs = self._generate_observation()
        
        terminated = self.current_step >= self.max_steps
        truncated = False

        info = {'real_action': real_action}
        
        return self.current_obs, reward, terminated, truncated, info

# ==============================================================================
# 2. 自定义特征提取器 (Custom LSTM Features Extractor) - [此部分无变化]
# ==============================================================================

class LstmExtractor(BaseFeaturesExtractor):
    """
    使用LSTM的特征提取器，用于处理时序数据。
    """
    def __init__(self, observation_space: gym.spaces.Box, features_dim: int = 128):
        super(LstmExtractor, self).__init__(observation_space, features_dim)
        
        input_size = observation_space.shape[1]
        self.lstm_hidden_size = 64
        
        self.lstm = nn.LSTM(
            input_size=input_size, 
            hidden_size=self.lstm_hidden_size, 
            num_layers=2,
            batch_first=True
        )
        
        self.linear = nn.Sequential(
            nn.Linear(self.lstm_hidden_size, features_dim),
            nn.ReLU()
        )
        print("LSTM 特征提取器已初始化。")

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        lstm_out, _ = self.lstm(observations)
        last_time_step_out = lstm_out[:, -1, :]
        return self.linear(last_time_step_out)

# ==============================================================================
# 3. 自定义策略 (Custom Policy) - [此部分无变化]
# ==============================================================================

class CustomLstmPolicy(ActorCriticPolicy):
    """
    一个使用了我们自定义的LstmExtractor的策略。
    """
    def __init__(self, *args, **kwargs):
        super(CustomLstmPolicy, self).__init__(
            *args,
            **kwargs,
            features_extractor_class=LstmExtractor,
            features_extractor_kwargs=dict(features_dim=128),
        )
        print("自定义策略 CustomLstmPolicy 已初始化。")

# ==============================================================================
# 4. 主程序 (Main Execution Block) - [此部分已修改]
# ==============================================================================

if __name__ == "__main__":
    
    # (已移除) 步骤1：注册策略的整个部分都被移除了
    
    # --- 步骤 2: 创建和检查环境 ---
    env = DummyStockEnv()
    try:
        check_env(env)
        print("环境检查通过！")
    except Exception as e:
        print(f"环境检查失败: {e}")

    # --- 步骤 3: 创建并训练模型 ---
    # 使用 PPO 算法，并直接传递自定义策略的【类】
    model = PPO(
        CustomLstmPolicy, # <--- 主要变化在这里：直接传递策略类，而不是字符串名称
        env,
        verbose=2,
        tensorboard_log="./ppo_lstm_tensorboard/",
        device='auto'
    )
    
    # 打印模型结构，确认LstmExtractor被正确使用
    print("\n模型策略结构:")
    print(model.policy)
    
    print("\n--- 开始训练 ---")
    # 训练较短的时间以作演示
    model.learn(total_timesteps=50000, progress_bar=True)
    print("--- 训练完成 ---")
    
    # --- 步骤 4: 测试训练好的模型 ---
    print("\n--- 开始测试训练好的模型 ---")
    obs, info = env.reset()
    for i in range(100):
        action, _states = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        real_action = info['real_action']
        print(f"步骤 {i+1}: Reward = {reward:.4f}")

        if terminated or truncated:
            print("Episode 结束，重置环境。")
            obs, info = env.reset()