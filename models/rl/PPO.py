# ppo_custom.py

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import gym

class PPOAgent:
    def __init__(self,
                 env_name='CartPole-v1',
                 rollout_steps=2048,
                 total_timesteps=1e5,
                 gamma=0.99,
                 lam=0.95,
                 clip_ratio=0.2,
                 ent_coef=0.0,
                 vf_coef=0.5,
                 max_grad_norm=0.5,
                 learning_rate=3e-4,
                 epochs=10,
                 batch_size=64,
                 device='cpu'):
        # 环境相关
        self.env = gym.make(env_name)
        self.obs_dim = self.env.observation_space.shape[0]
        self.act_dim = self.env.action_space.n

        # 超参数
        self.rollout_steps = rollout_steps
        self.total_timesteps = int(total_timesteps)
        self.gamma = gamma
        self.lam = lam
        self.clip_ratio = clip_ratio
        self.ent_coef = ent_coef
        self.vf_coef = vf_coef
        self.max_grad_norm = max_grad_norm
        self.epochs = epochs
        self.batch_size = batch_size
        self.device = device

        # 策略网络
        self.model = self.ActorCritic(self.obs_dim, self.act_dim).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)

        # 经验缓冲区
        self.buffer = self.RolloutBuffer(self.rollout_steps, self.obs_dim)

    class ActorCritic(nn.Module):
        """策略 + 价值联合网络"""
        def __init__(self, obs_dim, act_dim):
            super().__init__()
            self.actor = nn.Sequential(
                nn.Linear(obs_dim, 64),
                nn.Tanh(),
                nn.Linear(64, 64),
                nn.Tanh(),
                nn.Linear(64, act_dim)
            )
            self.critic = nn.Sequential(
                nn.Linear(obs_dim, 64),
                nn.Tanh(),
                nn.Linear(64, 64),
                nn.Tanh(),
                nn.Linear(64, 1)
            )

        def forward(self, x):
            logits = self.actor(x)
            value = self.critic(x)
            return logits, value

        def get_action(self, obs):
            logits, value = self.forward(obs)
            probs = F.softmax(logits, dim=-1)
            dist = torch.distributions.Categorical(probs)
            action = dist.sample()
            log_prob = dist.log_prob(action)
            return action, log_prob, value

        def evaluate_actions(self, obs, actions):
            logits, value = self.forward(obs)
            probs = F.softmax(logits, dim=-1)
            dist = torch.distributions.Categorical(probs)
            log_probs = dist.log_prob(actions)
            entropy = dist.entropy()
            return log_probs, entropy, value

    class RolloutBuffer:
        """收集交互数据的buffer"""
        def __init__(self, buffer_size, obs_dim):
            self.obs_buf = np.zeros((buffer_size, obs_dim), dtype=np.float32)
            self.actions = np.zeros(buffer_size, dtype=np.int32)
            self.rewards = np.zeros(buffer_size, dtype=np.float32)
            self.dones = np.zeros(buffer_size, dtype=np.bool_)
            self.log_probs = np.zeros(buffer_size, dtype=np.float32)
            self.values = np.zeros(buffer_size, dtype=np.float32)
            self.returns = np.zeros(buffer_size, dtype=np.float32)
            self.advantages = np.zeros(buffer_size, dtype=np.float32)
            self.ptr = 0
            self.buffer_size = buffer_size

        def store(self, obs, action, reward, done, log_prob, value):
            self.obs_buf[self.ptr] = obs
            self.actions[self.ptr] = action
            self.rewards[self.ptr] = reward
            self.dones[self.ptr] = done
            self.log_probs[self.ptr] = log_prob
            self.values[self.ptr] = value
            self.ptr += 1

        def finish_path(self, last_value, gamma=0.99, lam=0.95):
            path_slice = slice(0, self.ptr)
            rewards = np.append(self.rewards[path_slice], last_value)
            values = np.append(self.values[path_slice], last_value)
            deltas = rewards[:-1] + gamma * values[1:] * (1 - self.dones[path_slice]) - values[:-1]
            self.advantages[path_slice] = self.discount_cumsum(deltas, gamma * lam)
            self.returns[path_slice] = self.advantages[path_slice] + self.values[path_slice]

        def get(self):
            self.ptr = 0
            adv_mean = np.mean(self.advantages)
            adv_std = np.std(self.advantages)
            self.advantages = (self.advantages - adv_mean) / (adv_std + 1e-8)
            return (self.obs_buf, self.actions, self.log_probs, self.returns, self.advantages)

        @staticmethod
        def discount_cumsum(x, discount):
            return np.array([np.sum(x[i:] * discount ** np.arange(len(x) - i)) for i in range(len(x))])

    def collect_rollouts(self):
        obs, _ = self.env.reset()
        ep_len, ep_ret = 0, 0
        for _ in range(self.rollout_steps):
            obs_tensor = torch.as_tensor(np.array(obs), dtype=torch.float32, device=self.device)
            action, log_prob, value = self.model.get_action(obs_tensor)

            next_obs, reward, terminated, truncated, _ = self.env.step(action.item())
            done = terminated or truncated

            self.buffer.store(obs, action.item(), reward, done, log_prob.item(), value.item())

            obs = next_obs
            ep_ret += reward
            ep_len += 1

            if done:
                print(f"Episode return: {ep_ret}, length: {ep_len}")
                obs, _ = self.env.reset()
                ep_ret, ep_len = 0, 0

        with torch.no_grad():
            obs_tensor = torch.as_tensor(np.array(obs), dtype=torch.float32, device=self.device)
            _, _, last_value = self.model.get_action(obs_tensor)
        self.buffer.finish_path(last_value.item(), self.gamma, self.lam)


    def update(self):
        obs_buf, actions, old_log_probs, returns, advantages = self.buffer.get()

        obs_buf = torch.tensor(obs_buf, dtype=torch.float32, device=self.device)
        actions = torch.tensor(actions, dtype=torch.int64, device=self.device)
        old_log_probs = torch.tensor(old_log_probs, dtype=torch.float32, device=self.device)
        returns = torch.tensor(returns, dtype=torch.float32, device=self.device)
        advantages = torch.tensor(advantages, dtype=torch.float32, device=self.device)

        dataset = torch.utils.data.TensorDataset(obs_buf, actions, old_log_probs, returns, advantages)
        loader = torch.utils.data.DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        for _ in range(self.epochs):
            for batch in loader:
                b_obs, b_actions, b_old_log_probs, b_returns, b_advantages = batch
                log_probs, entropy, values = self.model.evaluate_actions(b_obs, b_actions)

                ratio = torch.exp(log_probs - b_old_log_probs)
                surr1 = ratio * b_advantages
                surr2 = torch.clamp(ratio, 1.0 - self.clip_ratio, 1.0 + self.clip_ratio) * b_advantages
                policy_loss = -torch.min(surr1, surr2).mean()

                value_loss = F.mse_loss(values.squeeze(-1), b_returns)
                entropy_loss = -entropy.mean()

                loss = policy_loss + self.vf_coef * value_loss + self.ent_coef * entropy_loss

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.optimizer.step()

    def train(self):
        steps = 0
        while steps < self.total_timesteps:
            self.collect_rollouts()
            self.update()
            steps += self.rollout_steps

if __name__ == "__main__":
    agent = PPOAgent(env_name='CartPole-v1')
    agent.train()
