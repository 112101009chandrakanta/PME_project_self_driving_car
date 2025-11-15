"""
Proximal Policy Optimization (PPO) Agent for Continuous Control
Implements the PPO algorithm with actor-critic architecture
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
import numpy as np
from typing import Tuple

class ActorCritic(nn.Module):
    """Actor-Critic network for PPO"""
    
    def __init__(self, state_dim: int, action_dim: int, 
                 hidden_dims: Tuple[int, ...] = (256, 256)):
        super(ActorCritic, self).__init__()
        
        # Shared feature extractor
        shared_layers = []
        prev_dim = state_dim
        for hidden_dim in hidden_dims[:-1]:
            shared_layers.append(nn.Linear(prev_dim, hidden_dim))
            shared_layers.append(nn.Tanh())
            prev_dim = hidden_dim
        self.shared = nn.Sequential(*shared_layers)
        
        # Actor (policy) network
        self.actor_mean = nn.Sequential(
            nn.Linear(prev_dim, hidden_dims[-1]),
            nn.Tanh(),
            nn.Linear(hidden_dims[-1], action_dim),
            nn.Tanh()  # Actions in [-1, 1]
        )
        
        self.actor_log_std = nn.Parameter(torch.zeros(action_dim))
        
        # Critic (value) network
        self.critic = nn.Sequential(
            nn.Linear(prev_dim, hidden_dims[-1]),
            nn.Tanh(),
            nn.Linear(hidden_dims[-1], 1)
        )
    
    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        shared_features = self.shared(state)
        return self.actor_mean(shared_features), self.critic(shared_features)
    
    def get_action(self, state: torch.Tensor, deterministic: bool = False):
        """Sample action from policy"""
        mean, _ = self.forward(state)
        
        if deterministic:
            return mean
        
        std = torch.exp(self.actor_log_std)
        dist = Normal(mean, std)
        action = dist.sample()
        action_log_prob = dist.log_prob(action).sum(dim=-1, keepdim=True)
        
        return action, action_log_prob
    
    def evaluate_actions(self, state: torch.Tensor, action: torch.Tensor):
        """Evaluate actions for PPO update"""
        mean, value = self.forward(state)
        std = torch.exp(self.actor_log_std)
        dist = Normal(mean, std)
        
        action_log_prob = dist.log_prob(action).sum(dim=-1, keepdim=True)
        entropy = dist.entropy().sum(dim=-1, keepdim=True)
        
        return action_log_prob, value, entropy

class PPOMemory:
    """Memory buffer for PPO rollouts"""
    
    def __init__(self):
        self.states = []
        self.actions = []
        self.log_probs = []
        self.rewards = []
        self.dones = []
        self.values = []
    
    def store(self, state, action, log_prob, reward, done, value):
        self.states.append(state)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.dones.append(done)
        self.values.append(value)
    
    def clear(self):
        self.states.clear()
        self.actions.clear()
        self.log_probs.clear()
        self.rewards.clear()
        self.dones.clear()
        self.values.clear()
    
    def get(self):
        return (np.array(self.states), np.array(self.actions),
                np.array(self.log_probs), np.array(self.rewards),
                np.array(self.dones), np.array(self.values))

class PPOAgent:
    """PPO Agent for continuous control"""
    
    def __init__(self, state_dim: int, action_dim: int,
                 lr: float = 3e-4, gamma: float = 0.99,
                 gae_lambda: float = 0.95, clip_epsilon: float = 0.2,
                 value_coef: float = 0.5, entropy_coef: float = 0.01,
                 ppo_epochs: int = 10, mini_batch_size: int = 64,
                 max_grad_norm: float = 0.5, device: str = 'cuda'):
        
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.action_dim = action_dim
        
        # Networks
        self.actor_critic = ActorCritic(state_dim, action_dim).to(self.device)
        self.optimizer = optim.Adam(self.actor_critic.parameters(), lr=lr)
        
        # Hyperparameters
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.ppo_epochs = ppo_epochs
        self.mini_batch_size = mini_batch_size
        self.max_grad_norm = max_grad_norm
        
        # Memory
        self.memory = PPOMemory()
    
    def select_action(self, state: np.ndarray, training: bool = True) -> np.ndarray:
        """Select action from policy"""
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            if training:
                action, log_prob = self.actor_critic.get_action(state_tensor)
                _, value = self.actor_critic.forward(state_tensor)
                
                # Store in memory for later update
                self.memory.store(state, action.cpu().numpy()[0],
                                log_prob.cpu().numpy()[0], 0, False,
                                value.cpu().numpy()[0])
                return action.cpu().numpy()[0]
            else:
                action = self.actor_critic.get_action(state_tensor, deterministic=True)
                return action.cpu().numpy()[0]
    
    def store_reward_done(self, reward: float, done: bool):
        """Update the last stored transition with reward and done flag"""
        if len(self.memory.rewards) > 0:
            self.memory.rewards[-1] = reward
            self.memory.dones[-1] = done
    
    def compute_gae(self, rewards, values, dones, next_value):
        """Compute Generalized Advantage Estimation"""
        advantages = []
        gae = 0
        
        for step in reversed(range(len(rewards))):
            if step == len(rewards) - 1:
                next_value_step = next_value
            else:
                next_value_step = values[step + 1]
            
            delta = rewards[step] + self.gamma * next_value_step * (1 - dones[step]) - values[step]
            gae = delta + self.gamma * self.gae_lambda * (1 - dones[step]) * gae
            advantages.insert(0, gae)
        
        advantages = np.array(advantages)
        returns = advantages + values
        
        return advantages, returns
    
    def train(self, next_state: np.ndarray) -> Tuple[float, float, float]:
        """Train the agent using collected rollouts"""
        if len(self.memory.states) == 0:
            return 0.0, 0.0, 0.0
        
        # Get data from memory
        states, actions, old_log_probs, rewards, dones, values = self.memory.get()
        
        # Compute next value for GAE
        next_state_tensor = torch.FloatTensor(next_state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            _, next_value = self.actor_critic.forward(next_state_tensor)
            next_value = next_value.cpu().numpy()[0, 0]
        
        # Compute advantages and returns
        advantages, returns = self.compute_gae(rewards, values.squeeze(), 
                                               dones, next_value)
        
        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # Convert to tensors
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.FloatTensor(actions).to(self.device)
        old_log_probs = torch.FloatTensor(old_log_probs).to(self.device)
        returns = torch.FloatTensor(returns).unsqueeze(1).to(self.device)
        advantages = torch.FloatTensor(advantages).unsqueeze(1).to(self.device)
        
        # PPO update
        total_policy_loss = 0
        total_value_loss = 0
        total_entropy = 0
        num_updates = 0
        
        for _ in range(self.ppo_epochs):
            # Generate random mini-batches
            indices = np.random.permutation(len(states))
            
            for start in range(0, len(states), self.mini_batch_size):
                end = start + self.mini_batch_size
                batch_indices = indices[start:end]
                
                batch_states = states[batch_indices]
                batch_actions = actions[batch_indices]
                batch_old_log_probs = old_log_probs[batch_indices]
                batch_returns = returns[batch_indices]
                batch_advantages = advantages[batch_indices]
                
                # Evaluate actions
                log_probs, values, entropy = self.actor_critic.evaluate_actions(
                    batch_states, batch_actions)
                
                # Compute policy loss
                ratio = torch.exp(log_probs - batch_old_log_probs)
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 
                                   1 + self.clip_epsilon) * batch_advantages
                policy_loss = -torch.min(surr1, surr2).mean()
                
                # Compute value loss
                value_loss = nn.MSELoss()(values, batch_returns)
                
                # Compute total loss
                loss = (policy_loss + self.value_coef * value_loss - 
                       self.entropy_coef * entropy.mean())
                
                # Update network
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.actor_critic.parameters(),
                                              self.max_grad_norm)
                self.optimizer.step()
                
                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_entropy += entropy.mean().item()
                num_updates += 1
        
        # Clear memory
        self.memory.clear()
        
        return (total_policy_loss / num_updates,
                total_value_loss / num_updates,
                total_entropy / num_updates)
    
    def save(self, filepath: str):
        """Save model"""
        torch.save({
            'actor_critic': self.actor_critic.state_dict(),
            'optimizer': self.optimizer.state_dict()
        }, filepath)
    
    def load(self, filepath: str):
        """Load model"""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.actor_critic.load_state_dict(checkpoint['actor_critic'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])