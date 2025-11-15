"""
Main Training Script for Self-Driving Car RL Agents
Supports DQN, PPO, DDPG, and SAC algorithms
"""

import argparse
import os
import numpy as np
import torch
from datetime import datetime
import json
from tqdm import tqdm

from environment import HighwayEnv
from dqn_agent import DQNAgent
from ppo_agent import PPOAgent
from ddpg_agent import DDPGAgent
from sac_agent import SACAgent
from utils import plot_training_curves, save_metrics

def train_dqn(env, agent, num_episodes, save_dir, render_freq=50):
    """Train DQN agent"""
    print("Training DQN Agent...")
    episode_rewards = []
    episode_lengths = []
    episode_collisions = []
    episode_overtakes = []
    losses = []
    
    for episode in tqdm(range(num_episodes)):
        state, _ = env.reset()
        episode_reward = 0
        episode_length = 0
        done = False
        
        while not done:
            # Select and perform action
            action = agent.select_action(state, training=True)
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            # Store transition
            agent.store_transition(state, action, reward, next_state, done)
            
            # Train agent
            loss = agent.train()
            if loss > 0:
                losses.append(loss)
            
            state = next_state
            episode_reward += reward
            episode_length += 1
            
            # Render occasionally
            if episode % render_freq == 0:
                env.render()
        
        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)
        episode_collisions.append(info['collision_count'])
        episode_overtakes.append(info['overtake_count'])
        
        # Print progress
        if (episode + 1) % 10 == 0:
            avg_reward = np.mean(episode_rewards[-10:])
            avg_loss = np.mean(losses[-100:]) if losses else 0
            print(f"\nEpisode {episode+1}/{num_episodes}")
            print(f"Avg Reward: {avg_reward:.2f}, Avg Loss: {avg_loss:.4f}")
            print(f"Epsilon: {agent.epsilon:.3f}, Collisions: {info['collision_count']}")
        
        # Save checkpoint
        if (episode + 1) % 100 == 0:
            agent.save(os.path.join(save_dir, f'dqn_checkpoint_{episode+1}.pth'))
    
    return {
        'rewards': episode_rewards,
        'lengths': episode_lengths,
        'collisions': episode_collisions,
        'overtakes': episode_overtakes,
        'losses': losses
    }

def train_ppo(env, agent, num_episodes, save_dir, rollout_length=2048, render_freq=50):
    """Train PPO agent"""
    print("Training PPO Agent...")
    episode_rewards = []
    episode_lengths = []
    episode_collisions = []
    episode_overtakes = []
    policy_losses = []
    value_losses = []
    
    for episode in tqdm(range(num_episodes)):
        state, _ = env.reset()
        episode_reward = 0
        episode_length = 0
        rollout_steps = 0
        
        while rollout_steps < rollout_length:
            # Select and perform action
            action = agent.select_action(state, training=True)
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            # Update memory with reward and done
            agent.store_reward_done(reward, done)
            
            state = next_state
            episode_reward += reward
            episode_length += 1
            rollout_steps += 1
            
            # Render occasionally
            if episode % render_freq == 0:
                env.render()
            
            if done:
                episode_rewards.append(episode_reward)
                episode_lengths.append(episode_length)
                episode_collisions.append(info['collision_count'])
                episode_overtakes.append(info['overtake_count'])
                
                state, _ = env.reset()
                episode_reward = 0
                episode_length = 0
        
        # Train agent
        policy_loss, value_loss, entropy = agent.train(state)
        policy_losses.append(policy_loss)
        value_losses.append(value_loss)
        
        # Print progress
        if (episode + 1) % 10 == 0:
            avg_reward = np.mean(episode_rewards[-10:]) if episode_rewards else 0
            print(f"\nEpisode {episode+1}/{num_episodes}")
            print(f"Avg Reward: {avg_reward:.2f}, Policy Loss: {policy_loss:.4f}")
            print(f"Value Loss: {value_loss:.4f}, Entropy: {entropy:.4f}")
        
        # Save checkpoint
        if (episode + 1) % 100 == 0:
            agent.save(os.path.join(save_dir, f'ppo_checkpoint_{episode+1}.pth'))
    
    return {
        'rewards': episode_rewards,
        'lengths': episode_lengths,
        'collisions': episode_collisions,
        'overtakes': episode_overtakes,
        'policy_losses': policy_losses,
        'value_losses': value_losses
    }

def train_ddpg(env, agent, num_episodes, save_dir, render_freq=50):
    """Train DDPG agent"""
    print("Training DDPG Agent...")
    episode_rewards = []
    episode_lengths = []
    episode_collisions = []
    episode_overtakes = []
    actor_losses = []
    critic_losses = []
    
    for episode in tqdm(range(num_episodes)):
        state, _ = env.reset()
        agent.reset_noise()
        episode_reward = 0
        episode_length = 0
        done = False
        
        # Decay noise
        noise_scale = max(0.1, 1.0 - episode / (num_episodes * 0.5))
        
        while not done:
            # Select and perform action
            action = agent.select_action(state, training=True, noise_scale=noise_scale)
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            # Store transition
            agent.store_transition(state, action, reward, next_state, done)
            
            # Train agent
            actor_loss, critic_loss = agent.train()
            if actor_loss > 0:
                actor_losses.append(actor_loss)
                critic_losses.append(critic_loss)
            
            state = next_state
            episode_reward += reward
            episode_length += 1
            
            # Render occasionally
            if episode % render_freq == 0:
                env.render()
        
        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)
        episode_collisions.append(info['collision_count'])
        episode_overtakes.append(info['overtake_count'])
        
        # Print progress
        if (episode + 1) % 10 == 0:
            avg_reward = np.mean(episode_rewards[-10:])
            avg_actor_loss = np.mean(actor_losses[-100:]) if actor_losses else 0
            avg_critic_loss = np.mean(critic_losses[-100:]) if critic_losses else 0
            print(f"\nEpisode {episode+1}/{num_episodes}")
            print(f"Avg Reward: {avg_reward:.2f}, Noise: {noise_scale:.3f}")
            print(f"Actor Loss: {avg_actor_loss:.4f}, Critic Loss: {avg_critic_loss:.4f}")
        
        # Save checkpoint
        if (episode + 1) % 100 == 0:
            agent.save(os.path.join(save_dir, f'ddpg_checkpoint_{episode+1}.pth'))
    
    return {
        'rewards': episode_rewards,
        'lengths': episode_lengths,
        'collisions': episode_collisions,
        'overtakes': episode_overtakes,
        'actor_losses': actor_losses,
        'critic_losses': critic_losses
    }

def train_sac(env, agent, num_episodes, save_dir, render_freq=50):
    """Train SAC agent"""
    print("Training SAC Agent...")
    episode_rewards = []
    episode_lengths = []
    episode_collisions = []
    episode_overtakes = []
    actor_losses = []
    critic_losses = []
    alpha_values = []
    
    for episode in tqdm(range(num_episodes)):
        state, _ = env.reset()
        episode_reward = 0
        episode_length = 0
        done = False
        
        while not done:
            # Select and perform action
            action = agent.select_action(state, training=True)
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            # Store transition
            agent.store_transition(state, action, reward, next_state, done)
            
            # Train agent
            actor_loss, critic_loss, alpha_loss, alpha = agent.train()
            if actor_loss > 0:
                actor_losses.append(actor_loss)
                critic_losses.append(critic_loss)
                alpha_values.append(alpha)
            
            state = next_state
            episode_reward += reward
            episode_length += 1
            
            # Render occasionally
            if episode % render_freq == 0:
                env.render()
        
        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)
        episode_collisions.append(info['collision_count'])
        episode_overtakes.append(info['overtake_count'])
        
        # Print progress
        if (episode + 1) % 10 == 0:
            avg_reward = np.mean(episode_rewards[-10:])
            avg_actor_loss = np.mean(actor_losses[-100:]) if actor_losses else 0
            avg_critic_loss = np.mean(critic_losses[-100:]) if critic_losses else 0
            current_alpha = alpha_values[-1] if alpha_values else 0
            print(f"\nEpisode {episode+1}/{num_episodes}")
            print(f"Avg Reward: {avg_reward:.2f}, Alpha: {current_alpha:.4f}")
            print(f"Actor Loss: {avg_actor_loss:.4f}, Critic Loss: {avg_critic_loss:.4f}")
        
        # Save checkpoint
        if (episode + 1) % 100 == 0:
            agent.save(os.path.join(save_dir, f'sac_checkpoint_{episode+1}.pth'))
    
    return {
        'rewards': episode_rewards,
        'lengths': episode_lengths,
        'collisions': episode_collisions,
        'overtakes': episode_overtakes,
        'actor_losses': actor_losses,
        'critic_losses': critic_losses,
        'alpha_values': alpha_values
    }

def main():
    parser = argparse.ArgumentParser(description='Train RL agents for self-driving car')
    parser.add_argument('--algorithm', type=str, default='ppo',
                       choices=['dqn', 'ppo', 'ddpg', 'sac'],
                       help='RL algorithm to use')
    parser.add_argument('--episodes', type=int, default=500,
                       help='Number of training episodes')
    parser.add_argument('--render', action='store_true',
                       help='Render environment during training')
    parser.add_argument('--render_freq', type=int, default=50,
                       help='Render every N episodes')
    parser.add_argument('--save_dir', type=str, default='checkpoints',
                       help='Directory to save checkpoints')
    parser.add_argument('--device', type=str, default='cuda',
                       choices=['cuda', 'cpu'], help='Device to use')
    
    args = parser.parse_args()
    
    # Create save directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = os.path.join(args.save_dir, f"{args.algorithm}_{timestamp}")
    os.makedirs(save_dir, exist_ok=True)
    
    # Create environment
    render_mode = 'human' if args.render else None
    env = HighwayEnv(render_mode=render_mode)
    
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    
    # Create agent
    if args.algorithm == 'dqn':
        agent = DQNAgent(state_dim, action_dim, device=args.device)
        metrics = train_dqn(env, agent, args.episodes, save_dir, args.render_freq)
    elif args.algorithm == 'ppo':
        agent = PPOAgent(state_dim, action_dim, device=args.device)
        metrics = train_ppo(env, agent, args.episodes, save_dir, 
                           render_freq=args.render_freq)
    elif args.algorithm == 'ddpg':
        agent = DDPGAgent(state_dim, action_dim, device=args.device)
        metrics = train_ddpg(env, agent, args.episodes, save_dir, args.render_freq)
    elif args.algorithm == 'sac':
        agent = SACAgent(state_dim, action_dim, device=args.device)
        metrics = train_sac(env, agent, args.episodes, save_dir, args.render_freq)
    
    # Save final model
    agent.save(os.path.join(save_dir, f'{args.algorithm}_final.pth'))
    
    # Save metrics
    save_metrics(metrics, save_dir, args.algorithm)
    
    # Plot training curves
    plot_training_curves(metrics, save_dir, args.algorithm)
    
    # Save training config
    config = vars(args)
    config['state_dim'] = state_dim
    config['action_dim'] = action_dim
    with open(os.path.join(save_dir, 'config.json'), 'w') as f:
        json.dump(config, f, indent=4)
    
    print(f"\nTraining complete! Models and plots saved to {save_dir}")
    env.close()

if __name__ == '__main__':
    main()