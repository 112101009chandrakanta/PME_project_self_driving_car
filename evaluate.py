"""
Evaluation Script for Trained RL Agents
Tests trained agents and generates performance metrics
"""

import argparse
import os
import numpy as np
import torch
import json
from tqdm import tqdm

from environment import HighwayEnv
from dqn_agent import DQNAgent
from ppo_agent import PPOAgent
from ddpg_agent import DDPGAgent
from sac_agent import SACAgent
from utils import plot_evaluation_results, save_evaluation_metrics

def evaluate_agent(env, agent, num_episodes=100, render=True):
    """Evaluate trained agent"""
    episode_rewards = []
    episode_lengths = []
    episode_collisions = []
    episode_overtakes = []
    episode_distances = []
    episode_lane_deviations = []
    
    for episode in tqdm(range(num_episodes)):
        state, _ = env.reset()
        episode_reward = 0
        done = False
        
        while not done:
            # Select action (no exploration)
            action = agent.select_action(state, training=False)
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            state = next_state
            episode_reward += reward
            
            if render:
                env.render()
        
        episode_rewards.append(episode_reward)
        episode_lengths.append(info.get('distance', 0) / agent.max_speed if hasattr(agent, 'max_speed') else 0)
        episode_collisions.append(info['collision_count'])
        episode_overtakes.append(info['overtake_count'])
        episode_distances.append(info['distance'])
        episode_lane_deviations.append(info['avg_lane_deviation'])
    
    # Calculate statistics
    results = {
        'mean_reward': np.mean(episode_rewards),
        'std_reward': np.std(episode_rewards),
        'mean_distance': np.mean(episode_distances),
        'std_distance': np.std(episode_distances),
        'mean_collisions': np.mean(episode_collisions),
        'collision_rate': np.sum(episode_collisions) / num_episodes,
        'mean_overtakes': np.mean(episode_overtakes),
        'mean_lane_deviation': np.mean(episode_lane_deviations),
        'success_rate': np.sum(np.array(episode_collisions) == 0) / num_episodes,
        'episode_rewards': episode_rewards,
        'episode_distances': episode_distances,
        'episode_collisions': episode_collisions,
        'episode_overtakes': episode_overtakes,
        'episode_lane_deviations': episode_lane_deviations
    }
    
    return results

def compare_algorithms(env, agents_dict, num_episodes=100):
    """Compare multiple trained algorithms"""
    results = {}
    
    for name, agent in agents_dict.items():
        print(f"\nEvaluating {name}...")
        results[name] = evaluate_agent(env, agent, num_episodes, render=False)
    
    # Print comparison table
    print("\n" + "="*80)
    print("ALGORITHM COMPARISON")
    print("="*80)
    print(f"{'Algorithm':<15} {'Avg Reward':<15} {'Success Rate':<15} {'Avg Overtakes':<15}")
    print("-"*80)
    
    for name, result in results.items():
        print(f"{name:<15} {result['mean_reward']:<15.2f} "
              f"{result['success_rate']*100:<14.1f}% {result['mean_overtakes']:<15.2f}")
    
    print("="*80)
    
    return results

def main():
    parser = argparse.ArgumentParser(description='Evaluate trained RL agents')
    parser.add_argument('--algorithm', type=str, required=True,
                       choices=['dqn', 'ppo', 'ddpg', 'sac', 'all'],
                       help='Algorithm to evaluate')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to checkpoint file or directory')
    parser.add_argument('--episodes', type=int, default=100,
                       help='Number of evaluation episodes')
    parser.add_argument('--render', action='store_true',
                       help='Render environment during evaluation')
    parser.add_argument('--save_dir', type=str, default='evaluation_results',
                       help='Directory to save evaluation results')
    parser.add_argument('--device', type=str, default='cuda',
                       choices=['cuda', 'cpu'], help='Device to use')
    
    args = parser.parse_args()
    
    # Create save directory
    os.makedirs(args.save_dir, exist_ok=True)
    
    # Create environment
    render_mode = 'human' if args.render else None
    env = HighwayEnv(render_mode=render_mode)
    
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    
    if args.algorithm == 'all':
        # Load and compare all algorithms
        agents_dict = {}
        
        for algo in ['dqn', 'ppo', 'ddpg', 'sac']:
            checkpoint_path = os.path.join(args.checkpoint, f'{algo}_final.pth')
            if os.path.exists(checkpoint_path):
                if algo == 'dqn':
                    agent = DQNAgent(state_dim, action_dim, device=args.device)
                elif algo == 'ppo':
                    agent = PPOAgent(state_dim, action_dim, device=args.device)
                elif algo == 'ddpg':
                    agent = DDPGAgent(state_dim, action_dim, device=args.device)
                elif algo == 'sac':
                    agent = SACAgent(state_dim, action_dim, device=args.device)
                
                agent.load(checkpoint_path)
                agents_dict[algo.upper()] = agent
                print(f"Loaded {algo.upper()} from {checkpoint_path}")
        
        results = compare_algorithms(env, agents_dict, args.episodes)
        
        # Save comparison results
        save_path = os.path.join(args.save_dir, 'algorithm_comparison.json')
        with open(save_path, 'w') as f:
            # Convert numpy arrays to lists for JSON serialization
            serializable_results = {}
            for name, result in results.items():
                serializable_results[name] = {
                    k: (v.tolist() if isinstance(v, np.ndarray) else v)
                    for k, v in result.items()
                }
            json.dump(serializable_results, f, indent=4)
        
        # Plot comparison
        plot_evaluation_results(results, args.save_dir, comparison=True)
        
    else:
        # Load single algorithm
        if args.algorithm == 'dqn':
            agent = DQNAgent(state_dim, action_dim, device=args.device)
        elif args.algorithm == 'ppo':
            agent = PPOAgent(state_dim, action_dim, device=args.device)
        elif args.algorithm == 'ddpg':
            agent = DDPGAgent(state_dim, action_dim, device=args.device)
        elif args.algorithm == 'sac':
            agent = SACAgent(state_dim, action_dim, device=args.device)
        
        agent.load(args.checkpoint)
        print(f"Loaded {args.algorithm.upper()} from {args.checkpoint}")
        
        # Evaluate
        results = evaluate_agent(env, agent, args.episodes, args.render)
        
        # Print results
        print("\n" + "="*80)
        print(f"{args.algorithm.upper()} EVALUATION RESULTS")
        print("="*80)
        print(f"Episodes: {args.episodes}")
        print(f"Mean Reward: {results['mean_reward']:.2f} ± {results['std_reward']:.2f}")
        print(f"Mean Distance: {results['mean_distance']:.2f} ± {results['std_distance']:.2f}")
        print(f"Success Rate: {results['success_rate']*100:.1f}%")
        print(f"Collision Rate: {results['collision_rate']*100:.1f}%")
        print(f"Mean Overtakes: {results['mean_overtakes']:.2f}")
        print(f"Mean Lane Deviation: {results['mean_lane_deviation']:.2f}")
        print("="*80)
        
        # Save results
        save_evaluation_metrics(results, args.save_dir, args.algorithm)
        plot_evaluation_results({args.algorithm.upper(): results}, 
                              args.save_dir, comparison=False)
    
    env.close()
    print(f"\nEvaluation complete! Results saved to {args.save_dir}")

if __name__ == '__main__':
    main()