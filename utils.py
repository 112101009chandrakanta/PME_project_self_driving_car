"""
Utility functions for plotting, logging, and metrics
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json
import os
from typing import Dict, List

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)

def moving_average(data: List[float], window: int = 50) -> np.ndarray:
    """Calculate moving average"""
    if len(data) < window:
        return np.array(data)
    return np.convolve(data, np.ones(window)/window, mode='valid')

def plot_training_curves(metrics: Dict, save_dir: str, algorithm: str):
    """Plot training curves"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(f'{algorithm.upper()} Training Curves', fontsize=16, fontweight='bold')
    
    # Plot rewards
    ax = axes[0, 0]
    rewards = metrics['rewards']
    ax.plot(rewards, alpha=0.3, label='Episode Reward')
    if len(rewards) > 50:
        ax.plot(moving_average(rewards, 50), linewidth=2, label='Moving Average (50)')
    ax.set_xlabel('Episode')
    ax.set_ylabel('Reward')
    ax.set_title('Episode Rewards')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot collisions and overtakes
    ax = axes[0, 1]
    ax.plot(metrics['collisions'], alpha=0.6, label='Collisions', color='red')
    ax.plot(metrics['overtakes'], alpha=0.6, label='Overtakes', color='green')
    ax.set_xlabel('Episode')
    ax.set_ylabel('Count')
    ax.set_title('Collisions and Overtakes')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot losses
    ax = axes[1, 0]
    if 'losses' in metrics:
        losses = metrics['losses']
        ax.plot(losses, alpha=0.3, label='Loss')
        if len(losses) > 50:
            ax.plot(moving_average(losses, 50), linewidth=2, label='Moving Average (50)')
        ax.set_xlabel('Training Step')
        ax.set_ylabel('Loss')
        ax.set_title('Training Loss')
        ax.legend()
    elif 'policy_losses' in metrics:
        policy_losses = metrics['policy_losses']
        value_losses = metrics['value_losses']
        ax.plot(policy_losses, alpha=0.6, label='Policy Loss')
        ax.plot(value_losses, alpha=0.6, label='Value Loss')
        ax.set_xlabel('Update')
        ax.set_ylabel('Loss')
        ax.set_title('Policy and Value Losses')
        ax.legend()
    elif 'actor_losses' in metrics:
        actor_losses = metrics['actor_losses']
        critic_losses = metrics['critic_losses']
        if len(actor_losses) > 100:
            ax.plot(moving_average(actor_losses, 100), label='Actor Loss')
            ax.plot(moving_average(critic_losses, 100), label='Critic Loss')
        else:
            ax.plot(actor_losses, alpha=0.6, label='Actor Loss')
            ax.plot(critic_losses, alpha=0.6, label='Critic Loss')
        ax.set_xlabel('Training Step')
        ax.set_ylabel('Loss')
        ax.set_title('Actor and Critic Losses')
        ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot episode lengths
    ax = axes[1, 1]
    lengths = metrics['lengths']
    ax.plot(lengths, alpha=0.3, label='Episode Length')
    if len(lengths) > 50:
        ax.plot(moving_average(lengths, 50), linewidth=2, label='Moving Average (50)')
    ax.set_xlabel('Episode')
    ax.set_ylabel('Steps')
    ax.set_title('Episode Lengths')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'{algorithm}_training_curves.png'), dpi=300)
    plt.close()
    print(f"Training curves saved to {save_dir}")

def plot_evaluation_results(results: Dict, save_dir: str, comparison: bool = False):
    """Plot evaluation results"""
    if comparison:
        # Comparison plot
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Algorithm Comparison', fontsize=16, fontweight='bold')
        
        algorithms = list(results.keys())
        
        # Mean rewards comparison
        ax = axes[0, 0]
        mean_rewards = [results[algo]['mean_reward'] for algo in algorithms]
        std_rewards = [results[algo]['std_reward'] for algo in algorithms]
        x_pos = np.arange(len(algorithms))
        ax.bar(x_pos, mean_rewards, yerr=std_rewards, capsize=5, alpha=0.7)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(algorithms)
        ax.set_ylabel('Mean Reward')
        ax.set_title('Average Episode Reward')
        ax.grid(True, alpha=0.3, axis='y')
        
        # Success rate comparison
        ax = axes[0, 1]
        success_rates = [results[algo]['success_rate'] * 100 for algo in algorithms]
        ax.bar(x_pos, success_rates, alpha=0.7, color='green')
        ax.set_xticks(x_pos)
        ax.set_xticklabels(algorithms)
        ax.set_ylabel('Success Rate (%)')
        ax.set_title('Success Rate (No Collisions)')
        ax.grid(True, alpha=0.3, axis='y')
        
        # Mean overtakes comparison
        ax = axes[1, 0]
        mean_overtakes = [results[algo]['mean_overtakes'] for algo in algorithms]
        ax.bar(x_pos, mean_overtakes, alpha=0.7, color='blue')
        ax.set_xticks(x_pos)
        ax.set_xticklabels(algorithms)
        ax.set_ylabel('Mean Overtakes')
        ax.set_title('Average Overtakes per Episode')
        ax.grid(True, alpha=0.3, axis='y')
        
        # Mean lane deviation comparison
        ax = axes[1, 1]
        mean_deviations = [results[algo]['mean_lane_deviation'] for algo in algorithms]
        ax.bar(x_pos, mean_deviations, alpha=0.7, color='orange')
        ax.set_xticks(x_pos)
        ax.set_xticklabels(algorithms)
        ax.set_ylabel('Mean Lane Deviation')
        ax.set_title('Average Lane Deviation')
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'algorithm_comparison.png'), dpi=300)
        plt.close()
        
    else:
        # Single algorithm evaluation
        algo_name = list(results.keys())[0]
        result = results[algo_name]
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle(f'{algo_name} Evaluation Results', fontsize=16, fontweight='bold')
        
        # Reward distribution
        ax = axes[0, 0]
        ax.hist(result['episode_rewards'], bins=30, alpha=0.7, edgecolor='black')
        ax.axvline(result['mean_reward'], color='red', linestyle='--', 
                   linewidth=2, label=f"Mean: {result['mean_reward']:.2f}")
        ax.set_xlabel('Episode Reward')
        ax.set_ylabel('Frequency')
        ax.set_title('Reward Distribution')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
        
        # Distance over episodes
        ax = axes[0, 1]
        ax.plot(result['episode_distances'], alpha=0.7)
        ax.axhline(result['mean_distance'], color='red', linestyle='--', 
                   linewidth=2, label=f"Mean: {result['mean_distance']:.2f}")
        ax.set_xlabel('Episode')
        ax.set_ylabel('Distance Traveled')
        ax.set_title('Distance per Episode')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Collision analysis
        ax = axes[1, 0]
        collision_counts = np.bincount(result['episode_collisions'])
        ax.bar(range(len(collision_counts)), collision_counts, alpha=0.7, color='red')
        ax.set_xlabel('Number of Collisions')
        ax.set_ylabel('Frequency')
        ax.set_title('Collision Distribution')
        ax.grid(True, alpha=0.3, axis='y')
        
        # Overtakes distribution
        ax = axes[1, 1]
        ax.hist(result['episode_overtakes'], bins=20, alpha=0.7, 
                color='green', edgecolor='black')
        ax.axvline(result['mean_overtakes'], color='darkgreen', linestyle='--',
                   linewidth=2, label=f"Mean: {result['mean_overtakes']:.2f}")
        ax.set_xlabel('Number of Overtakes')
        ax.set_ylabel('Frequency')
        ax.set_title('Overtake Distribution')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f'{algo_name}_evaluation.png'), dpi=300)
        plt.close()
    
    print(f"Evaluation plots saved to {save_dir}")

def save_metrics(metrics: Dict, save_dir: str, algorithm: str):
    """Save training metrics to JSON"""
    # Convert numpy arrays to lists for JSON serialization
    serializable_metrics = {}
    for key, value in metrics.items():
        if isinstance(value, (list, np.ndarray)):
            serializable_metrics[key] = (value.tolist() if isinstance(value, np.ndarray) 
                                        else value)
        else:
            serializable_metrics[key] = value
    
    # Add summary statistics
    if 'rewards' in metrics:
        serializable_metrics['summary'] = {
            'mean_reward': float(np.mean(metrics['rewards'])),
            'std_reward': float(np.std(metrics['rewards'])),
            'max_reward': float(np.max(metrics['rewards'])),
            'min_reward': float(np.min(metrics['rewards'])),
            'final_avg_reward': float(np.mean(metrics['rewards'][-10:])),
            'total_collisions': int(np.sum(metrics['collisions'])),
            'total_overtakes': int(np.sum(metrics['overtakes']))
        }
    
    filepath = os.path.join(save_dir, f'{algorithm}_metrics.json')
    with open(filepath, 'w') as f:
        json.dump(serializable_metrics, f, indent=4)
    
    print(f"Metrics saved to {filepath}")

def save_evaluation_metrics(results: Dict, save_dir: str, algorithm: str):
    """Save evaluation metrics to JSON"""
    # Convert numpy arrays to lists
    serializable_results = {}
    for key, value in results.items():
        if isinstance(value, (list, np.ndarray)):
            serializable_results[key] = (value.tolist() if isinstance(value, np.ndarray)
                                        else value)
        else:
            serializable_results[key] = value
    
    filepath = os.path.join(save_dir, f'{algorithm}_evaluation.json')
    with open(filepath, 'w') as f:
        json.dump(serializable_results, f, indent=4)
    
    print(f"Evaluation metrics saved to {filepath}")

def create_comparison_table(results: Dict, save_dir: str):
    """Create a markdown table comparing algorithms"""
    algorithms = list(results.keys())
    
    markdown = "# Algorithm Comparison\n\n"
    markdown += "| Algorithm | Mean Reward | Std Reward | Success Rate | Mean Overtakes | Mean Lane Deviation |\n"
    markdown += "|-----------|-------------|------------|--------------|----------------|---------------------|\n"
    
    for algo in algorithms:
        r = results[algo]
        markdown += f"| {algo} | {r['mean_reward']:.2f} | {r['std_reward']:.2f} | "
        markdown += f"{r['success_rate']*100:.1f}% | {r['mean_overtakes']:.2f} | "
        markdown += f"{r['mean_lane_deviation']:.2f} |\n"
    
    filepath = os.path.join(save_dir, 'comparison_table.md')
    with open(filepath, 'w') as f:
        f.write(markdown)
    
    print(f"Comparison table saved to {filepath}")