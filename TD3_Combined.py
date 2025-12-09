"""
Combined TD3 Training: Hyperparameter Search + Full Training with delta_t=120
"""

import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import TD3
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import BaseCallback
import itertools
import json
from datetime import datetime
from gym_train import CellEnv, DictToBoxWrapper


class RewardLoggingCallback(BaseCallback):
    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.episode_rewards = []
        self.episode_numbers = []
        self.episode_lengths = []
        self.episode_count = 0
        
    def _on_step(self) -> bool:
        for info in self.locals.get('infos', []):
            if 'episode' in info:
                self.episode_count += 1
                self.episode_rewards.append(float(info['episode']['r']))
                self.episode_numbers.append(self.episode_count)
                self.episode_lengths.append(int(info['episode']['l']))
        return True
    
    def save_data(self, filename_prefix):
        np.save(f"{filename_prefix}_episodes.npy", np.array(self.episode_numbers))
        np.save(f"{filename_prefix}_rewards.npy", np.array(self.episode_rewards))
        np.save(f"{filename_prefix}_lengths.npy", np.array(self.episode_lengths))


def hyperparameter_search(delta_t=120):
    hyperparams = {
        'learning_rate': [1e-4, 3e-4, 1e-3],
        'batch_size': [128, 256, 512],
        'gamma': [0.95, 0.99, 0.995],
        'tau': [0.005, 0.01, 0.02],
        'policy_delay': [2, 4]
    }
    
    keys = list(hyperparams.keys())
    values = list(hyperparams.values())
    combinations = list(itertools.product(*values))
    
    results = []
    env_fn = lambda: CellEnv(n_cells=5, delta_t=delta_t, max_time=86400)
    
    for idx, combo in enumerate(combinations):
        config = dict(zip(keys, combo))
        
        vec_env = make_vec_env(lambda: DictToBoxWrapper(env_fn()), n_envs=6)
        
        model = TD3(
            "MlpPolicy", 
            vec_env, 
            learning_rate=config['learning_rate'],
            buffer_size=100000,
            batch_size=config['batch_size'],
            tau=config['tau'],
            gamma=config['gamma'],
            policy_delay=config['policy_delay'],
            verbose=0
        )
        
        callback = RewardLoggingCallback()
        model.learn(total_timesteps=200000, callback=callback)
        
        final_10_reward = np.mean(callback.episode_rewards[-10:]) if len(callback.episode_rewards) >= 10 else np.mean(callback.episode_rewards)
        final_20_reward = np.mean(callback.episode_rewards[-20:]) if len(callback.episode_rewards) >= 20 else np.mean(callback.episode_rewards)
        max_reward = np.max(callback.episode_rewards)
        std_reward = np.std(callback.episode_rewards[-20:]) if len(callback.episode_rewards) >= 20 else np.std(callback.episode_rewards)
        
        result = {
            **config,
            'final_10_avg': final_10_reward,
            'final_20_avg': final_20_reward,
            'max_reward': max_reward,
            'std_reward': std_reward,
            'total_episodes': callback.episode_count
        }
        results.append(result)
        
        vec_env.close()
    
    with open('td3_hyperparam_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    best_config = max(results, key=lambda x: x['final_20_avg'])
    
    return best_config, results


def train_final_model(best_config, delta_t=120, total_timesteps=6000000):
    env_fn = lambda: CellEnv(n_cells=5, delta_t=delta_t, max_time=86400)
    vec_env = make_vec_env(lambda: DictToBoxWrapper(env_fn()), n_envs=6)
    
    callback = RewardLoggingCallback(verbose=1)
    
    model = TD3(
        "MlpPolicy",
        vec_env,
        learning_rate=best_config['learning_rate'],
        buffer_size=100000,
        batch_size=best_config['batch_size'],
        tau=best_config['tau'],
        gamma=best_config['gamma'],
        policy_delay=best_config['policy_delay'],
        verbose=1
    )
    
    model.learn(total_timesteps=total_timesteps, callback=callback, progress_bar=True)
    model.save("td3_dt120_6M")
    callback.save_data("td3_dt120_6M")
    
    with open("td3_dt120_config.json", "w") as f:
        json.dump(best_config, f, indent=2)
    
    vec_env.close()
    
    return model, callback


def plot_learning_curve(callback, filename="td3_dt120_learning.png"):
    episodes = np.array(callback.episode_numbers)
    rewards = np.array(callback.episode_rewards)
    
    fig, ax = plt.subplots(figsize=(16, 8))
    ax.plot(episodes, rewards, alpha=0.75, linewidth=0.5, color='steelblue', label='Episode Reward')
    
    window = 50
    if len(rewards) >= window:
        moving_avg = np.convolve(rewards, np.ones(window)/window, mode='valid')
        ax.plot(episodes[window-1:], moving_avg, linewidth=2.5, color='red', label='50-Ep Moving Avg')
    
    ax.set_xlabel('Episode', fontsize=13, fontweight='bold')
    ax.set_ylabel('Reward', fontsize=13, fontweight='bold')
    ax.set_title(f'TD3 Learning (delta_t=120, {len(episodes)} episodes)', fontsize=15, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(filename, dpi=200, bbox_inches='tight')
    plt.close()


def evaluate_tracking(model, delta_t=120, n_episodes=64, filename="td3_dt120_tracking.png"):
    env_fn = lambda: CellEnv(n_cells=5, delta_t=delta_t, max_time=86400)
    
    all_f_t = []
    all_fstar_t = []
    all_times = []
    tracking_errors = []
    
    for ep in range(n_episodes):
        env = DictToBoxWrapper(env_fn())
        obs, info = env.reset()
        done = False
        
        ep_f_t = []
        ep_fstar_t = []
        ep_times = []
        
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            if 'f_t' in info and 'fstar_t' in info:
                ep_f_t.append(info['f_t'])
                ep_fstar_t.append(info['fstar_t'])
                ep_times.append(info['time'])
        
        if len(ep_f_t) > 0:
            tracking_errors.append(np.mean(np.abs(np.array(ep_f_t) - np.array(ep_fstar_t))))
        
        all_f_t.append(ep_f_t)
        all_fstar_t.append(ep_fstar_t)
        all_times.append(ep_times)
        env.close()
    
    max_steps = max(len(ep) for ep in all_f_t)
    avg_f_t = []
    avg_fstar_t = []
    avg_times = []
    
    for step in range(max_steps):
        step_f_t = [ep[step] for ep in all_f_t if step < len(ep)]
        step_fstar_t = [ep[step] for ep in all_fstar_t if step < len(ep)]
        step_times = [ep[step] for ep in all_times if step < len(ep)]
        
        if step_f_t:
            avg_f_t.append(np.mean(step_f_t))
            avg_fstar_t.append(np.mean(step_fstar_t))
            avg_times.append(np.mean(step_times))
    
    np.save("td3_dt120_f_t.npy", avg_f_t)
    np.save("td3_dt120_fstar_t.npy", avg_fstar_t)
    np.save("td3_dt120_times.npy", avg_times)
    np.save("td3_dt120_errors.npy", tracking_errors)
    
    mean_err = np.mean(tracking_errors)
    std_err = np.std(tracking_errors)
    
    fig, ax = plt.subplots(figsize=(16, 8))
    ax.plot(avg_times, avg_f_t, label='f_t (TD3)', linewidth=2.5, color='blue')
    ax.plot(avg_times, avg_fstar_t, label='f*_t (target)', linewidth=2.5, linestyle='--', color='red')
    ax.set_xlabel('Time (seconds)', fontsize=13, fontweight='bold')
    ax.set_ylabel('Order Parameter', fontsize=13, fontweight='bold')
    ax.set_title('TD3 (delta_t=120): Order Parameter Tracking (64 episodes)', fontsize=16, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(filename, dpi=200, bbox_inches='tight')
    plt.close()
    
    return mean_err, std_err


def plot_hyperparameter_analysis(results, filename="td3_hyperparameter_analysis.png"):
    learning_rates = [r['learning_rate'] for r in results]
    batch_sizes = [r['batch_size'] for r in results]
    gammas = [r['gamma'] for r in results]
    taus = [r['tau'] for r in results]
    policy_delays = [r['policy_delay'] for r in results]
    final_rewards = [r['final_20_avg'] for r in results]
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('TD3 Hyperparameter Analysis', fontsize=16, fontweight='bold')
    
    ax = axes[0, 0]
    lr_unique = sorted(set(learning_rates))
    lr_rewards = {lr: [] for lr in lr_unique}
    for r in results:
        lr_rewards[r['learning_rate']].append(r['final_20_avg'])
    lr_means = [np.mean(lr_rewards[lr]) for lr in lr_unique]
    lr_stds = [np.std(lr_rewards[lr]) for lr in lr_unique]
    ax.errorbar(range(len(lr_unique)), lr_means, yerr=lr_stds, marker='o', capsize=5, linewidth=2)
    ax.set_xticks(range(len(lr_unique)))
    ax.set_xticklabels([f'{lr:.0e}' for lr in lr_unique])
    ax.set_xlabel('Learning Rate', fontsize=11)
    ax.set_ylabel('Final 20-ep Avg Reward', fontsize=11)
    ax.set_title('Effect of Learning Rate', fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    ax = axes[0, 1]
    bs_unique = sorted(set(batch_sizes))
    bs_rewards = {bs: [] for bs in bs_unique}
    for r in results:
        bs_rewards[r['batch_size']].append(r['final_20_avg'])
    bs_means = [np.mean(bs_rewards[bs]) for bs in bs_unique]
    bs_stds = [np.std(bs_rewards[bs]) for bs in bs_unique]
    ax.errorbar(bs_unique, bs_means, yerr=bs_stds, marker='o', capsize=5, linewidth=2)
    ax.set_xlabel('Batch Size', fontsize=11)
    ax.set_ylabel('Final 20-ep Avg Reward', fontsize=11)
    ax.set_title('Effect of Batch Size', fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    ax = axes[0, 2]
    gamma_unique = sorted(set(gammas))
    gamma_rewards = {g: [] for g in gamma_unique}
    for r in results:
        gamma_rewards[r['gamma']].append(r['final_20_avg'])
    gamma_means = [np.mean(gamma_rewards[g]) for g in gamma_unique]
    gamma_stds = [np.std(gamma_rewards[g]) for g in gamma_unique]
    ax.errorbar(gamma_unique, gamma_means, yerr=gamma_stds, marker='o', capsize=5, linewidth=2)
    ax.set_xlabel('Gamma (Discount Factor)', fontsize=11)
    ax.set_ylabel('Final 20-ep Avg Reward', fontsize=11)
    ax.set_title('Effect of Gamma', fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    ax = axes[1, 0]
    tau_unique = sorted(set(taus))
    tau_rewards = {t: [] for t in tau_unique}
    for r in results:
        tau_rewards[r['tau']].append(r['final_20_avg'])
    tau_means = [np.mean(tau_rewards[t]) for t in tau_unique]
    tau_stds = [np.std(tau_rewards[t]) for t in tau_unique]
    ax.errorbar(tau_unique, tau_means, yerr=tau_stds, marker='o', capsize=5, linewidth=2)
    ax.set_xlabel('Tau (Soft Update)', fontsize=11)
    ax.set_ylabel('Final 20-ep Avg Reward', fontsize=11)
    ax.set_title('Effect of Tau', fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    ax = axes[1, 1]
    pd_unique = sorted(set(policy_delays))
    pd_rewards = {pd: [] for pd in pd_unique}
    for r in results:
        pd_rewards[r['policy_delay']].append(r['final_20_avg'])
    pd_means = [np.mean(pd_rewards[pd]) for pd in pd_unique]
    pd_stds = [np.std(pd_rewards[pd]) for pd in pd_unique]
    ax.errorbar(pd_unique, pd_means, yerr=pd_stds, marker='o', capsize=5, linewidth=2)
    ax.set_xlabel('Policy Delay', fontsize=11)
    ax.set_ylabel('Final 20-ep Avg Reward', fontsize=11)
    ax.set_title('Effect of Policy Delay', fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    ax = axes[1, 2]
    top_10 = sorted(results, key=lambda x: x['final_20_avg'], reverse=True)[:10]
    config_labels = [f"Config {i+1}" for i in range(len(top_10))]
    rewards_top = [r['final_20_avg'] for r in top_10]
    ax.barh(range(len(top_10)), rewards_top, color='steelblue')
    ax.set_yticks(range(len(top_10)))
    ax.set_yticklabels(config_labels)
    ax.set_xlabel('Final 20-ep Avg Reward', fontsize=11)
    ax.set_title('Top 10 Configurations', fontweight='bold')
    ax.grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()


def main():
    best_config, all_results = hyperparameter_search(delta_t=120)
    plot_hyperparameter_analysis(all_results)
    model, callback = train_final_model(best_config, delta_t=120, total_timesteps=6000000)
    plot_learning_curve(callback)
    mean_err, std_err = evaluate_tracking(model, delta_t=120, n_episodes=64)


if __name__ == "__main__":
    main()
