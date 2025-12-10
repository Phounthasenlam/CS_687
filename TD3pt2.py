"""
Combined TD3 Training: Hyperparameter Search + Full Training with delta_t=120
Modified to store data in variables instead of saving to files
"""

import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import TD3
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import BaseCallback
import itertools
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


def hyperparameter_search(delta_t=120):
    """
    Returns:
        best_config: dict with best hyperparameters
        all_results: list of dicts with all results
    """
    hyperparams = {
        'learning_rate': [1e-4, 3e-4, 1e-3],
        'batch_size': [128, 256, 512],
        'tau': [0.005, 0.01, 0.02],
        'policy_delay': [2, 4]
    }
    
    # Fixed gamma value (not searched)
    fixed_gamma = 1.0
    
    keys = list(hyperparams.keys())
    values = list(hyperparams.values())
    combinations = list(itertools.product(*values))
    
    results = []
    env_fn = lambda: CellEnv(n_cells=5, delta_t=delta_t, max_time=86400)
    
    print(f"Starting hyperparameter search with {len(combinations)} combinations...")
    
    for idx, combo in enumerate(combinations):
        config = dict(zip(keys, combo))
        
        print(f"\n[{idx+1}/{len(combinations)}] Testing config: {config}")
        
        vec_env = make_vec_env(lambda: DictToBoxWrapper(env_fn()), n_envs=6)
        
        model = TD3(
            "MlpPolicy", 
            vec_env, 
            learning_rate=config['learning_rate'],
            buffer_size=100000,
            batch_size=config['batch_size'],
            tau=config['tau'],
            gamma=fixed_gamma,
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
            'gamma': fixed_gamma,  # Add fixed gamma to results
            'final_10_avg': final_10_reward,
            'final_20_avg': final_20_reward,
            'max_reward': max_reward,
            'std_reward': std_reward,
            'total_episodes': callback.episode_count
        }
        results.append(result)
        
        print(f"  Final 20-ep avg: {final_20_reward:.4f}")
        
        vec_env.close()
    
    best_config = max(results, key=lambda x: x['final_20_avg'])
    print(f"\nBest config: {best_config}")
    
    return best_config, results


def train_final_model(best_config, delta_t=120, total_timesteps=6000000):
    """
    Returns:
        model: trained TD3 model
        callback: RewardLoggingCallback with training data
    """
    print("\nStarting final model training...")
    print(f"Config: {best_config}")
    print(f"Total timesteps: {total_timesteps}")
    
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
    
    vec_env.close()
    
    print(f"\nTraining complete!")
    print(f"Total episodes: {callback.episode_count}")
    print(f"Final 100-ep avg: {np.mean(callback.episode_rewards[-100:]):.6f}")
    
    return model, callback


def plot_learning_curve(callback, show_plot=True):
    """
    Returns:
        fig: matplotlib figure object
    """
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
    
    if show_plot:
        plt.show()
    
    return fig


def evaluate_tracking(model, delta_t=120, n_episodes=64, show_plot=True):
    """
    Returns:
        tracking_data: dict containing:
            - 'f_t': average observed ANN values
            - 'fstar_t': average target ANN values  
            - 'times': time points
            - 'errors': tracking errors per episode
            - 'mean_error': mean absolute tracking error
            - 'std_error': std of tracking errors
        fig: matplotlib figure object
    """
    env_fn = lambda: CellEnv(n_cells=5, delta_t=delta_t, max_time=86400)
    
    all_f_t = []
    all_fstar_t = []
    all_times = []
    tracking_errors = []
    
    print(f"\nEvaluating tracking over {n_episodes} episodes...")
    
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
        
        if (ep + 1) % 16 == 0:
            print(f"  Completed {ep+1}/{n_episodes} episodes")
    
    # Average across episodes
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
    
    mean_err = np.mean(tracking_errors)
    std_err = np.std(tracking_errors)
    
    print(f"\nTracking Statistics:")
    print(f"  Mean error: {mean_err:.6f} ± {std_err:.6f}")
    print(f"  Min/Max error: [{np.min(tracking_errors):.6f}, {np.max(tracking_errors):.6f}]")
    
    # Create plot
    fig, ax = plt.subplots(figsize=(16, 8))
    ax.plot(avg_times, avg_f_t, label='f_t (TD3)', linewidth=2.5, color='blue')
    ax.plot(avg_times, avg_fstar_t, label='f*_t (target)', linewidth=2.5, linestyle='--', color='red')
    ax.set_xlabel('Time (seconds)', fontsize=13, fontweight='bold')
    ax.set_ylabel('Order Parameter', fontsize=13, fontweight='bold')
    ax.set_title('TD3 (delta_t=120): Order Parameter Tracking (64 episodes)', fontsize=16, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if show_plot:
        plt.show()
    
    tracking_data = {
        'f_t': np.array(avg_f_t),
        'fstar_t': np.array(avg_fstar_t),
        'times': np.array(avg_times),
        'errors': np.array(tracking_errors),
        'mean_error': mean_err,
        'std_error': std_err
    }
    
    return tracking_data, fig


def plot_hyperparameter_analysis(results, show_plot=True):
    """
    Returns:
        fig: matplotlib figure object
    """
    learning_rates = [r['learning_rate'] for r in results]
    batch_sizes = [r['batch_size'] for r in results]
    taus = [r['tau'] for r in results]
    policy_delays = [r['policy_delay'] for r in results]
    final_rewards = [r['final_20_avg'] for r in results]
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    fig.suptitle('TD3 Hyperparameter Analysis (gamma=1.0 fixed)', fontsize=16, fontweight='bold')
    
    # Learning rate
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
    
    # Batch size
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
    
    # Tau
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
    
    # Policy delay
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
    
    plt.tight_layout()
    
    if show_plot:
        plt.show()
    
    return fig


def main():
    """
    Complete TD3 training pipeline.
    
    Returns:
        results: dict containing all results:
            - 'best_config': best hyperparameters
            - 'all_configs': all hyperparameter search results
            - 'model': trained TD3 model
            - 'training_callback': callback with training data
            - 'tracking_data': evaluation tracking results
            - 'figures': dict with matplotlib figures
    """
    # Hyperparameter search
    best_config, all_results = hyperparameter_search(delta_t=120)
    hyperparam_fig = plot_hyperparameter_analysis(all_results, show_plot=False)
    
    # Final training
    model, callback = train_final_model(best_config, delta_t=120, total_timesteps=6000000)
    learning_fig = plot_learning_curve(callback, show_plot=False)
    
    # Evaluation
    tracking_data, tracking_fig = evaluate_tracking(model, delta_t=120, n_episodes=64, show_plot=False)
    
    # Compile all results
    results = {
        'best_config': best_config,
        'all_configs': all_results,
        'model': model,
        'training_callback': callback,
        'tracking_data': tracking_data,
        'figures': {
            'hyperparameter_analysis': hyperparam_fig,
            'learning_curve': learning_fig,
            'tracking': tracking_fig
        }
    }
    
    print("\n" + "="*80)
    print("TRAINING COMPLETE")
    print("="*80)
    print(f"Best config: {best_config}")
    print(f"Total episodes: {callback.episode_count}")
    print(f"Final 100-ep avg reward: {np.mean(callback.episode_rewards[-100:]):.6f}")
    print(f"Mean tracking error: {tracking_data['mean_error']:.6f} ± {tracking_data['std_error']:.6f}")
    
    return results


if __name__ == "__main__":
    results = main()
    
    # Optional: display plots at the end
    for name, fig in results['figures'].items():
        fig.show()
    
    # Keep plots open
    plt.show()
