"""
Integration example with Stable-Baselines3 for training RL agents on Sudoku.

This script demonstrates how to:
1. Train a PPO agent on Sudoku puzzles
2. Use vectorized environments for faster training
3. Implement custom policies with action masking
4. Evaluate agent performance
5. Save and load trained models
"""

import numpy as np
import gymnasium as gym
from typing import Callable

# Note: Uncomment these when you have stable-baselines3 installed
# from stable_baselines3 import PPO, A2C
# from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
# from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback
# from stable_baselines3.common.monitor import Monitor

from sudoku_env import SudokuEnv


def make_env(difficulty: str = 'easy', rank: int = 0, seed: int = 0) -> Callable:
    """
    Create a Sudoku environment wrapped for SB3.
    
    Args:
        difficulty: Puzzle difficulty
        rank: Environment rank (for seeding)
        seed: Base random seed
    
    Returns:
        Callable that creates the environment
    """
    def _init():
        env = SudokuEnv(difficulty=difficulty, max_steps=500)
        env.reset(seed=seed + rank)
        # Note: Uncomment when using stable-baselines3
        # env = Monitor(env)
        return env
    return _init


def train_ppo_agent():
    """
    Train a PPO agent on Sudoku puzzles.
    
    Note: This requires stable-baselines3 to be installed.
    Install with: pip install stable-baselines3
    """
    print("="*60)
    print("Training PPO Agent on Sudoku")
    print("="*60)
    
    # Uncomment when stable-baselines3 is installed:
    """
    # Create vectorized environments
    n_envs = 4
    env = DummyVecEnv([make_env('easy', i, seed=42) for i in range(n_envs)])
    
    # Create evaluation environment
    eval_env = DummyVecEnv([make_env('easy', 0, seed=999)])
    
    # Setup callbacks
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path='./models/',
        log_path='./logs/',
        eval_freq=10000,
        deterministic=True,
        render=False
    )
    
    checkpoint_callback = CheckpointCallback(
        save_freq=50000,
        save_path='./checkpoints/',
        name_prefix='sudoku_ppo'
    )
    
    # Create PPO model
    model = PPO(
        'MlpPolicy',
        env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        verbose=1,
        tensorboard_log='./tensorboard/'
    )
    
    # Train
    print("\nStarting training...")
    model.learn(
        total_timesteps=500000,
        callback=[eval_callback, checkpoint_callback]
    )
    
    # Save final model
    model.save("sudoku_ppo_final")
    print("\nTraining complete! Model saved as 'sudoku_ppo_final'")
    
    return model
    """
    
    print("\n⚠️  Stable-Baselines3 not installed.")
    print("Install with: pip install stable-baselines3")
    print("\nThis is a placeholder showing how to integrate SB3.")


def train_a2c_agent():
    """
    Train an A2C agent on Sudoku puzzles.
    
    Note: This requires stable-baselines3 to be installed.
    """
    print("="*60)
    print("Training A2C Agent on Sudoku")
    print("="*60)
    
    # Uncomment when stable-baselines3 is installed:
    """
    # Create vectorized environments
    n_envs = 4
    env = DummyVecEnv([make_env('easy', i, seed=42) for i in range(n_envs)])
    
    # Create A2C model
    model = A2C(
        'MlpPolicy',
        env,
        learning_rate=7e-4,
        n_steps=5,
        gamma=0.99,
        gae_lambda=1.0,
        ent_coef=0.01,
        vf_coef=0.5,
        verbose=1,
        tensorboard_log='./tensorboard/'
    )
    
    # Train
    print("\nStarting training...")
    model.learn(total_timesteps=300000)
    
    # Save model
    model.save("sudoku_a2c_final")
    print("\nTraining complete! Model saved as 'sudoku_a2c_final'")
    
    return model
    """
    
    print("\n⚠️  Stable-Baselines3 not installed.")
    print("Install with: pip install stable-baselines3")


def evaluate_agent(model_path: str = "sudoku_ppo_final", n_episodes: int = 10):
    """
    Evaluate a trained agent.
    
    Args:
        model_path: Path to saved model
        n_episodes: Number of episodes to evaluate
    """
    print("="*60)
    print("Evaluating Trained Agent")
    print("="*60)
    
    # Uncomment when stable-baselines3 is installed:
    """
    # Load model
    model = PPO.load(model_path)
    
    # Create evaluation environment
    env = SudokuEnv(difficulty='easy', render_mode='human')
    
    episode_rewards = []
    episode_lengths = []
    success_count = 0
    
    for episode in range(n_episodes):
        obs, info = env.reset(seed=episode)
        done = False
        episode_reward = 0
        steps = 0
        
        print(f"\n--- Episode {episode + 1}/{n_episodes} ---")
        
        while not done:
            # Predict action
            action, _states = model.predict(obs, deterministic=True)
            
            # Execute action
            obs, reward, terminated, truncated, info = env.step(action)
            
            episode_reward += reward
            steps += 1
            done = terminated or truncated
            
            if terminated and info['is_valid']:
                success_count += 1
                print(f"✓ Solved in {steps} steps!")
                env.render()
        
        episode_rewards.append(episode_reward)
        episode_lengths.append(steps)
    
    # Print statistics
    print("\n" + "="*60)
    print("Evaluation Results")
    print("="*60)
    print(f"Success rate: {success_count}/{n_episodes} ({100*success_count/n_episodes:.1f}%)")
    print(f"Average reward: {np.mean(episode_rewards):.2f} ± {np.std(episode_rewards):.2f}")
    print(f"Average length: {np.mean(episode_lengths):.1f} ± {np.std(episode_lengths):.1f}")
    
    env.close()
    """
    
    print("\n⚠️  Stable-Baselines3 not installed.")
    print("This function requires a trained model from SB3.")


def curriculum_training():
    """
    Train agent with curriculum learning (progressively harder puzzles).
    """
    print("="*60)
    print("Curriculum Training")
    print("="*60)
    
    # Uncomment when stable-baselines3 is installed:
    """
    difficulties = ['easy', 'medium', 'hard', 'expert']
    total_timesteps = 200000
    
    model = None
    
    for difficulty in difficulties:
        print(f"\n{'─'*60}")
        print(f"Training on {difficulty.upper()} puzzles")
        print(f"{'─'*60}")
        
        # Create environment
        env = DummyVecEnv([make_env(difficulty, i, seed=42) for i in range(4)])
        
        if model is None:
            # Initialize new model
            model = PPO('MlpPolicy', env, verbose=1)
        else:
            # Continue training with new environment
            model.set_env(env)
        
        # Train
        model.learn(total_timesteps=total_timesteps)
        
        # Save checkpoint
        model.save(f"sudoku_ppo_{difficulty}")
        print(f"Checkpoint saved: sudoku_ppo_{difficulty}")
    
    print("\nCurriculum training complete!")
    """
    
    print("\n⚠️  Stable-Baselines3 not installed.")
    print("This demonstrates how to implement curriculum learning.")


def simple_training_loop():
    """
    Simple training loop without external libraries.
    
    This is a basic example showing how to interact with the environment
    for custom RL implementations.
    """
    print("="*60)
    print("Simple Training Loop (No SB3)")
    print("="*60)
    
    env = SudokuEnv(difficulty='easy')
    n_episodes = 5
    
    for episode in range(n_episodes):
        observation, info = env.reset(seed=episode)
        done = False
        total_reward = 0
        steps = 0
        
        print(f"\nEpisode {episode + 1}/{n_episodes}")
        
        while not done and steps < 100:
            # Simple random policy with action masking
            action_mask = info['action_mask']
            valid_actions = np.where(action_mask)[0]
            
            if len(valid_actions) == 0:
                break
            
            action = np.random.choice(valid_actions)
            
            observation, reward, terminated, truncated, info = env.step(action)
            
            total_reward += reward
            steps += 1
            done = terminated or truncated
        
        print(f"  Steps: {steps}, Reward: {total_reward:.2f}, Filled: {info['num_filled']}/81")
    
    env.close()
    print("\nSimple training loop complete!")


if __name__ == "__main__":
    print("\n" + "="*60)
    print("Sudoku RL Training Examples")
    print("="*60)
    
    # Run simple loop (works without SB3)
    simple_training_loop()
    
    # These require stable-baselines3 to be installed
    print("\n\nThe following examples require stable-baselines3:")
    print("Install with: pip install stable-baselines3\n")
    
    # Uncomment when you have SB3 installed:
    # train_ppo_agent()
    # train_a2c_agent()
    # evaluate_agent()
    # curriculum_training()
