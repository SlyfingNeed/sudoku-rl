"""
Main entry point for Sudoku RL Training

Provides command-line interface for:
- Training with GUI
- Training without GUI (headless)
- Evaluating trained models
- Testing single episodes
"""

import argparse
import torch
import numpy as np

from ppo_agent import PPOConfig
from trainer import SudokuTrainer
from sudoku_env import SudokuEnv


def train_with_gui():
    """Launch training with Streamlit GUI."""
    import subprocess
    import sys
    
    print("Launching Streamlit GUI...")
    print("Open your browser to http://localhost:8501")
    print("-" * 60)
    
    subprocess.run([sys.executable, "-m", "streamlit", "run", "gui.py"])


def train_headless(args):
    """Train without GUI (headless mode)."""
    device = torch.device('cuda' if torch.cuda.is_available() and args.cuda else 'cpu')
    
    print("="*60)
    print("Sudoku RL Training (Headless Mode)")
    print("="*60)
    print(f"Device: {device}")
    print(f"Difficulty: {args.difficulty}")
    print(f"Environments: {args.num_envs}")
    print(f"Total steps: {args.total_steps}")
    print(f"Curriculum: {args.curriculum}")
    print("-"*60)
    
    # Create config
    config = PPOConfig(
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        n_epochs=args.n_epochs,
        clip_range=args.clip_range,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        ent_coef=args.ent_coef,
        vf_coef=args.vf_coef
    )
    
    # Create trainer
    trainer = SudokuTrainer(
        config=config,
        device=device,
        rollout_steps=args.rollout_steps,
        num_envs=args.num_envs,
        difficulty=args.difficulty,
        curriculum=args.curriculum,
        checkpoint_dir=args.checkpoint_dir,
        checkpoint_freq=args.checkpoint_freq
    )
    
    # Train
    trainer.train(total_steps=args.total_steps, log_interval=args.log_interval)
    
    # Save final model
    final_path = f"{args.checkpoint_dir}/final_model.pt"
    trainer.agent.save(final_path)
    print(f"\n✓ Training complete! Final model saved: {final_path}")


def evaluate(args):
    """Evaluate a trained model."""
    device = torch.device('cuda' if torch.cuda.is_available() and args.cuda else 'cpu')
    
    print("="*60)
    print("Model Evaluation")
    print("="*60)
    print(f"Model: {args.model}")
    print(f"Device: {device}")
    print(f"Episodes: {args.eval_episodes}")
    print(f"Difficulty: {args.difficulty}")
    print("-"*60)
    
    # Create config and agent
    config = PPOConfig()
    
    from ppo_agent import PPOAgent
    agent = PPOAgent(
        obs_shape=(9, 9, 23),
        action_dim=729,
        config=config,
        device=device
    )
    
    # Load model
    agent.load(args.model)
    print(f"✓ Model loaded from {args.model}")
    
    # Create environment
    env = SudokuEnv(difficulty=args.difficulty, render_mode='human' if args.render else None)
    
    # Evaluate
    episode_rewards = []
    episode_lengths = []
    solved_count = 0
    
    for episode in range(args.eval_episodes):
        obs, info = env.reset(seed=episode)
        done = False
        episode_reward = 0
        steps = 0
        
        print(f"\nEpisode {episode + 1}/{args.eval_episodes}")
        
        if args.render:
            env.render()
        
        while not done:
            action_mask = info['action_mask']
            action, value, log_prob = agent.get_action_and_value(
                obs, action_mask, deterministic=True
            )
            
            obs, reward, terminated, truncated, info = env.step(action)
            
            episode_reward += reward
            steps += 1
            done = terminated or truncated
            
            if args.render and steps % 10 == 0:
                env.render()
        
        if terminated and info.get('is_valid', False):
            solved_count += 1
            print(f"✓ Solved in {steps} steps! Reward: {episode_reward:.2f}")
        else:
            print(f"✗ Not solved. Steps: {steps}, Reward: {episode_reward:.2f}")
        
        if args.render:
            env.render()
        
        episode_rewards.append(episode_reward)
        episode_lengths.append(steps)
    
    # Print statistics
    print("\n" + "="*60)
    print("Evaluation Results")
    print("="*60)
    print(f"Solve rate: {solved_count}/{args.eval_episodes} ({100*solved_count/args.eval_episodes:.1f}%)")
    print(f"Mean reward: {np.mean(episode_rewards):.2f} ± {np.std(episode_rewards):.2f}")
    print(f"Mean length: {np.mean(episode_lengths):.1f} ± {np.std(episode_lengths):.1f}")
    print(f"Best reward: {max(episode_rewards):.2f}")
    print(f"Worst reward: {min(episode_rewards):.2f}")
    
    env.close()


def test_single_episode(args):
    """Test a single episode with detailed output."""
    device = torch.device('cuda' if torch.cuda.is_available() and args.cuda else 'cpu')
    
    print("="*60)
    print("Single Episode Test")
    print("="*60)
    
    if args.model:
        # Load trained model
        config = PPOConfig()
        from ppo_agent import PPOAgent
        agent = PPOAgent(
            obs_shape=(9, 9, 23),
            action_dim=729,
            config=config,
            device=device
        )
        agent.load(args.model)
        print(f"✓ Model loaded from {args.model}")
    else:
        agent = None
        print("⚠️  No model specified - using random policy")
    
    # Create environment
    env = SudokuEnv(difficulty=args.difficulty, render_mode='human')
    obs, info = env.reset(seed=args.seed)
    
    print(f"\nDifficulty: {args.difficulty}")
    print(f"Initial filled cells: {info['num_filled']}/81")
    print("\nInitial board:")
    env.render()
    
    done = False
    episode_reward = 0
    steps = 0
    
    while not done and steps < 100:
        action_mask = info['action_mask']
        
        if agent:
            action, value, log_prob = agent.get_action_and_value(
                obs, action_mask, deterministic=False
            )
        else:
            # Random policy
            valid_actions = np.where(action_mask)[0]
            if len(valid_actions) == 0:
                break
            action = np.random.choice(valid_actions)
        
        # Decode action
        row = action // 81
        col = (action % 81) // 9
        digit = (action % 9) + 1
        
        print(f"\nStep {steps + 1}: Place {digit} at ({row}, {col})")
        
        obs, reward, terminated, truncated, info = env.step(action)
        
        episode_reward += reward
        steps += 1
        done = terminated or truncated
        
        print(f"  Reward: {reward:+.2f}")
        print(f"  Filled: {info['num_filled']}/81")
        
        if steps % 5 == 0:
            print("\nCurrent board:")
            env.render()
    
    print("\n" + "="*60)
    print("Episode Summary")
    print("="*60)
    print(f"Steps: {steps}")
    print(f"Total reward: {episode_reward:.2f}")
    print(f"Filled cells: {info['num_filled']}/81")
    print(f"Solved: {'✓ Yes' if (terminated and info.get('is_valid', False)) else '✗ No'}")
    
    print("\nFinal board:")
    env.render()
    
    env.close()


def main():
    parser = argparse.ArgumentParser(description="Sudoku RL Training")
    
    subparsers = parser.add_subparsers(dest='command', help='Command to run')
    
    # GUI command
    gui_parser = subparsers.add_parser('gui', help='Launch training with GUI')
    
    # Train command (headless)
    train_parser = subparsers.add_parser('train', help='Train without GUI')
    train_parser.add_argument('--difficulty', type=str, default='easy',
                             choices=['easy', 'medium', 'hard', 'expert'])
    train_parser.add_argument('--num-envs', type=int, default=4)
    train_parser.add_argument('--rollout-steps', type=int, default=1024)
    train_parser.add_argument('--total-steps', type=int, default=100000)
    train_parser.add_argument('--curriculum', action='store_true')
    train_parser.add_argument('--learning-rate', type=float, default=3e-4)
    train_parser.add_argument('--batch-size', type=int, default=64)
    train_parser.add_argument('--n-epochs', type=int, default=4)
    train_parser.add_argument('--clip-range', type=float, default=0.2)
    train_parser.add_argument('--gamma', type=float, default=0.99)
    train_parser.add_argument('--gae-lambda', type=float, default=0.95)
    train_parser.add_argument('--ent-coef', type=float, default=0.01)
    train_parser.add_argument('--vf-coef', type=float, default=0.5)
    train_parser.add_argument('--checkpoint-dir', type=str, default='./checkpoints')
    train_parser.add_argument('--checkpoint-freq', type=int, default=20)
    train_parser.add_argument('--log-interval', type=int, default=5)
    train_parser.add_argument('--cuda', action='store_true')
    
    # Evaluate command
    eval_parser = subparsers.add_parser('eval', help='Evaluate trained model')
    eval_parser.add_argument('--model', type=str, required=True)
    eval_parser.add_argument('--difficulty', type=str, default='easy',
                            choices=['easy', 'medium', 'hard', 'expert'])
    eval_parser.add_argument('--eval-episodes', type=int, default=10)
    eval_parser.add_argument('--render', action='store_true')
    eval_parser.add_argument('--cuda', action='store_true')
    
    # Test command
    test_parser = subparsers.add_parser('test', help='Test single episode')
    test_parser.add_argument('--model', type=str, default=None)
    test_parser.add_argument('--difficulty', type=str, default='easy',
                            choices=['easy', 'medium', 'hard', 'expert'])
    test_parser.add_argument('--seed', type=int, default=42)
    test_parser.add_argument('--cuda', action='store_true')
    
    args = parser.parse_args()
    
    if args.command == 'gui':
        train_with_gui()
    elif args.command == 'train':
        train_headless(args)
    elif args.command == 'eval':
        evaluate(args)
    elif args.command == 'test':
        test_single_episode(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
