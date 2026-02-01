"""
Training Loop for PPO Sudoku Agent

Handles:
- Environment interaction
- Rollout collection
- PPO updates
- Metrics tracking
- Curriculum learning
- Model checkpointing
"""

import numpy as np
import torch
import time
from typing import Dict, Optional, List
from collections import deque
import threading
import queue

from sudoku_env import SudokuEnv
from ppo_agent import PPOAgent, PPOConfig, RolloutBuffer


class TrainingMetrics:
    """Track training metrics over time."""
    
    def __init__(self, window_size: int = 100):
        self.window_size = window_size
        
        # Episode metrics
        self.episode_rewards = deque(maxlen=window_size)
        self.episode_lengths = deque(maxlen=window_size)
        self.episode_solve_rate = deque(maxlen=window_size)
        self.episode_invalid_rate = deque(maxlen=window_size)
        self.episode_filled_cells = deque(maxlen=window_size)
        
        # Training metrics
        self.policy_losses = []
        self.value_losses = []
        self.entropies = []
        
        # Totals
        self.total_episodes = 0
        self.total_steps = 0
        self.total_updates = 0
    
    def add_episode(
        self,
        reward: float,
        length: int,
        solved: bool,
        invalid_rate: float,
        filled_cells: int
    ):
        """Add episode metrics."""
        self.episode_rewards.append(reward)
        self.episode_lengths.append(length)
        self.episode_solve_rate.append(1.0 if solved else 0.0)
        self.episode_invalid_rate.append(invalid_rate)
        self.episode_filled_cells.append(filled_cells)
        self.total_episodes += 1
    
    def add_training(self, metrics: Dict[str, float]):
        """Add training metrics."""
        self.policy_losses.append(metrics['policy_loss'])
        self.value_losses.append(metrics['value_loss'])
        self.entropies.append(metrics['entropy'])
        self.total_updates += 1
    
    def get_summary(self) -> Dict[str, float]:
        """Get summary statistics."""
        return {
            'mean_reward': np.mean(self.episode_rewards) if self.episode_rewards else 0.0,
            'mean_length': np.mean(self.episode_lengths) if self.episode_lengths else 0.0,
            'solve_rate': np.mean(self.episode_solve_rate) if self.episode_solve_rate else 0.0,
            'invalid_rate': np.mean(self.episode_invalid_rate) if self.episode_invalid_rate else 0.0,
            'mean_filled': np.mean(self.episode_filled_cells) if self.episode_filled_cells else 0.0,
            'policy_loss': self.policy_losses[-1] if self.policy_losses else 0.0,
            'value_loss': self.value_losses[-1] if self.value_losses else 0.0,
            'entropy': self.entropies[-1] if self.entropies else 0.0,
            'total_episodes': self.total_episodes,
            'total_steps': self.total_steps,
            'total_updates': self.total_updates
        }


class SudokuTrainer:
    """
    Main training loop for PPO on Sudoku.
    
    Features:
    - Rollout collection
    - PPO updates
    - Curriculum learning
    - Live metrics
    - Model checkpointing
    """
    
    def __init__(
        self,
        config: PPOConfig,
        device: torch.device,
        rollout_steps: int = 2048,
        num_envs: int = 1,
        difficulty: str = 'easy',
        curriculum: bool = False,
        checkpoint_dir: str = './checkpoints',
        checkpoint_freq: int = 10
    ):
        """
        Initialize trainer.
        
        Args:
            config: PPO configuration
            device: Device to train on
            rollout_steps: Steps per rollout
            num_envs: Number of parallel environments
            difficulty: Initial difficulty
            curriculum: Enable curriculum learning
            checkpoint_dir: Directory for checkpoints
            checkpoint_freq: Save checkpoint every N updates
        """
        self.config = config
        self.device = device
        self.rollout_steps = rollout_steps
        self.num_envs = num_envs
        self.difficulty = difficulty
        self.curriculum = curriculum
        self.checkpoint_dir = checkpoint_dir
        self.checkpoint_freq = checkpoint_freq
        
        # Create environments
        self.envs = [SudokuEnv(difficulty=difficulty, max_steps=500) 
                     for _ in range(num_envs)]
        
        # Create agent
        self.agent = PPOAgent(
            obs_shape=(9, 9, 23),
            action_dim=729,
            config=config,
            device=device
        )
        
        # Create rollout buffer
        self.buffer = RolloutBuffer(
            buffer_size=rollout_steps * num_envs,
            obs_shape=(9, 9, 23),
            device=device
        )
        
        # Metrics
        self.metrics = TrainingMetrics(window_size=100)
        
        # State for async training
        self.current_obs = None
        self.current_info = None
        self.episode_rewards = [0.0] * num_envs
        self.episode_lengths = [0] * num_envs
        self.episode_invalid_actions = [0] * num_envs
        
        # Training control
        self.is_training = False
        self.training_thread = None
        
        # Shared state for GUI
        self.shared_state = {
            'current_board': None,
            'last_action': None,
            'action_probs': None,
            'metrics': {},
            'episode': 0,
            'step': 0,
            'difficulty': difficulty
        }
        self.state_lock = threading.Lock()
    
    def reset_envs(self):
        """Reset all environments."""
        obs_list = []
        info_list = []
        
        for i, env in enumerate(self.envs):
            obs, info = env.reset()
            obs_list.append(obs)
            info_list.append(info)
            
            self.episode_rewards[i] = 0.0
            self.episode_lengths[i] = 0
            self.episode_invalid_actions[i] = 0
        
        self.current_obs = obs_list
        self.current_info = info_list
    
    def collect_rollout(self) -> Dict[str, float]:
        """
        Collect a rollout from environments.
        
        Returns:
            Dictionary of episode statistics
        """
        episode_stats = {
            'rewards': [],
            'lengths': [],
            'solved': [],
            'filled': []
        }
        
        for step in range(self.rollout_steps):
            # Collect actions from all environments
            for env_idx in range(self.num_envs):
                obs = self.current_obs[env_idx]
                info = self.current_info[env_idx]
                action_mask = info['action_mask']
                
                # Get action from agent
                action, value, log_prob = self.agent.get_action_and_value(
                    obs, action_mask
                )
                
                # Step environment
                next_obs, reward, terminated, truncated, next_info = self.envs[env_idx].step(action)
                done = terminated or truncated
                
                # Track invalid actions
                if next_info.get('invalid_action', False):
                    self.episode_invalid_actions[env_idx] += 1
                
                # Add to buffer
                self.buffer.add(
                    obs, action, reward, done, value, log_prob, action_mask
                )
                
                # Track episode stats
                self.episode_rewards[env_idx] += reward
                self.episode_lengths[env_idx] += 1
                self.metrics.total_steps += 1
                
                # Update shared state for GUI
                with self.state_lock:
                    self.shared_state['current_board'] = next_obs[:, :, :10].argmax(axis=2)
                    self.shared_state['last_action'] = self._decode_action(action)
                    self.shared_state['step'] = self.metrics.total_steps
                
                # Handle episode end
                if done:
                    solved = terminated and next_info.get('is_valid', False)
                    invalid_rate = self.episode_invalid_actions[env_idx] / max(self.episode_lengths[env_idx], 1)
                    
                    self.metrics.add_episode(
                        self.episode_rewards[env_idx],
                        self.episode_lengths[env_idx],
                        solved,
                        invalid_rate,
                        next_info['num_filled']
                    )
                    
                    episode_stats['rewards'].append(self.episode_rewards[env_idx])
                    episode_stats['lengths'].append(self.episode_lengths[env_idx])
                    episode_stats['solved'].append(solved)
                    episode_stats['filled'].append(next_info['num_filled'])
                    
                    # Reset environment
                    next_obs, next_info = self.envs[env_idx].reset()
                    self.episode_rewards[env_idx] = 0.0
                    self.episode_lengths[env_idx] = 0
                    self.episode_invalid_actions[env_idx] = 0
                    
                    with self.state_lock:
                        self.shared_state['episode'] = self.metrics.total_episodes
                
                # Update state
                self.current_obs[env_idx] = next_obs
                self.current_info[env_idx] = next_info
        
        # Compute returns and advantages
        last_values = []
        last_dones = []
        for env_idx in range(self.num_envs):
            _, value, _ = self.agent.get_action_and_value(
                self.current_obs[env_idx],
                self.current_info[env_idx]['action_mask']
            )
            last_values.append(value)
            last_dones.append(False)  # Rollout ends, not episode
        
        # Use mean last value for GAE computation
        mean_last_value = np.mean(last_values)
        self.buffer.compute_returns_and_advantages(
            mean_last_value, False, self.config.gamma, self.config.gae_lambda
        )
        
        return episode_stats
    
    def train_step(self) -> Dict[str, float]:
        """
        Perform one training step (rollout + update).
        
        Returns:
            Dictionary of training metrics
        """
        # Collect rollout
        episode_stats = self.collect_rollout()
        
        # PPO update
        update_metrics = self.agent.update(self.buffer)
        self.metrics.add_training(update_metrics)
        
        # Reset buffer
        self.buffer.reset()
        
        # Update shared metrics
        summary = self.metrics.get_summary()
        with self.state_lock:
            self.shared_state['metrics'] = summary
        
        # Combine metrics
        metrics = {**summary, **update_metrics}
        
        return metrics
    
    def train(self, total_steps: int, log_interval: int = 10):
        """
        Train for specified number of steps.
        
        Args:
            total_steps: Total environment steps to train
            log_interval: Log every N updates
        """
        self.is_training = True
        
        # Reset environments
        self.reset_envs()
        
        num_updates = total_steps // (self.rollout_steps * self.num_envs)
        
        print(f"Starting training for {num_updates} updates ({total_steps} steps)")
        print(f"Device: {self.device}")
        print(f"Difficulty: {self.difficulty}")
        print("-" * 60)
        
        start_time = time.time()
        
        for update in range(num_updates):
            if not self.is_training:
                break
            
            # Training step
            metrics = self.train_step()
            
            # Curriculum learning
            if self.curriculum and update > 0 and update % 50 == 0:
                self._update_difficulty()
            
            # Logging
            if update % log_interval == 0:
                elapsed = time.time() - start_time
                fps = self.metrics.total_steps / elapsed
                
                print(f"\nUpdate {update}/{num_updates}")
                print(f"  Steps: {self.metrics.total_steps}")
                print(f"  FPS: {fps:.1f}")
                print(f"  Episodes: {self.metrics.total_episodes}")
                print(f"  Mean reward: {metrics['mean_reward']:.2f}")
                print(f"  Solve rate: {metrics['solve_rate']:.2%}")
                print(f"  Invalid rate: {metrics['invalid_rate']:.2%}")
                print(f"  Mean filled: {metrics['mean_filled']:.1f}/81")
                print(f"  Policy loss: {metrics['policy_loss']:.4f}")
                print(f"  Value loss: {metrics['value_loss']:.4f}")
                print(f"  Entropy: {metrics['entropy']:.4f}")
                print(f"  Ent coef: {metrics['ent_coef']:.4f}")
            
            # Checkpointing
            if update > 0 and update % self.checkpoint_freq == 0:
                self._save_checkpoint(update)
        
        print("\nTraining complete!")
        print(f"Total time: {time.time() - start_time:.1f}s")
    
    def _decode_action(self, action: int) -> tuple:
        """Decode action to (row, col, digit)."""
        row = action // 81
        col = (action % 81) // 9
        digit = (action % 9) + 1
        return (row, col, digit)
    
    def _update_difficulty(self):
        """Update difficulty for curriculum learning."""
        solve_rate = self.metrics.get_summary()['solve_rate']
        
        difficulties = ['easy', 'medium', 'hard', 'expert']
        current_idx = difficulties.index(self.difficulty)
        
        # Increase difficulty if solving consistently
        if solve_rate > 0.8 and current_idx < len(difficulties) - 1:
            self.difficulty = difficulties[current_idx + 1]
            print(f"\n🎓 Curriculum: Increased difficulty to {self.difficulty}")
            
            # Update environments
            for env in self.envs:
                env.difficulty = self.difficulty
            
            with self.state_lock:
                self.shared_state['difficulty'] = self.difficulty
    
    def _save_checkpoint(self, update: int):
        """Save model checkpoint."""
        import os
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        
        path = f"{self.checkpoint_dir}/checkpoint_{update}.pt"
        self.agent.save(path)
        print(f"\n💾 Checkpoint saved: {path}")
    
    def get_shared_state(self) -> Dict:
        """Get current shared state for GUI."""
        with self.state_lock:
            return self.shared_state.copy()
    
    def stop_training(self):
        """Stop training loop."""
        self.is_training = False


if __name__ == "__main__":
    # Test training loop
    print("Testing training loop...")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    config = PPOConfig(
        learning_rate=3e-4,
        batch_size=64
    )
    
    trainer = SudokuTrainer(
        config=config,
        device=device,
        rollout_steps=512,
        num_envs=2,
        difficulty='easy',
        curriculum=False
    )
    
    # Train for a few steps
    trainer.train(total_steps=2048, log_interval=1)
    
    print("\n✓ Training loop test passed!")
