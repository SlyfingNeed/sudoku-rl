"""
PPO Agent with Action Masking for Sudoku

Implements Proximal Policy Optimization with:
- Action masking support
- Generalized Advantage Estimation (GAE)
- Entropy regularization with annealing
- Value function clipping
- Gradient clipping
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from network import ActorCritic


@dataclass
class PPOConfig:
    """PPO hyperparameters."""
    # Learning rates
    learning_rate: float = 5e-4  # Increased for faster learning
    
    # PPO specific
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    clip_range_vf: Optional[float] = None
    
    # Loss coefficients
    vf_coef: float = 0.5
    ent_coef: float = 0.005  # Lower to encourage exploitation faster
    ent_coef_decay: float = 0.99  # Faster decay
    min_ent_coef: float = 0.0001  # Lower minimum
    
    # Training
    n_epochs: int = 4
    batch_size: int = 64
    max_grad_norm: float = 0.5
    
    # Normalization
    normalize_advantage: bool = True
    
    # Network architecture
    base_channels: int = 128
    num_residual_blocks: int = 4
    num_attention_heads: int = 4


class RolloutBuffer:
    """
    Buffer for storing rollout data for PPO training.
    """
    
    def __init__(
        self,
        buffer_size: int,
        obs_shape: Tuple[int, ...],
        device: torch.device
    ):
        """
        Initialize rollout buffer.
        
        Args:
            buffer_size: Maximum number of transitions to store
            obs_shape: Shape of observations (9, 9, 23)
            device: Device to store tensors on
        """
        self.buffer_size = buffer_size
        self.obs_shape = obs_shape
        self.device = device
        
        # Preallocate buffers
        self.observations = torch.zeros((buffer_size,) + obs_shape, dtype=torch.float32)
        self.actions = torch.zeros(buffer_size, dtype=torch.long)
        self.rewards = torch.zeros(buffer_size, dtype=torch.float32)
        self.dones = torch.zeros(buffer_size, dtype=torch.float32)
        self.values = torch.zeros(buffer_size, dtype=torch.float32)
        self.log_probs = torch.zeros(buffer_size, dtype=torch.float32)
        self.action_masks = torch.zeros((buffer_size, 729), dtype=torch.bool)
        
        self.advantages = torch.zeros(buffer_size, dtype=torch.float32)
        self.returns = torch.zeros(buffer_size, dtype=torch.float32)
        
        self.pos = 0
        self.full = False
    
    def add(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        done: bool,
        value: float,
        log_prob: float,
        action_mask: np.ndarray
    ):
        """Add a transition to the buffer."""
        self.observations[self.pos] = torch.from_numpy(obs).float()
        self.actions[self.pos] = action
        self.rewards[self.pos] = reward
        self.dones[self.pos] = done
        self.values[self.pos] = value
        self.log_probs[self.pos] = log_prob
        self.action_masks[self.pos] = torch.from_numpy(action_mask).bool()
        
        self.pos += 1
        if self.pos == self.buffer_size:
            self.full = True
            self.pos = 0
    
    def compute_returns_and_advantages(
        self,
        last_value: float,
        last_done: bool,
        gamma: float,
        gae_lambda: float
    ):
        """
        Compute returns and advantages using GAE.
        
        Args:
            last_value: Value estimate for last state
            last_done: Whether last state was terminal
            gamma: Discount factor
            gae_lambda: GAE lambda parameter
        """
        size = self.buffer_size if self.full else self.pos
        
        advantages = torch.zeros(size, dtype=torch.float32)
        last_gae_lam = 0
        
        for step in reversed(range(size)):
            if step == size - 1:
                next_non_terminal = 1.0 - last_done
                next_value = last_value
            else:
                next_non_terminal = 1.0 - self.dones[step + 1]
                next_value = self.values[step + 1]
            
            delta = (
                self.rewards[step] + 
                gamma * next_value * next_non_terminal - 
                self.values[step]
            )
            
            advantages[step] = last_gae_lam = (
                delta + 
                gamma * gae_lambda * next_non_terminal * last_gae_lam
            )
        
        self.advantages = advantages
        self.returns = advantages + self.values[:size]
    
    def get(self, batch_size: Optional[int] = None) -> Dict[str, torch.Tensor]:
        """
        Get all data in buffer, optionally in batches.
        
        Args:
            batch_size: If provided, yield batches of this size
        
        Returns:
            Dictionary of tensors
        """
        size = self.buffer_size if self.full else self.pos
        
        indices = np.arange(size)
        
        if batch_size is None:
            # Return all data
            return {
                'observations': self.observations[:size].to(self.device),
                'actions': self.actions[:size].to(self.device),
                'old_values': self.values[:size].to(self.device),
                'old_log_probs': self.log_probs[:size].to(self.device),
                'advantages': self.advantages[:size].to(self.device),
                'returns': self.returns[:size].to(self.device),
                'action_masks': self.action_masks[:size].to(self.device)
            }
        else:
            # Generator yielding batches
            np.random.shuffle(indices)
            
            for start_idx in range(0, size, batch_size):
                end_idx = min(start_idx + batch_size, size)
                batch_indices = indices[start_idx:end_idx]
                
                yield {
                    'observations': self.observations[batch_indices].to(self.device),
                    'actions': self.actions[batch_indices].to(self.device),
                    'old_values': self.values[batch_indices].to(self.device),
                    'old_log_probs': self.log_probs[batch_indices].to(self.device),
                    'advantages': self.advantages[batch_indices].to(self.device),
                    'returns': self.returns[batch_indices].to(self.device),
                    'action_masks': self.action_masks[batch_indices].to(self.device)
                }
    
    def reset(self):
        """Reset buffer."""
        self.pos = 0
        self.full = False


class PPOAgent:
    """
    PPO Agent with action masking for Sudoku.
    """
    
    def __init__(
        self,
        obs_shape: Tuple[int, ...],
        action_dim: int,
        config: PPOConfig,
        device: torch.device
    ):
        """
        Initialize PPO agent.
        
        Args:
            obs_shape: Shape of observations (9, 9, 23)
            action_dim: Action space dimension (729)
            config: PPO configuration
            device: Device to run on
        """
        self.obs_shape = obs_shape
        self.action_dim = action_dim
        self.config = config
        self.device = device
        
        # Create actor-critic network
        self.actor_critic = ActorCritic(
            input_channels=obs_shape[2],
            base_channels=config.base_channels,
            num_residual_blocks=config.num_residual_blocks,
            num_attention_heads=config.num_attention_heads
        ).to(device)
        
        # Optimizer
        self.optimizer = optim.Adam(
            self.actor_critic.parameters(),
            lr=config.learning_rate,
            eps=1e-5
        )
        
        # Current entropy coefficient
        self.ent_coef = config.ent_coef
        
        # Training statistics
        self.n_updates = 0
    
    def get_action_and_value(
        self,
        obs: np.ndarray,
        action_mask: np.ndarray,
        deterministic: bool = False
    ) -> Tuple[int, float, float]:
        """
        Get action and value for a single observation.
        
        Args:
            obs: Observation (9, 9, 23)
            action_mask: Action mask (729,)
            deterministic: Whether to sample deterministically
        
        Returns:
            action: Selected action
            value: State value
            log_prob: Log probability of action
        """
        obs_tensor = torch.from_numpy(obs).float().unsqueeze(0).to(self.device)
        mask_tensor = torch.from_numpy(action_mask).bool().unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            if deterministic:
                logits, value = self.actor_critic(obs_tensor, mask_tensor)
                action = logits.argmax(dim=-1)
                
                probs = torch.softmax(logits, dim=-1)
                dist = torch.distributions.Categorical(probs)
                log_prob = dist.log_prob(action)
            else:
                action, log_prob, _, value = self.actor_critic.get_action_and_value(
                    obs_tensor, mask_tensor
                )
        
        return action.item(), value.item(), log_prob.item()
    
    def update(self, rollout_buffer: RolloutBuffer) -> Dict[str, float]:
        """
        Perform PPO update.
        
        Args:
            rollout_buffer: Buffer containing rollout data
        
        Returns:
            Dictionary of training metrics
        """
        # Training statistics
        policy_losses = []
        value_losses = []
        entropies = []
        clip_fractions = []
        
        # Multiple epochs over the data
        for epoch in range(self.config.n_epochs):
            # Sample mini-batches
            for batch in rollout_buffer.get(self.config.batch_size):
                # Normalize advantages
                advantages = batch['advantages']
                if self.config.normalize_advantage:
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
                
                # Get current policy outputs
                _, new_log_probs, entropy, new_values = self.actor_critic.get_action_and_value(
                    batch['observations'],
                    batch['action_masks'],
                    batch['actions']
                )
                
                new_values = new_values.squeeze(-1)
                
                # Policy loss
                log_ratio = new_log_probs - batch['old_log_probs']
                ratio = torch.exp(log_ratio)
                
                # Clipped surrogate objective
                policy_loss_1 = -advantages * ratio
                policy_loss_2 = -advantages * torch.clamp(
                    ratio,
                    1 - self.config.clip_range,
                    1 + self.config.clip_range
                )
                policy_loss = torch.max(policy_loss_1, policy_loss_2).mean()
                
                # Value loss
                if self.config.clip_range_vf is not None:
                    # Clipped value loss
                    value_pred_clipped = batch['old_values'] + torch.clamp(
                        new_values - batch['old_values'],
                        -self.config.clip_range_vf,
                        self.config.clip_range_vf
                    )
                    value_loss_1 = (new_values - batch['returns']).pow(2)
                    value_loss_2 = (value_pred_clipped - batch['returns']).pow(2)
                    value_loss = torch.max(value_loss_1, value_loss_2).mean()
                else:
                    # Standard value loss
                    value_loss = (new_values - batch['returns']).pow(2).mean()
                
                # Entropy loss
                entropy_loss = -entropy.mean()
                
                # Total loss
                loss = (
                    policy_loss +
                    self.config.vf_coef * value_loss +
                    self.ent_coef * entropy_loss
                )
                
                # Optimize
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    self.actor_critic.parameters(),
                    self.config.max_grad_norm
                )
                self.optimizer.step()
                
                # Log statistics
                policy_losses.append(policy_loss.item())
                value_losses.append(value_loss.item())
                entropies.append(entropy.mean().item())
                
                # Clip fraction
                with torch.no_grad():
                    clip_fraction = ((ratio - 1.0).abs() > self.config.clip_range).float().mean()
                    clip_fractions.append(clip_fraction.item())
        
        # Decay entropy coefficient
        self.ent_coef = max(
            self.config.min_ent_coef,
            self.ent_coef * self.config.ent_coef_decay
        )
        
        self.n_updates += 1
        
        return {
            'policy_loss': np.mean(policy_losses),
            'value_loss': np.mean(value_losses),
            'entropy': np.mean(entropies),
            'clip_fraction': np.mean(clip_fractions),
            'ent_coef': self.ent_coef,
            'n_updates': self.n_updates
        }
    
    def save(self, path: str):
        """Save model checkpoint."""
        torch.save({
            'actor_critic_state_dict': self.actor_critic.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'config': self.config,
            'n_updates': self.n_updates,
            'ent_coef': self.ent_coef
        }, path)
    
    def load(self, path: str):
        """Load model checkpoint."""
        # weights_only=False needed for PyTorch 2.6+ to load dataclass configs
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.actor_critic.load_state_dict(checkpoint['actor_critic_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.n_updates = checkpoint.get('n_updates', 0)
        self.ent_coef = checkpoint.get('ent_coef', self.config.ent_coef)


if __name__ == "__main__":
    # Test PPO agent
    print("Testing PPO Agent...")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create config
    config = PPOConfig()
    
    # Create agent
    agent = PPOAgent(
        obs_shape=(9, 9, 23),
        action_dim=729,
        config=config,
        device=device
    )
    
    # Test action sampling
    obs = np.random.randn(9, 9, 23).astype(np.float32)
    action_mask = np.random.rand(729) > 0.5
    action_mask[0] = True  # Ensure at least one valid action
    
    action, value, log_prob = agent.get_action_and_value(obs, action_mask)
    print(f"\nSampled action: {action}")
    print(f"Value: {value:.4f}")
    print(f"Log prob: {log_prob:.4f}")
    
    # Test rollout buffer
    buffer = RolloutBuffer(
        buffer_size=100,
        obs_shape=(9, 9, 23),
        device=device
    )
    
    for i in range(50):
        buffer.add(obs, action, 0.5, False, value, log_prob, action_mask)
    
    buffer.compute_returns_and_advantages(0.0, True, config.gamma, config.gae_lambda)
    
    print(f"\nBuffer size: {buffer.pos}")
    print(f"Advantages mean: {buffer.advantages.mean():.4f}")
    print(f"Returns mean: {buffer.returns.mean():.4f}")
    
    # Test update
    metrics = agent.update(buffer)
    print(f"\nUpdate metrics:")
    for key, value in metrics.items():
        print(f"  {key}: {value:.4f}")
    
    print("\n✓ PPO agent test passed!")
