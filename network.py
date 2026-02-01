"""
Neural Network Architecture for Sudoku PPO Agent

Architecture:
- CNN encoder with residual blocks
- Multi-head attention over spatial features
- Policy head (729 logits with action masking)
- Value head (scalar state value)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Optional


class ResidualBlock(nn.Module):
    """Residual block for feature extraction."""
    
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual
        out = F.relu(out)
        return out


class SpatialAttention(nn.Module):
    """Multi-head attention over spatial cells."""
    
    def __init__(self, channels: int, num_heads: int = 4):
        super().__init__()
        self.num_heads = num_heads
        self.channels = channels
        
        assert channels % num_heads == 0, "channels must be divisible by num_heads"
        
        self.head_dim = channels // num_heads
        self.scale = self.head_dim ** -0.5
        
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1)
        self.proj = nn.Conv2d(channels, channels, kernel_size=1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        N = H * W  # Number of spatial positions (81 for 9x9)
        
        # Generate Q, K, V
        qkv = self.qkv(x)  # (B, 3*C, H, W)
        qkv = qkv.reshape(B, 3, self.num_heads, self.head_dim, N)
        qkv = qkv.permute(1, 0, 2, 4, 3)  # (3, B, num_heads, N, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # Attention
        attn = (q @ k.transpose(-2, -1)) * self.scale  # (B, num_heads, N, N)
        attn = F.softmax(attn, dim=-1)
        
        # Apply attention to values
        out = attn @ v  # (B, num_heads, N, head_dim)
        out = out.transpose(2, 3).reshape(B, C, H, W)
        
        # Project
        out = self.proj(out)
        
        return out


class SudokuNetwork(nn.Module):
    """
    Neural network for Sudoku solving with action masking.
    
    Architecture:
        1. CNN encoder (extract spatial features)
        2. Residual blocks (deep feature extraction)
        3. Spatial attention (capture cell relationships)
        4. Policy head (729 action logits)
        5. Value head (state value estimation)
    """
    
    def __init__(
        self,
        input_channels: int = 23,
        base_channels: int = 128,
        num_residual_blocks: int = 4,
        num_attention_heads: int = 4
    ):
        """
        Initialize the network.
        
        Args:
            input_channels: Number of input channels (default: 23)
            base_channels: Base number of feature channels
            num_residual_blocks: Number of residual blocks
            num_attention_heads: Number of attention heads
        """
        super().__init__()
        
        self.input_channels = input_channels
        self.base_channels = base_channels
        
        # Initial convolution
        self.conv_in = nn.Conv2d(input_channels, base_channels, kernel_size=3, padding=1)
        self.bn_in = nn.BatchNorm2d(base_channels)
        
        # Residual blocks
        self.residual_blocks = nn.ModuleList([
            ResidualBlock(base_channels) for _ in range(num_residual_blocks)
        ])
        
        # Spatial attention
        self.attention = SpatialAttention(base_channels, num_attention_heads)
        
        # Feature refinement after attention
        self.conv_post_attn = nn.Conv2d(base_channels, base_channels, kernel_size=3, padding=1)
        self.bn_post_attn = nn.BatchNorm2d(base_channels)
        
        # Policy head: (9, 9, 9) -> 729 logits
        self.policy_conv = nn.Conv2d(base_channels, base_channels // 2, kernel_size=1)
        self.policy_fc = nn.Linear(9 * 9 * (base_channels // 2), 729)
        
        # Value head: scalar output
        self.value_conv = nn.Conv2d(base_channels, base_channels // 4, kernel_size=1)
        self.value_fc1 = nn.Linear(9 * 9 * (base_channels // 4), 256)
        self.value_fc2 = nn.Linear(256, 1)
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize network weights."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.constant_(m.bias, 0)
    
    def forward(
        self,
        obs: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            obs: Observation tensor (B, 9, 9, C) or (B, C, 9, 9)
            action_mask: Boolean mask of valid actions (B, 729)
        
        Returns:
            logits: Action logits (B, 729) with -inf for invalid actions
            value: State value (B, 1)
        """
        # Ensure correct format: (B, C, H, W)
        if obs.dim() == 4 and obs.shape[1] == 9:
            obs = obs.permute(0, 3, 1, 2)  # (B, 9, 9, C) -> (B, C, 9, 9)
        
        # Initial convolution
        x = F.relu(self.bn_in(self.conv_in(obs)))
        
        # Residual blocks
        for block in self.residual_blocks:
            x = block(x)
        
        # Spatial attention
        attn_out = self.attention(x)
        x = x + attn_out  # Residual connection
        
        # Post-attention refinement
        x = F.relu(self.bn_post_attn(self.conv_post_attn(x)))
        
        # Policy head
        policy_features = F.relu(self.policy_conv(x))
        policy_features = policy_features.reshape(policy_features.size(0), -1)
        logits = self.policy_fc(policy_features)
        
        # Apply action mask (set invalid actions to large negative value)
        if action_mask is not None:
            # Use -1e9 instead of -inf to avoid NaN in softmax when all actions masked
            logits = torch.where(
                action_mask.bool(),
                logits,
                torch.tensor(-1e9, device=logits.device, dtype=logits.dtype)
            )
        
        # Value head
        value_features = F.relu(self.value_conv(x))
        value_features = value_features.reshape(value_features.size(0), -1)
        value = F.relu(self.value_fc1(value_features))
        value = self.value_fc2(value)
        
        return logits, value
    
    def get_action_and_value(
        self,
        obs: torch.Tensor,
        action_mask: torch.Tensor,
        action: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Get action, log probability, entropy, and value.
        
        Args:
            obs: Observation tensor (B, 9, 9, C) or (B, C, 9, 9)
            action_mask: Boolean mask of valid actions (B, 729)
            action: Optional action tensor (B,)
        
        Returns:
            action: Sampled action (B,)
            log_prob: Log probability of action (B,)
            entropy: Policy entropy (B,)
            value: State value (B, 1)
        """
        logits, value = self.forward(obs, action_mask)
        
        # Safety check: ensure at least one valid action
        if action_mask is not None and torch.any(action_mask):
            # Verify we have valid probabilities after softmax
            probs = F.softmax(logits, dim=-1)
            
            # If all probs are NaN (shouldn't happen with -1e9), use uniform over valid actions
            if torch.any(torch.isnan(probs)):
                probs = action_mask.float()
                probs = probs / probs.sum(dim=-1, keepdim=True)
        else:
            # No valid actions - use uniform distribution as fallback
            probs = torch.ones_like(logits) / logits.shape[-1]
        
        # Create distribution
        dist = torch.distributions.Categorical(probs)
        
        # Sample or use provided action
        if action is None:
            action = dist.sample()
        
        # Get log probability and entropy
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        
        return action, log_prob, entropy, value
    
    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        """
        Get state value only.
        
        Args:
            obs: Observation tensor (B, 9, 9, C) or (B, C, 9, 9)
        
        Returns:
            value: State value (B, 1)
        """
        _, value = self.forward(obs, action_mask=None)
        return value


class ActorCritic(nn.Module):
    """
    Actor-Critic wrapper for the Sudoku network.
    
    This provides a clean interface for PPO training.
    """
    
    def __init__(
        self,
        input_channels: int = 23,
        base_channels: int = 128,
        num_residual_blocks: int = 4,
        num_attention_heads: int = 4
    ):
        super().__init__()
        
        self.network = SudokuNetwork(
            input_channels=input_channels,
            base_channels=base_channels,
            num_residual_blocks=num_residual_blocks,
            num_attention_heads=num_attention_heads
        )
    
    def forward(
        self,
        obs: torch.Tensor,
        action_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass returning logits and value."""
        return self.network(obs, action_mask)
    
    def get_action_and_value(
        self,
        obs: torch.Tensor,
        action_mask: torch.Tensor,
        action: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Get action, log prob, entropy, and value."""
        return self.network.get_action_and_value(obs, action_mask, action)
    
    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        """Get state value."""
        return self.network.get_value(obs)


if __name__ == "__main__":
    # Test the network
    print("Testing Sudoku Network...")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create network
    net = ActorCritic(
        input_channels=23,
        base_channels=128,
        num_residual_blocks=4,
        num_attention_heads=4
    ).to(device)
    
    # Test input
    batch_size = 4
    obs = torch.randn(batch_size, 9, 9, 23).to(device)
    action_mask = torch.rand(batch_size, 729).to(device) > 0.5
    
    # Forward pass
    logits, value = net(obs, action_mask)
    print(f"\nLogits shape: {logits.shape}")
    print(f"Value shape: {value.shape}")
    
    # Test action sampling
    action, log_prob, entropy, value = net.get_action_and_value(obs, action_mask)
    print(f"\nAction shape: {action.shape}")
    print(f"Log prob shape: {log_prob.shape}")
    print(f"Entropy shape: {entropy.shape}")
    print(f"Value shape: {value.shape}")
    
    # Count parameters
    total_params = sum(p.numel() for p in net.parameters())
    trainable_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    print("\n✓ Network test passed!")
