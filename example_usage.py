"""
Example usage of the Sudoku Gymnasium Environment.

Demonstrates:
1. Basic environment usage
2. Random agent
3. Action masking
4. Curriculum learning with different difficulties
5. Environment vectorization (for parallel training)
"""

import numpy as np
import gymnasium as gym
from sudoku_env import SudokuEnv
from sudoku_utils import print_puzzle, is_solved, get_difficulty


def example_basic_usage():
    """Basic example of environment interaction."""
    print("\n" + "="*60)
    print("EXAMPLE 1: Basic Environment Usage")
    print("="*60)
    
    # Create environment
    env = SudokuEnv(difficulty='easy', render_mode='human')
    
    # Reset environment
    observation, info = env.reset(seed=42)
    print(f"\nObservation shape: {observation.shape}")
    print(f"Number of filled cells: {info['num_filled']}")
    print(f"Is valid state: {info['is_valid']}")
    
    # Initial render
    print("\nInitial puzzle:")
    env.render()
    
    # Take a few random valid actions
    print("\nTaking 5 random valid actions...")
    for step in range(5):
        # Get action mask
        action_mask = info['action_mask']
        valid_actions = np.where(action_mask)[0]
        
        if len(valid_actions) == 0:
            print("No valid actions available!")
            break
        
        # Sample random valid action
        action = np.random.choice(valid_actions)
        
        # Decode action for display
        row = action // 81
        col = (action % 81) // 9
        digit = (action % 9) + 1
        
        print(f"\nStep {step + 1}: Place {digit} at ({row}, {col})")
        
        # Execute action
        observation, reward, terminated, truncated, info = env.step(action)
        
        print(f"Reward: {reward:.2f}")
        print(f"Filled cells: {info['num_filled']}/81")
        
        if terminated:
            print("Episode terminated!")
            break
        if truncated:
            print("Episode truncated!")
            break
    
    # Final render
    print("\nFinal board:")
    env.render()
    
    env.close()


def example_random_agent():
    """Example of a random agent with action masking."""
    print("\n" + "="*60)
    print("EXAMPLE 2: Random Agent with Action Masking")
    print("="*60)
    
    env = SudokuEnv(difficulty='easy', render_mode='human', max_steps=100)
    
    observation, info = env.reset(seed=123)
    
    print("\nInitial puzzle:")
    env.render()
    
    total_reward = 0
    steps = 0
    
    while True:
        # Get valid actions
        action_mask = info['action_mask']
        valid_actions = np.where(action_mask)[0]
        
        if len(valid_actions) == 0:
            print("\nNo valid actions - puzzle may be unsolvable!")
            break
        
        # Sample random valid action
        action = np.random.choice(valid_actions)
        
        # Execute
        observation, reward, terminated, truncated, info = env.step(action)
        
        total_reward += reward
        steps += 1
        
        if terminated or truncated:
            break
    
    print(f"\nEpisode finished!")
    print(f"Total steps: {steps}")
    print(f"Total reward: {total_reward:.2f}")
    print(f"Solved: {terminated and info['is_valid']}")
    
    env.render()
    env.close()


def example_with_specific_puzzle():
    """Example using a specific puzzle."""
    print("\n" + "="*60)
    print("EXAMPLE 3: Custom Puzzle")
    print("="*60)
    
    # Define a puzzle (0 for empty)
    puzzle = np.array([
        [5, 3, 0, 0, 7, 0, 0, 0, 0],
        [6, 0, 0, 1, 9, 5, 0, 0, 0],
        [0, 9, 8, 0, 0, 0, 0, 6, 0],
        [8, 0, 0, 0, 6, 0, 0, 0, 3],
        [4, 0, 0, 8, 0, 3, 0, 0, 1],
        [7, 0, 0, 0, 2, 0, 0, 0, 6],
        [0, 6, 0, 0, 0, 0, 2, 8, 0],
        [0, 0, 0, 4, 1, 9, 0, 0, 5],
        [0, 0, 0, 0, 8, 0, 0, 7, 9]
    ])
    
    print("\nCustom puzzle:")
    print_puzzle(puzzle, "Input Puzzle")
    print(f"Difficulty: {get_difficulty(puzzle)}")
    
    env = SudokuEnv(puzzle=puzzle, render_mode='human')
    observation, info = env.reset()
    
    env.render()
    
    print(f"\nAction space size: {env.action_space.n}")
    print(f"Observation space shape: {env.observation_space.shape}")
    print(f"Valid actions: {np.sum(info['action_mask'])}")
    
    env.close()


def example_curriculum_learning():
    """Example of curriculum learning across difficulties."""
    print("\n" + "="*60)
    print("EXAMPLE 4: Curriculum Learning")
    print("="*60)
    
    difficulties = ['easy', 'medium', 'hard', 'expert']
    
    for difficulty in difficulties:
        print(f"\n{'─'*60}")
        print(f"Difficulty: {difficulty.upper()}")
        print(f"{'─'*60}")
        
        env = SudokuEnv(difficulty=difficulty, max_steps=200)
        observation, info = env.reset(seed=42)
        
        print(f"Initial filled cells: {info['num_filled']}/81")
        print(f"Valid actions: {np.sum(info['action_mask'])}")
        
        # Run a few steps with random agent
        total_reward = 0
        for _ in range(10):
            action_mask = info['action_mask']
            valid_actions = np.where(action_mask)[0]
            
            if len(valid_actions) == 0:
                break
            
            action = np.random.choice(valid_actions)
            observation, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            
            if terminated or truncated:
                break
        
        print(f"Reward after 10 steps: {total_reward:.2f}")
        print(f"Cells filled: {info['num_filled']}/81")
        
        env.close()


def example_observation_channels():
    """Example exploring observation channels."""
    print("\n" + "="*60)
    print("EXAMPLE 5: Observation Channels Breakdown")
    print("="*60)
    
    env = SudokuEnv(difficulty='medium')
    observation, info = env.reset(seed=99)
    
    print(f"\nObservation shape: {observation.shape}")
    print(f"Total channels: {observation.shape[2]}")
    
    print("\nChannel breakdown:")
    print("  Channels 0-9:   One-hot encoding (digits 0-9)")
    print("  Channel 10:     Fixed cells mask")
    print("  Channels 11-19: Valid candidates per digit (1-9)")
    print("  Channels 20-22: Constraint violations (row, col, box)")
    
    # Show some statistics
    print(f"\nFixed cells: {np.sum(observation[:, :, 10]):.0f}")
    
    # Count total valid candidates
    total_candidates = np.sum(observation[:, :, 11:20])
    empty_cells = 81 - np.sum(observation[:, :, 10])
    print(f"Empty cells: {empty_cells:.0f}")
    print(f"Total valid candidates: {total_candidates:.0f}")
    print(f"Average candidates per empty cell: {total_candidates / max(empty_cells, 1):.2f}")
    
    # Check for violations
    total_violations = np.sum(observation[:, :, 20:23])
    print(f"Total constraint violations: {total_violations:.0f}")
    
    env.close()


def example_masked_discrete_action():
    """Example showing action masking in detail."""
    print("\n" + "="*60)
    print("EXAMPLE 6: Action Masking Details")
    print("="*60)
    
    env = SudokuEnv(difficulty='easy')
    observation, info = env.reset(seed=77)
    
    action_mask = info['action_mask']
    
    print(f"\nTotal possible actions: {env.action_space.n}")
    print(f"Valid actions: {np.sum(action_mask)}")
    print(f"Invalid actions: {np.sum(~action_mask)}")
    
    # Find a valid action and decode it
    valid_actions = np.where(action_mask)[0]
    if len(valid_actions) > 0:
        action = valid_actions[0]
        row = action // 81
        col = (action % 81) // 9
        digit = (action % 9) + 1
        
        print(f"\nFirst valid action: {action}")
        print(f"  Decoded: row={row}, col={col}, digit={digit}")
        
        # Execute it
        print(f"\nExecuting action...")
        observation, reward, terminated, truncated, info = env.step(action)
        print(f"  Reward: {reward:.2f}")
        print(f"  New valid actions: {np.sum(info['action_mask'])}")
    
    # Try an invalid action
    invalid_actions = np.where(~action_mask)[0]
    if len(invalid_actions) > 0:
        invalid_action = invalid_actions[0]
        print(f"\nTrying invalid action: {invalid_action}")
        observation, reward, terminated, truncated, info = env.step(invalid_action)
        print(f"  Reward: {reward:.2f}")
        print(f"  Invalid action flag: {info.get('invalid_action', False)}")
    
    env.close()


def example_register_and_make():
    """Example using gym.make() with registered environment."""
    print("\n" + "="*60)
    print("EXAMPLE 7: Using gym.make() with Registration")
    print("="*60)
    
    # Environment is already registered in sudoku_env.py
    env = gym.make('Sudoku-v0', difficulty='hard', render_mode='human')
    
    print(f"Environment created: {env.spec.id}")
    print(f"Max episode steps: {env.spec.max_episode_steps}")
    
    observation, info = env.reset(seed=2026)
    
    print(f"\nInitial state:")
    env.render()
    
    env.close()


def example_episode_rollout():
    """Complete episode with step-by-step details."""
    print("\n" + "="*60)
    print("EXAMPLE 8: Complete Episode Rollout (First 20 Steps)")
    print("="*60)
    
    env = SudokuEnv(difficulty='easy', max_steps=500)
    observation, info = env.reset(seed=2024)
    
    print("\nInitial board:")
    env.render()
    
    episode_rewards = []
    
    for step in range(20):
        action_mask = info['action_mask']
        valid_actions = np.where(action_mask)[0]
        
        if len(valid_actions) == 0:
            print("\nNo valid actions!")
            break
        
        # Random action
        action = np.random.choice(valid_actions)
        row = action // 81
        col = (action % 81) // 9
        digit = (action % 9) + 1
        
        observation, reward, terminated, truncated, info = env.step(action)
        episode_rewards.append(reward)
        
        print(f"\nStep {step + 1}: ({row}, {col}) <- {digit}")
        print(f"  Reward: {reward:+.2f} | Cumulative: {sum(episode_rewards):+.2f}")
        print(f"  Filled: {info['num_filled']}/81 | Valid: {info['is_valid']}")
        
        if terminated:
            print("\n✓ Puzzle solved!" if info['is_valid'] else "\n✗ Invalid state!")
            break
        if truncated:
            print("\n⊗ Max steps reached!")
            break
    
    print(f"\nFinal board:")
    env.render()
    
    print(f"\nEpisode statistics:")
    print(f"  Total steps: {len(episode_rewards)}")
    print(f"  Total reward: {sum(episode_rewards):.2f}")
    print(f"  Average reward: {np.mean(episode_rewards):.2f}")
    print(f"  Min reward: {min(episode_rewards):.2f}")
    print(f"  Max reward: {max(episode_rewards):.2f}")
    
    env.close()


if __name__ == "__main__":
    print("\n" + "="*60)
    print("Sudoku Gymnasium Environment - Example Usage")
    print("="*60)
    
    # Run all examples
    example_basic_usage()
    example_random_agent()
    example_with_specific_puzzle()
    example_curriculum_learning()
    example_observation_channels()
    example_masked_discrete_action()
    example_register_and_make()
    example_episode_rollout()
    
    print("\n" + "="*60)
    print("All examples completed!")
    print("="*60)
