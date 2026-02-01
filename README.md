# Sudoku RL Environment

A custom **Gymnasium** (OpenAI Gym-style) environment for solving 9×9 Sudoku puzzles, specifically designed for reinforcement learning agents.

## Features

✅ **Full Gymnasium API** - Compatible with `gymnasium.Env`  
✅ **Rich State Representation** - Multi-channel observations with one-hot encoding, candidate masks, and violation detection  
✅ **Action Masking** - Invalid actions are automatically masked  
✅ **Curriculum Learning** - Adjustable difficulty levels (easy, medium, hard, expert)  
✅ **Comprehensive Rewards** - Rewards for valid moves, completing constraints, and solving puzzles  
✅ **PPO/A2C Ready** - Designed for modern RL algorithms  
✅ **Clean Code** - Modular, well-documented, type-annotated

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

```python
import gymnasium as gym
from sudoku_env import SudokuEnv

# Create environment
env = SudokuEnv(difficulty='medium', render_mode='human')

# Reset and get initial observation
observation, info = env.reset(seed=42)

# Take a step
action_mask = info['action_mask']
valid_actions = np.where(action_mask)[0]
action = np.random.choice(valid_actions)

observation, reward, terminated, truncated, info = env.step(action)

# Render
env.render()
```

Or use the registered environment:

```python
env = gym.make('Sudoku-v0', difficulty='hard')
```

## State Representation

The observation space is `Box(low=0, high=1, shape=(9, 9, 23))` with the following channels:

| Channels | Description |
|----------|-------------|
| 0-9 | One-hot encoding of current board (0=empty, 1-9=digits) |
| 10 | Fixed cells mask (given clues) |
| 11-19 | Valid candidate mask for each digit (1-9) |
| 20 | Row constraint violations |
| 21 | Column constraint violations |
| 22 | Box constraint violations |

## Action Space

The action space is `Discrete(729)` representing all possible `(row, col, digit)` combinations:
- **Total actions**: 9 × 9 × 9 = 729
- **Encoding**: `action = row * 81 + col * 9 + (digit - 1)`
- **Invalid actions** are masked in `info['action_mask']`

## Reward Structure

| Event | Reward |
|-------|--------|
| Valid placement | +0.5 |
| Completing a row/column/box | +2.0 |
| Solving the puzzle | +10.0 |
| Invalid move | -1.0 |
| Creating contradiction | -2.0 |
| Step penalty | -0.01 |

## Termination Conditions

Episodes terminate when:
- ✅ Puzzle is solved correctly
- ❌ A contradiction is detected (invalid state)
- ⏱️ Maximum steps exceeded (default: 500)

## Difficulty Levels

| Difficulty | Number of Givens |
|------------|------------------|
| Easy | 36-45 |
| Medium | 27-35 |
| Hard | 22-26 |
| Expert | 17-21 |

## API Reference

### `SudokuEnv`

```python
env = SudokuEnv(
    puzzle=None,           # Optional 9×9 numpy array
    difficulty='medium',   # 'easy', 'medium', 'hard', 'expert'
    max_steps=500,        # Maximum steps per episode
    render_mode='human'   # 'human' or 'ansi'
)
```

#### Methods

- `reset(seed=None, options=None)` - Reset environment
- `step(action)` - Execute action
- `render()` - Display current board
- `close()` - Cleanup resources

#### Info Dictionary

The `info` dict returned by `step()` and `reset()` contains:

```python
{
    'action_mask': np.ndarray,  # Boolean array of valid actions
    'step_count': int,          # Current step number
    'num_filled': int,          # Number of filled cells
    'is_valid': bool,           # Whether state is valid
    'invalid_action': bool      # Whether last action was invalid
}
```

## Utility Functions

The `sudoku_utils.py` module provides helpful functions:

- `is_valid_sudoku(board)` - Check if board is valid
- `is_solved(board)` - Check if puzzle is solved
- `get_difficulty(board)` - Estimate difficulty
- `augment_puzzle(board)` - Apply symmetry transformations
- `permute_digits(board)` - Randomly permute digits
- `print_puzzle(board)` - Pretty-print puzzle
- And more...

## Examples

### Basic Usage

```python
from sudoku_env import SudokuEnv

env = SudokuEnv(difficulty='easy', render_mode='human')
observation, info = env.reset()

env.render()
print(f"Valid actions: {np.sum(info['action_mask'])}")
```

### Custom Puzzle

```python
import numpy as np

puzzle = np.array([
    [5, 3, 0, 0, 7, 0, 0, 0, 0],
    [6, 0, 0, 1, 9, 5, 0, 0, 0],
    # ... rest of puzzle
])

env = SudokuEnv(puzzle=puzzle)
observation, info = env.reset()
```

### Random Agent

```python
env = SudokuEnv(difficulty='medium')
observation, info = env.reset()

done = False
total_reward = 0

while not done:
    # Get valid actions
    action_mask = info['action_mask']
    valid_actions = np.where(action_mask)[0]
    
    if len(valid_actions) == 0:
        break
    
    # Sample random action
    action = np.random.choice(valid_actions)
    
    # Execute
    observation, reward, terminated, truncated, info = env.step(action)
    total_reward += reward
    done = terminated or truncated

print(f"Total reward: {total_reward}")
```

### With Stable-Baselines3 (PPO)

```python
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

# Create vectorized environments
env = make_vec_env(lambda: SudokuEnv(difficulty='medium'), n_envs=4)

# Train PPO agent
model = PPO('MlpPolicy', env, verbose=1)
model.learn(total_timesteps=100000)

# Evaluate
obs = env.reset()
for _ in range(100):
    action, _states = model.predict(obs, deterministic=True)
    obs, rewards, dones, info = env.step(action)
```

## Running Examples

```bash
python example_usage.py
```

This runs 8 comprehensive examples demonstrating all features.

## Environment Design Principles

1. **Clean Separation** - Environment logic is separate from solver logic
2. **Modular Design** - Easy to extend and customize
3. **Efficient** - Optimized for vectorized environments
4. **Type Safe** - Full type annotations
5. **Well Tested** - Comprehensive utility functions
6. **RL-First** - Designed specifically for RL training

## Compatibility

- ✅ Works with **PPO**, **A2C**, **DQN**, and other RL algorithms
- ✅ Compatible with **Stable-Baselines3**
- ✅ Supports **vectorized environments**
- ✅ Action masking for invalid moves
- ✅ Curriculum learning ready

## File Structure

```
sudoku-rl/
├── sudoku_env.py        # Main environment implementation
├── sudoku_utils.py      # Utility functions
├── example_usage.py     # Comprehensive examples
├── requirements.txt     # Dependencies
└── README.md           # This file
```

## Advanced Features

### Action Masking

The environment provides action masks to prevent invalid moves:

```python
observation, info = env.reset()
action_mask = info['action_mask']  # Shape: (729,)
valid_actions = np.where(action_mask)[0]
```

### Curriculum Learning

Train agents progressively on harder puzzles:

```python
difficulties = ['easy', 'medium', 'hard', 'expert']
for difficulty in difficulties:
    env = SudokuEnv(difficulty=difficulty)
    # Train agent...
```

### Symmetry Augmentation

Use utility functions to augment puzzles:

```python
from sudoku_utils import augment_puzzle

puzzle = env.reset()[0]
augmented = augment_puzzle(puzzle, seed=42)
```

## Tips for RL Training

1. **Start with easy puzzles** and gradually increase difficulty
2. **Use action masking** to improve sample efficiency
3. **Monitor the number of filled cells** as a proxy metric
4. **Reward shaping** may help - adjust reward values as needed
5. **Curriculum learning** is highly recommended
6. **Consider using a CNN policy** to exploit spatial structure

## Contributing

This environment is designed to be extensible. Feel free to:
- Add new reward functions
- Implement advanced observation encodings
- Create custom curriculum strategies
- Add puzzle datasets

## License

MIT License - Feel free to use for research or commercial projects.

## Citation

If you use this environment in your research, please cite:

```bibtex
@software{sudoku_rl_env,
  title = {Sudoku Gymnasium Environment for Reinforcement Learning},
  author = {GitHub Copilot},
  year = {2026},
  url = {https://github.com/SlyfingNeed/sudoku-rl}
}
```

## Troubleshooting

**Q: Actions are always masked?**  
A: Check that your puzzle has a valid solution. Use `sudoku_utils.count_solutions()`.

**Q: Reward is always negative?**  
A: The agent may be making invalid moves. Ensure action masking is properly implemented.

**Q: Training is slow?**  
A: Use vectorized environments with `make_vec_env()` and reduce `max_steps`.

## Acknowledgments

Built using **Gymnasium** (formerly OpenAI Gym) for reinforcement learning research.
