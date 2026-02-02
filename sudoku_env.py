import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Dict, Tuple, Optional, List
import copy


class SudokuEnv(gym.Env):
    """
    A Gymnasium environment for solving 9×9 Sudoku puzzles.
    
    Observation Space:
        Box(low=0, high=1, shape=(9, 9, C)) where C includes:
        - Current board (10 channels: one-hot for digits 0-9, 0=empty)
        - Fixed-cell mask (1 channel)
        - Valid-candidate mask (9 channels, one per digit)
        - Constraint violation mask (3 channels: row, col, box)
        Total: 23 channels
    
    Action Space:
        Discrete(729) representing (row, col, digit) combinations
        Mapped as: action = row * 81 + col * 9 + (digit - 1)
    
    Rewards:
        +0.5: Valid placement
        +2.0: Completing a row, column, or box
        +10.0: Solving the puzzle
        -1.0: Invalid move
        -2.0: Creating a contradiction
        -0.01: Step penalty (encourages efficiency)
    """
    
    metadata = {'render_modes': ['human', 'ansi'], 'render_fps': 1}
    
    def __init__(
        self,
        puzzle: Optional[np.ndarray] = None,
        difficulty: str = 'medium',
        max_steps: int = 500,
        render_mode: Optional[str] = None
    ):
        """
        Initialize the Sudoku environment.
        
        Args:
            puzzle: Optional 9×9 numpy array with initial puzzle (0 for empty)
            difficulty: Difficulty level ('easy', 'medium', 'hard', 'expert')
            max_steps: Maximum number of steps before episode terminates
            render_mode: Rendering mode ('human' or 'ansi')
        """
        super().__init__()
        
        self.render_mode = render_mode
        self.max_steps = max_steps
        self.difficulty = difficulty
        
        # Define observation space: (9, 9, 23)
        # 10 channels: one-hot encoding (0-9)
        # 1 channel: fixed cells mask
        # 9 channels: valid candidates per digit
        # 3 channels: constraint violations (row, col, box)
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(9, 9, 23),
            dtype=np.float32
        )
        
        # Define action space: 729 discrete actions (9×9×9)
        self.action_space = spaces.Discrete(729)
        
        # Internal state
        self.initial_puzzle = puzzle
        self.current_board = None
        self.fixed_cells = None
        self.step_count = 0
        self.solution = None
        
        # Difficulty to number of givens mapping
        self.difficulty_map = {
            'easy': (36, 45),
            'medium': (27, 35),
            'hard': (22, 26),
            'expert': (17, 21)
        }
    
    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[dict] = None
    ) -> Tuple[np.ndarray, Dict]:
        """
        Reset the environment to initial state.
        
        Args:
            seed: Random seed for reproducibility
            options: Optional dict with 'puzzle' key to override initial puzzle
        
        Returns:
            observation: Initial state observation
            info: Additional information including action mask
        """
        super().reset(seed=seed)
        
        # Get puzzle from options or use default
        if options and 'puzzle' in options:
            puzzle = options['puzzle']
        elif self.initial_puzzle is not None:
            puzzle = self.initial_puzzle.copy()
        else:
            # Generate a random puzzle
            puzzle = self._generate_puzzle()
        
        self.current_board = puzzle.copy()
        self.fixed_cells = (puzzle != 0).astype(np.float32)
        self.step_count = 0
        
        # Store solution for validation (in practice, you'd generate solvable puzzles)
        self.solution = self._solve_puzzle(puzzle.copy())
        
        observation = self._get_observation()
        info = self._get_info()
        
        return observation, info
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Execute one step in the environment.
        
        Args:
            action: Integer action in range [0, 728]
        
        Returns:
            observation: New state observation
            reward: Reward for this step
            terminated: Whether episode has ended
            truncated: Whether episode was truncated
            info: Additional information
        """
        self.step_count += 1
        
        # Decode action
        row, col, digit = self._decode_action(action)
        
        # Get current info for action mask
        info = self._get_info()
        action_mask = info['action_mask']
        
        # Check if action is masked (invalid)
        if not action_mask[action]:
            reward = -0.1  # Reduced penalty to not dominate learning
            terminated = False
            truncated = self.step_count >= self.max_steps
            observation = self._get_observation()
            info['invalid_action'] = True
            return observation, reward, terminated, truncated, info
        
        # Apply action
        old_board = self.current_board.copy()
        self.current_board[row, col] = digit
        
        # Calculate reward
        reward = self._calculate_reward(old_board, row, col, digit)
        
        # Check termination conditions
        terminated = self._is_solved()
        truncated = self.step_count >= self.max_steps
        
        # Check for contradictions (dead-end state)
        if self._has_contradiction():
            reward = -2.0
            terminated = True
        
        observation = self._get_observation()
        info = self._get_info()
        
        # Terminate early if no valid actions remain (dead-end)
        if not terminated and not info['action_mask'].any():
            reward = -1.0  # Penalty for reaching a dead-end
            terminated = True
            info['dead_end'] = True
        
        return observation, reward, terminated, truncated, info
    
    def render(self):
        """
        Render the current board state.
        
        Returns:
            If render_mode is 'ansi', returns string representation
        """
        if self.render_mode is None:
            return
        
        board_str = self._render_board()
        
        if self.render_mode == 'human':
            print(board_str)
        elif self.render_mode == 'ansi':
            return board_str
    
    def close(self):
        """Clean up resources."""
        pass
    
    # ==================== Private Methods ====================
    
    def _decode_action(self, action: int) -> Tuple[int, int, int]:
        """
        Decode flat action into (row, col, digit).
        
        Args:
            action: Integer in range [0, 728]
        
        Returns:
            (row, col, digit) where digit is in [1, 9]
        """
        row = action // 81
        col = (action % 81) // 9
        digit = (action % 9) + 1
        return row, col, digit
    
    def _encode_action(self, row: int, col: int, digit: int) -> int:
        """
        Encode (row, col, digit) into flat action.
        
        Args:
            row: Row index [0, 8]
            col: Column index [0, 8]
            digit: Digit [1, 9]
        
        Returns:
            Flat action index
        """
        return row * 81 + col * 9 + (digit - 1)
    
    def _get_observation(self) -> np.ndarray:
        """
        Build the observation tensor with all channels.
        
        Returns:
            (9, 9, 23) numpy array
        """
        obs = np.zeros((9, 9, 23), dtype=np.float32)
        
        # Channels 0-9: One-hot encoding of current board
        for i in range(9):
            for j in range(9):
                digit = int(self.current_board[i, j])
                obs[i, j, digit] = 1.0
        
        # Channel 10: Fixed cells mask
        obs[:, :, 10] = self.fixed_cells
        
        # Channels 11-19: Valid candidates per digit
        candidates = self._get_candidates()
        for digit in range(1, 10):
            obs[:, :, 10 + digit] = candidates[:, :, digit - 1]
        
        # Channels 20-22: Constraint violations (row, col, box)
        violations = self._get_constraint_violations()
        obs[:, :, 20:23] = violations
        
        return obs
    
    def _get_info(self) -> Dict:
        """
        Get additional information including action mask.
        
        Returns:
            Dictionary with 'action_mask' and other metadata
        """
        action_mask = self._get_action_mask()
        
        info = {
            'action_mask': action_mask,
            'step_count': self.step_count,
            'num_filled': np.sum(self.current_board != 0),
            'is_valid': self._is_valid_state(),
            'invalid_action': False
        }
        
        return info
    
    def _get_action_mask(self) -> np.ndarray:
        """
        Generate action mask for valid actions.
        
        Returns:
            Boolean array of shape (729,) indicating valid actions
        """
        mask = np.zeros(729, dtype=bool)
        candidates = self._get_candidates()
        
        for row in range(9):
            for col in range(9):
                # Skip fixed cells
                if self.fixed_cells[row, col]:
                    continue
                
                # Skip already filled cells
                if self.current_board[row, col] != 0:
                    continue
                
                # Allow only valid candidates
                for digit in range(1, 10):
                    if candidates[row, col, digit - 1]:
                        action = self._encode_action(row, col, digit)
                        mask[action] = True
        
        return mask
    
    def _get_candidates(self) -> np.ndarray:
        """
        Compute valid candidates for each empty cell.
        
        Returns:
            (9, 9, 9) boolean array where [i, j, d-1] indicates
            if digit d is a valid candidate for cell (i, j)
        """
        candidates = np.ones((9, 9, 9), dtype=np.float32)
        
        for row in range(9):
            for col in range(9):
                # If cell is filled, no candidates
                if self.current_board[row, col] != 0:
                    candidates[row, col, :] = 0
                    continue
                
                # Check which digits are already used in row, col, box
                used_digits = set()
                
                # Row
                used_digits.update(self.current_board[row, :])
                
                # Column
                used_digits.update(self.current_board[:, col])
                
                # Box
                box_row, box_col = 3 * (row // 3), 3 * (col // 3)
                box = self.current_board[box_row:box_row+3, box_col:box_col+3]
                used_digits.update(box.flatten())
                
                # Remove 0 (empty)
                used_digits.discard(0)
                
                # Mark invalid candidates
                for digit in used_digits:
                    candidates[row, col, int(digit) - 1] = 0
        
        return candidates
    
    def _get_constraint_violations(self) -> np.ndarray:
        """
        Compute constraint violations for each cell.
        
        Returns:
            (9, 9, 3) array with violation masks for row, col, box
        """
        violations = np.zeros((9, 9, 3), dtype=np.float32)
        
        for row in range(9):
            for col in range(9):
                digit = self.current_board[row, col]
                if digit == 0:
                    continue
                
                # Check row violations
                if np.sum(self.current_board[row, :] == digit) > 1:
                    violations[row, col, 0] = 1.0
                
                # Check column violations
                if np.sum(self.current_board[:, col] == digit) > 1:
                    violations[row, col, 1] = 1.0
                
                # Check box violations
                box_row, box_col = 3 * (row // 3), 3 * (col // 3)
                box = self.current_board[box_row:box_row+3, box_col:box_col+3]
                if np.sum(box == digit) > 1:
                    violations[row, col, 2] = 1.0
        
        return violations
    
    def _calculate_reward(
        self,
        old_board: np.ndarray,
        row: int,
        col: int,
        digit: int
    ) -> float:
        """
        Calculate reward for placing a digit.
        
        Args:
            old_board: Board state before action
            row: Row of placement
            col: Column of placement
            digit: Digit placed
        
        Returns:
            Reward value
        """
        reward = 0.0
        
        # Step penalty to encourage efficiency
        reward -= 0.01
        
        # Base reward for valid placement (increased to encourage valid moves)
        reward += 1.0
        
        # Bonus for completing a row, column, or box
        if self._is_row_complete(row):
            reward += 2.0
        if self._is_col_complete(col):
            reward += 2.0
        if self._is_box_complete(row, col):
            reward += 2.0
        
        # Large bonus for solving the puzzle
        if self._is_solved():
            reward += 10.0
        
        return reward
    
    def _is_row_complete(self, row: int) -> bool:
        """Check if a row is completely and correctly filled."""
        row_vals = self.current_board[row, :]
        return (np.sum(row_vals != 0) == 9 and 
                len(set(row_vals)) == 9 and 
                0 not in row_vals)
    
    def _is_col_complete(self, col: int) -> bool:
        """Check if a column is completely and correctly filled."""
        col_vals = self.current_board[:, col]
        return (np.sum(col_vals != 0) == 9 and 
                len(set(col_vals)) == 9 and 
                0 not in col_vals)
    
    def _is_box_complete(self, row: int, col: int) -> bool:
        """Check if a 3×3 box is completely and correctly filled."""
        box_row, box_col = 3 * (row // 3), 3 * (col // 3)
        box = self.current_board[box_row:box_row+3, box_col:box_col+3].flatten()
        return (np.sum(box != 0) == 9 and 
                len(set(box)) == 9 and 
                0 not in box)
    
    def _is_solved(self) -> bool:
        """Check if the puzzle is completely solved."""
        # All cells filled
        if np.sum(self.current_board == 0) > 0:
            return False
        
        # No constraint violations
        if self._has_contradiction():
            return False
        
        # Check all rows, columns, and boxes
        for i in range(9):
            if not self._is_row_complete(i):
                return False
            if not self._is_col_complete(i):
                return False
        
        return True
    
    def _has_contradiction(self) -> bool:
        """Check if current state has any constraint violations."""
        violations = self._get_constraint_violations()
        return np.any(violations > 0)
    
    def _is_valid_state(self) -> bool:
        """Check if current state is valid (no contradictions)."""
        return not self._has_contradiction()
    
    def _generate_puzzle(self) -> np.ndarray:
        """
        Generate a random Sudoku puzzle based on difficulty.
        
        Returns:
            9×9 numpy array with puzzle (0 for empty)
        """
        # Start with a valid solved board
        board = self._generate_solved_board()
        
        # Remove digits based on difficulty
        min_givens, max_givens = self.difficulty_map[self.difficulty]
        num_givens = self.np_random.integers(min_givens, max_givens + 1)
        
        # Create mask of cells to keep
        flat_indices = self.np_random.choice(81, size=num_givens, replace=False)
        mask = np.zeros(81, dtype=bool)
        mask[flat_indices] = True
        mask = mask.reshape(9, 9)
        
        puzzle = np.where(mask, board, 0)
        return puzzle
    
    def _generate_solved_board(self) -> np.ndarray:
        """
        Generate a valid solved Sudoku board.
        
        Returns:
            9×9 numpy array with complete valid solution
        """
        # Start with a base pattern and permute
        base = np.array([
            [1, 2, 3, 4, 5, 6, 7, 8, 9],
            [4, 5, 6, 7, 8, 9, 1, 2, 3],
            [7, 8, 9, 1, 2, 3, 4, 5, 6],
            [2, 3, 4, 5, 6, 7, 8, 9, 1],
            [5, 6, 7, 8, 9, 1, 2, 3, 4],
            [8, 9, 1, 2, 3, 4, 5, 6, 7],
            [3, 4, 5, 6, 7, 8, 9, 1, 2],
            [6, 7, 8, 9, 1, 2, 3, 4, 5],
            [9, 1, 2, 3, 4, 5, 6, 7, 8]
        ])
        
        # Apply random permutations for variety
        # Shuffle digit mapping
        digit_perm = self.np_random.permutation(9) + 1
        board = np.vectorize(lambda x: digit_perm[x - 1])(base)
        
        # Shuffle rows within bands
        for band in range(3):
            rows = np.arange(band * 3, band * 3 + 3)
            shuffled = self.np_random.permutation(rows)
            board[band*3:band*3+3] = board[shuffled]
        
        # Shuffle columns within stacks
        for stack in range(3):
            cols = np.arange(stack * 3, stack * 3 + 3)
            shuffled = self.np_random.permutation(cols)
            board[:, stack*3:stack*3+3] = board[:, shuffled]
        
        # Shuffle bands
        bands = [board[i*3:(i+1)*3, :] for i in range(3)]
        self.np_random.shuffle(bands)
        board = np.vstack(bands)
        
        # Shuffle stacks
        stacks = [board[:, i*3:(i+1)*3] for i in range(3)]
        self.np_random.shuffle(stacks)
        board = np.hstack(stacks)
        
        return board
    
    def _solve_puzzle(self, board: np.ndarray) -> Optional[np.ndarray]:
        """
        Solve a Sudoku puzzle using backtracking.
        
        Args:
            board: 9×9 numpy array with puzzle
        
        Returns:
            Solved board or None if unsolvable
        """
        board = board.copy()
        if self._solve_backtrack(board):
            return board
        return None
    
    def _solve_backtrack(self, board: np.ndarray) -> bool:
        """
        Recursive backtracking solver.
        
        Args:
            board: Board to solve (modified in place)
        
        Returns:
            True if solved, False otherwise
        """
        # Find empty cell
        empty = self._find_empty(board)
        if empty is None:
            return True  # Solved
        
        row, col = empty
        
        # Try digits 1-9
        for digit in range(1, 10):
            if self._is_valid_placement(board, row, col, digit):
                board[row, col] = digit
                
                if self._solve_backtrack(board):
                    return True
                
                board[row, col] = 0  # Backtrack
        
        return False
    
    def _find_empty(self, board: np.ndarray) -> Optional[Tuple[int, int]]:
        """Find first empty cell in board."""
        for i in range(9):
            for j in range(9):
                if board[i, j] == 0:
                    return (i, j)
        return None
    
    def _is_valid_placement(
        self,
        board: np.ndarray,
        row: int,
        col: int,
        digit: int
    ) -> bool:
        """Check if placing digit at (row, col) is valid."""
        # Check row
        if digit in board[row, :]:
            return False
        
        # Check column
        if digit in board[:, col]:
            return False
        
        # Check box
        box_row, box_col = 3 * (row // 3), 3 * (col // 3)
        box = board[box_row:box_row+3, box_col:box_col+3]
        if digit in box:
            return False
        
        return True
    
    def _render_board(self) -> str:
        """
        Render the board as ASCII art.
        
        Returns:
            String representation of the board
        """
        lines = []
        lines.append("╔═══════╤═══════╤═══════╗")
        
        for i in range(9):
            row_str = "║ "
            for j in range(9):
                digit = int(self.current_board[i, j])
                
                # Check if cell has violation
                violations = self._get_constraint_violations()
                has_violation = np.any(violations[i, j, :] > 0)
                
                if digit == 0:
                    cell_str = "·"
                elif has_violation:
                    cell_str = f"!{digit}!"  # Mark conflicts
                elif self.fixed_cells[i, j]:
                    cell_str = str(digit)
                else:
                    cell_str = str(digit)
                
                row_str += cell_str + " "
                
                if (j + 1) % 3 == 0 and j < 8:
                    row_str += "│ "
            
            row_str += "║"
            lines.append(row_str)
            
            if (i + 1) % 3 == 0 and i < 8:
                lines.append("╟───────┼───────┼───────╢")
        
        lines.append("╚═══════╧═══════╧═══════╝")
        lines.append(f"Steps: {self.step_count}/{self.max_steps}")
        lines.append(f"Filled: {np.sum(self.current_board != 0)}/81")
        
        return "\n".join(lines)


# Register environment with Gymnasium
gym.register(
    id='Sudoku-v0',
    entry_point='sudoku_env:SudokuEnv',
    max_episode_steps=500,
)
