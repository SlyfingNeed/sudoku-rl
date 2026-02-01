import numpy as np
from typing import List, Tuple, Optional


def is_valid_sudoku(board: np.ndarray) -> bool:
    """
    Check if a Sudoku board is valid (no rule violations).
    
    Args:
        board: 9×9 numpy array (0 for empty cells)
    
    Returns:
        True if valid, False otherwise
    """
    if board.shape != (9, 9):
        return False
    
    # Check rows
    for row in range(9):
        digits = board[row, board[row, :] != 0]
        if len(digits) != len(set(digits)):
            return False
    
    # Check columns
    for col in range(9):
        digits = board[board[:, col] != 0, col]
        if len(digits) != len(set(digits)):
            return False
    
    # Check boxes
    for box_row in range(0, 9, 3):
        for box_col in range(0, 9, 3):
            box = board[box_row:box_row+3, box_col:box_col+3].flatten()
            digits = box[box != 0]
            if len(digits) != len(set(digits)):
                return False
    
    return True


def is_solved(board: np.ndarray) -> bool:
    """
    Check if a Sudoku board is completely solved.
    
    Args:
        board: 9×9 numpy array
    
    Returns:
        True if solved, False otherwise
    """
    if not is_valid_sudoku(board):
        return False
    
    # Check all cells are filled
    if np.any(board == 0):
        return False
    
    # Check all rows have 1-9
    for row in range(9):
        if set(board[row, :]) != set(range(1, 10)):
            return False
    
    return True


def count_solutions(board: np.ndarray, limit: int = 2) -> int:
    """
    Count the number of solutions for a Sudoku puzzle.
    
    Args:
        board: 9×9 numpy array with puzzle
        limit: Maximum number of solutions to find
    
    Returns:
        Number of solutions (up to limit)
    """
    board = board.copy()
    solutions = [0]  # Use list to allow modification in nested function
    
    def solve(b):
        if solutions[0] >= limit:
            return
        
        # Find empty cell
        empty = None
        for i in range(9):
            for j in range(9):
                if b[i, j] == 0:
                    empty = (i, j)
                    break
            if empty:
                break
        
        if empty is None:
            solutions[0] += 1
            return
        
        row, col = empty
        
        for digit in range(1, 10):
            if is_valid_placement(b, row, col, digit):
                b[row, col] = digit
                solve(b)
                b[row, col] = 0
    
    solve(board)
    return solutions[0]


def is_valid_placement(
    board: np.ndarray,
    row: int,
    col: int,
    digit: int
) -> bool:
    """
    Check if placing a digit at (row, col) is valid.
    
    Args:
        board: 9×9 numpy array
        row: Row index
        col: Column index
        digit: Digit to place (1-9)
    
    Returns:
        True if placement is valid
    """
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


def get_difficulty(board: np.ndarray) -> str:
    """
    Estimate the difficulty of a Sudoku puzzle.
    
    Args:
        board: 9×9 numpy array with puzzle
    
    Returns:
        Difficulty string: 'easy', 'medium', 'hard', or 'expert'
    """
    num_givens = np.sum(board != 0)
    
    if num_givens >= 36:
        return 'easy'
    elif num_givens >= 27:
        return 'medium'
    elif num_givens >= 22:
        return 'hard'
    else:
        return 'expert'


def apply_symmetry(board: np.ndarray, symmetry: str) -> np.ndarray:
    """
    Apply symmetry transformation to a Sudoku board.
    
    Args:
        board: 9×9 numpy array
        symmetry: Type of symmetry ('rotate90', 'rotate180', 'rotate270',
                  'flip_h', 'flip_v', 'transpose', 'identity')
    
    Returns:
        Transformed board
    """
    if symmetry == 'identity':
        return board.copy()
    elif symmetry == 'rotate90':
        return np.rot90(board, k=1)
    elif symmetry == 'rotate180':
        return np.rot90(board, k=2)
    elif symmetry == 'rotate270':
        return np.rot90(board, k=3)
    elif symmetry == 'flip_h':
        return np.fliplr(board)
    elif symmetry == 'flip_v':
        return np.flipud(board)
    elif symmetry == 'transpose':
        return board.T
    else:
        raise ValueError(f"Unknown symmetry: {symmetry}")


def permute_digits(board: np.ndarray, permutation: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Randomly permute the digits in a Sudoku puzzle.
    
    This creates an equivalent puzzle with different digits.
    
    Args:
        board: 9×9 numpy array
        permutation: Optional permutation array (1-9 -> 1-9 mapping)
                     If None, generates random permutation
    
    Returns:
        Board with permuted digits
    """
    if permutation is None:
        permutation = np.random.permutation(9) + 1
    
    new_board = np.zeros_like(board)
    for i in range(9):
        for j in range(9):
            if board[i, j] != 0:
                new_board[i, j] = permutation[int(board[i, j]) - 1]
    
    return new_board


def augment_puzzle(board: np.ndarray, seed: Optional[int] = None) -> np.ndarray:
    """
    Apply random augmentation (symmetry + digit permutation) to puzzle.
    
    Args:
        board: 9×9 numpy array
        seed: Random seed for reproducibility
    
    Returns:
        Augmented board
    """
    if seed is not None:
        np.random.seed(seed)
    
    # Random symmetry
    symmetries = ['identity', 'rotate90', 'rotate180', 'rotate270',
                  'flip_h', 'flip_v', 'transpose']
    symmetry = np.random.choice(symmetries)
    board = apply_symmetry(board, symmetry)
    
    # Random digit permutation
    board = permute_digits(board)
    
    return board


def load_puzzles_from_file(filepath: str) -> List[np.ndarray]:
    """
    Load Sudoku puzzles from a text file.
    
    Expected format: One puzzle per line, 81 characters (row-major order),
    using 0 or . for empty cells.
    
    Args:
        filepath: Path to puzzle file
    
    Returns:
        List of 9×9 numpy arrays
    """
    puzzles = []
    
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if len(line) != 81:
                continue
            
            # Convert to array
            puzzle = np.zeros((9, 9), dtype=np.int32)
            for i, char in enumerate(line):
                row, col = i // 9, i % 9
                if char.isdigit() and char != '0':
                    puzzle[row, col] = int(char)
            
            puzzles.append(puzzle)
    
    return puzzles


def save_puzzle_to_file(board: np.ndarray, filepath: str):
    """
    Save a Sudoku puzzle to a file.
    
    Args:
        board: 9×9 numpy array
        filepath: Path to save file
    """
    with open(filepath, 'w') as f:
        puzzle_str = ''.join(str(int(d)) for d in board.flatten())
        f.write(puzzle_str + '\n')


def print_puzzle(board: np.ndarray, title: str = "Sudoku Puzzle"):
    """
    Print a Sudoku puzzle in a nice format.
    
    Args:
        board: 9×9 numpy array
        title: Title to display
    """
    print(f"\n{title}")
    print("─" * 25)
    
    for i in range(9):
        if i % 3 == 0 and i != 0:
            print("─" * 25)
        
        row_str = ""
        for j in range(9):
            if j % 3 == 0 and j != 0:
                row_str += "| "
            
            digit = int(board[i, j])
            row_str += str(digit) if digit != 0 else "."
            row_str += " "
        
        print(row_str)
    
    print("─" * 25)


def get_candidates_for_cell(board: np.ndarray, row: int, col: int) -> List[int]:
    """
    Get list of valid candidate digits for a cell.
    
    Args:
        board: 9×9 numpy array
        row: Row index
        col: Column index
    
    Returns:
        List of valid digits (1-9)
    """
    if board[row, col] != 0:
        return []
    
    candidates = set(range(1, 10))
    
    # Remove digits in row
    candidates -= set(board[row, :])
    
    # Remove digits in column
    candidates -= set(board[:, col])
    
    # Remove digits in box
    box_row, box_col = 3 * (row // 3), 3 * (col // 3)
    box = board[box_row:box_row+3, box_col:box_col+3]
    candidates -= set(box.flatten())
    
    # Remove 0
    candidates.discard(0)
    
    return sorted(list(candidates))


def compute_complexity_score(board: np.ndarray) -> float:
    """
    Compute a complexity score for a puzzle.
    
    Higher scores indicate more difficult puzzles.
    
    Args:
        board: 9×9 numpy array
    
    Returns:
        Complexity score
    """
    score = 0.0
    
    # Fewer givens = harder
    num_givens = np.sum(board != 0)
    score += (81 - num_givens) * 2
    
    # Count cells with few candidates
    for i in range(9):
        for j in range(9):
            if board[i, j] == 0:
                candidates = get_candidates_for_cell(board, i, j)
                if len(candidates) <= 2:
                    score += 10
                elif len(candidates) <= 3:
                    score += 5
    
    # Check if puzzle requires advanced techniques
    # (This is a simplified heuristic)
    if count_solutions(board.copy(), limit=2) == 1:
        score += 20
    
    return score
