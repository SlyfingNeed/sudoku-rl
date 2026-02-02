"""
Streamlit GUI for Live Sudoku RL Training Visualization

Features:
- Real-time board visualization
- Training metrics dashboard
- Action confidence display
- Training controls
- Auto-refresh
- Interactive Agent Advisor
"""

import streamlit as st
import numpy as np
import pandas as pd
import time
import threading
import torch
import torch.nn.functional as F
from typing import Dict, Optional, Tuple, List
import os

from trainer import SudokuTrainer
from ppo_agent import PPOConfig, PPOAgent
from sudoku_env import SudokuEnv
from network import ActorCritic


# Page configuration
st.set_page_config(
    page_title="Sudoku RL Training",
    page_icon="🧩",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .sudoku-cell {
        width: 40px;
        height: 40px;
        text-align: center;
        font-size: 20px;
        font-weight: bold;
        border: 1px solid #ccc;
    }
    .sudoku-fixed {
        background-color: #e3f2fd;
        color: #1976d2;
    }
    .sudoku-filled {
        background-color: #f1f8e9;
        color: #558b2f;
    }
    .sudoku-conflict {
        background-color: #ffebee;
        color: #c62828;
    }
    .sudoku-last {
        background-color: #fff9c4;
        color: #f57f17;
        animation: pulse 1s;
    }
    .metric-card {
        background-color: #f5f5f5;
        padding: 15px;
        border-radius: 10px;
        margin: 10px 0;
    }
    @keyframes pulse {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.5; }
    }
</style>
""", unsafe_allow_html=True)


def render_sudoku_board(board: np.ndarray, last_action: Optional[tuple] = None):
    """
    Render Sudoku board with highlighting.
    
    Args:
        board: 9x9 board (0 = empty)
        last_action: (row, col, digit) of last action
    """
    if board is None:
        st.info("Waiting for training to start...")
        return
    
    # Create HTML table
    html = '<table style="border-collapse: collapse; margin: auto;">'
    
    for i in range(9):
        html += '<tr>'
        for j in range(9):
            digit = int(board[i, j])
            
            # Determine cell class
            cell_class = "sudoku-cell"
            if last_action and last_action[0] == i and last_action[1] == j:
                cell_class += " sudoku-last"
            
            # Cell content
            content = str(digit) if digit != 0 else "&nbsp;"
            
            # Border styling
            border_style = "border: 1px solid #999;"
            if i % 3 == 0 and i != 0:
                border_style += " border-top: 3px solid #333;"
            if j % 3 == 0 and j != 0:
                border_style += " border-left: 3px solid #333;"
            if i == 8:
                border_style += " border-bottom: 3px solid #333;"
            if j == 8:
                border_style += " border-right: 3px solid #333;"
            
            html += f'<td class="{cell_class}" style="{border_style}">{content}</td>'
        
        html += '</tr>'
    
    html += '</table>'
    
    st.markdown(html, unsafe_allow_html=True)


def render_metrics(metrics: Dict[str, float]):
    """Render training metrics."""
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            "Mean Reward",
            f"{metrics.get('mean_reward', 0):.2f}",
            help="Average reward per episode"
        )
        st.metric(
            "Solve Rate",
            f"{metrics.get('solve_rate', 0):.1%}",
            help="Percentage of puzzles solved"
        )
    
    with col2:
        st.metric(
            "Episodes",
            f"{metrics.get('total_episodes', 0):,}",
            help="Total episodes completed"
        )
        st.metric(
            "Invalid Rate",
            f"{metrics.get('invalid_rate', 0):.1%}",
            help="Percentage of invalid actions"
        )
    
    with col3:
        st.metric(
            "Steps",
            f"{metrics.get('total_steps', 0):,}",
            help="Total environment steps"
        )
        st.metric(
            "Mean Filled",
            f"{metrics.get('mean_filled', 0):.1f}/81",
            help="Average cells filled per episode"
        )
    
    with col4:
        st.metric(
            "Policy Loss",
            f"{metrics.get('policy_loss', 0):.4f}",
            help="Current policy loss"
        )
        st.metric(
            "Entropy",
            f"{metrics.get('entropy', 0):.4f}",
            help="Policy entropy (exploration)"
        )


def render_action_confidence(
    trainer: Optional[SudokuTrainer],
    board: Optional[np.ndarray],
    action_mask: Optional[np.ndarray],
    top_k: int = 10
):
    """
    Render top-k action confidences.
    
    Args:
        trainer: Trainer instance
        board: Current board state
        action_mask: Valid action mask
        top_k: Number of top actions to show
    """
    if trainer is None or board is None or action_mask is None:
        st.info("Action confidences will appear during training")
        return
    
    # Get observation from board
    # For simplicity, we'll skip this in the GUI
    # In practice, you'd reconstruct the full observation
    st.info("Action confidence visualization (requires full observation)")


def get_agent_recommendations(
    agent: PPOAgent,
    env: SudokuEnv,
    board: np.ndarray,
    target_digit: int
) -> List[Tuple[int, int, float]]:
    """
    Get agent's recommendations for placing a specific digit.
    
    Args:
        agent: Trained PPO agent
        env: Sudoku environment
        board: Current 9x9 board state
        target_digit: Digit to place (1-9)
    
    Returns:
        List of (row, col, confidence) tuples sorted by confidence
    """
    # Set the board state in environment
    env.current_board = board.copy()
    env.fixed_cells = (board != 0).astype(np.float32)
    
    # Get observation and action mask
    obs = env._get_observation()
    action_mask = env._get_action_mask()
    
    # Get logits from agent
    obs_tensor = torch.from_numpy(obs).float().unsqueeze(0).to(agent.device)
    mask_tensor = torch.from_numpy(action_mask).bool().unsqueeze(0).to(agent.device)
    
    with torch.no_grad():
        logits, value = agent.actor_critic(obs_tensor, mask_tensor)
        probs = F.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
    
    # Filter actions for the target digit
    recommendations = []
    for row in range(9):
        for col in range(9):
            action_idx = row * 81 + col * 9 + (target_digit - 1)
            if action_mask[action_idx]:  # Only valid actions
                confidence = probs[action_idx] * 100  # Convert to percentage
                recommendations.append((row, col, confidence))
    
    # Sort by confidence (descending)
    recommendations.sort(key=lambda x: x[2], reverse=True)
    
    return recommendations


def render_interactive_board(
    board: np.ndarray,
    recommendations: Optional[List[Tuple[int, int, float]]] = None,
    target_digit: Optional[int] = None,
    top_k: int = 5
):
    """
    Render Sudoku board with agent recommendations highlighted.
    
    Args:
        board: 9x9 board
        recommendations: List of (row, col, confidence) for the target digit
        target_digit: The digit being recommended
        top_k: Number of top recommendations to highlight
    """
    # Create recommendation lookup
    rec_map = {}
    if recommendations:
        for i, (row, col, conf) in enumerate(recommendations[:top_k]):
            rec_map[(row, col)] = (i + 1, conf)  # rank, confidence
    
    # Color scale for recommendations (green gradient)
    colors = ['#1b5e20', '#2e7d32', '#388e3c', '#43a047', '#4caf50']
    
    html = '<table style="border-collapse: collapse; margin: auto;">'
    
    for i in range(9):
        html += '<tr>'
        for j in range(9):
            digit = int(board[i, j])
            
            # Determine cell style
            bg_color = '#ffffff'
            text_color = '#000000'
            font_weight = 'normal'
            content = str(digit) if digit != 0 else ''
            
            if (i, j) in rec_map:
                rank, conf = rec_map[(i, j)]
                bg_color = colors[min(rank - 1, len(colors) - 1)]
                text_color = '#ffffff'
                font_weight = 'bold'
                content = f'{target_digit}<br><span style="font-size:10px">{conf:.1f}%</span>'
            elif digit != 0:
                bg_color = '#e3f2fd'
                text_color = '#1976d2'
            
            # Border styling
            border_style = "border: 1px solid #999;"
            if i % 3 == 0 and i != 0:
                border_style += " border-top: 3px solid #333;"
            if j % 3 == 0 and j != 0:
                border_style += " border-left: 3px solid #333;"
            if i == 8:
                border_style += " border-bottom: 3px solid #333;"
            if j == 8:
                border_style += " border-right: 3px solid #333;"
            if i == 0:
                border_style += " border-top: 3px solid #333;"
            if j == 0:
                border_style += " border-left: 3px solid #333;"
            
            cell_style = f'''
                width: 50px; height: 50px; text-align: center; 
                font-size: 18px; font-weight: {font_weight};
                background-color: {bg_color}; color: {text_color};
                {border_style}
            '''
            
            html += f'<td style="{cell_style}">{content}</td>'
        html += '</tr>'
    
    html += '</table>'
    st.markdown(html, unsafe_allow_html=True)


def render_all_digit_heatmap(
    agent: PPOAgent,
    env: SudokuEnv,
    board: np.ndarray
) -> Dict[int, List[Tuple[int, int, float]]]:
    """
    Get recommendations for all digits.
    
    Returns:
        Dictionary mapping digit -> list of (row, col, confidence)
    """
    all_recommendations = {}
    for digit in range(1, 10):
        recs = get_agent_recommendations(agent, env, board, digit)
        all_recommendations[digit] = recs
    return all_recommendations


def load_trained_agent(checkpoint_path: str, device: torch.device) -> Optional[PPOAgent]:
    """Load a trained agent from checkpoint."""
    if not os.path.exists(checkpoint_path):
        return None
    
    config = PPOConfig()
    agent = PPOAgent(
        obs_shape=(9, 9, 23),
        action_dim=729,
        config=config,
        device=device
    )
    agent.load(checkpoint_path)
    return agent


def parse_puzzle_string(puzzle_str: str) -> Optional[np.ndarray]:
    """
    Parse a puzzle string into a 9x9 numpy array.
    
    Accepts formats:
    - 81 characters (0 or . for empty)
    - 9 lines of 9 characters
    """
    # Remove whitespace and newlines
    cleaned = puzzle_str.replace(' ', '').replace('\n', '').replace('.', '0')
    
    if len(cleaned) != 81:
        return None
    
    try:
        board = np.array([int(c) for c in cleaned]).reshape(9, 9)
        if np.all((board >= 0) & (board <= 9)):
            return board
    except:
        pass
    
    return None


def training_thread_func(trainer: SudokuTrainer, total_steps: int):
    """Function to run training in background thread."""
    trainer.train(total_steps=total_steps, log_interval=5)


def main():
    """Main Streamlit app."""
    
    st.title("🧩 Sudoku RL Training Dashboard")
    
    # Create tabs
    tab1, tab2 = st.tabs(["📊 Training", "🤖 Agent Advisor"])
    
    with tab1:
        render_training_tab()
    
    with tab2:
        render_advisor_tab()


def render_training_tab():
    """Render the training dashboard tab."""
    st.markdown("Real-time visualization of PPO agent learning Sudoku")
    
    # Sidebar controls
    st.sidebar.header("Training Controls")
    
    # Initialize session state
    if 'trainer' not in st.session_state:
        st.session_state.trainer = None
        st.session_state.training_thread = None
        st.session_state.is_training = False
    
    # Configuration
    st.sidebar.subheader("Configuration")
    
    difficulty = st.sidebar.selectbox(
        "Difficulty",
        ['easy', 'medium', 'hard', 'expert'],
        index=0
    )
    
    num_envs = st.sidebar.number_input(
        "Parallel Environments",
        min_value=1,
        max_value=16,
        value=4
    )
    
    rollout_steps = st.sidebar.number_input(
        "Rollout Steps",
        min_value=128,
        max_value=4096,
        value=1024,
        step=128
    )
    
    total_steps = st.sidebar.number_input(
        "Total Training Steps",
        min_value=1000,
        max_value=10000000,
        value=100000,
        step=1000
    )
    
    curriculum = st.sidebar.checkbox("Enable Curriculum Learning", value=True)
    
    learning_rate = st.sidebar.number_input(
        "Learning Rate",
        min_value=1e-5,
        max_value=1e-2,
        value=3e-4,
        format="%.5f"
    )
    
    # Device selection
    device_option = st.sidebar.radio(
        "Device",
        ['cuda', 'cpu'] if torch.cuda.is_available() else ['cpu']
    )
    device = torch.device(device_option)
    
    st.sidebar.markdown("---")
    
    # Training controls
    col1, col2 = st.sidebar.columns(2)
    
    with col1:
        start_button = st.button("▶️ Start", disabled=st.session_state.is_training)
    
    with col2:
        stop_button = st.button("⏸️ Stop", disabled=not st.session_state.is_training)
    
    # Auto-refresh control
    refresh_rate = st.sidebar.slider(
        "Refresh Rate (seconds)",
        min_value=0.5,
        max_value=5.0,
        value=1.0,
        step=0.5
    )
    
    # Start training
    if start_button and not st.session_state.is_training:
        st.sidebar.success("Starting training...")
        
        # Create config
        config = PPOConfig(
            learning_rate=learning_rate,
            batch_size=64
        )
        
        # Create trainer
        trainer = SudokuTrainer(
            config=config,
            device=device,
            rollout_steps=rollout_steps,
            num_envs=num_envs,
            difficulty=difficulty,
            curriculum=curriculum,
            checkpoint_dir='./checkpoints',
            checkpoint_freq=20
        )
        
        st.session_state.trainer = trainer
        st.session_state.is_training = True
        
        # Start training thread
        training_thread = threading.Thread(
            target=training_thread_func,
            args=(trainer, total_steps),
            daemon=True
        )
        training_thread.start()
        st.session_state.training_thread = training_thread
    
    # Stop training
    if stop_button and st.session_state.is_training:
        st.sidebar.warning("Stopping training...")
        if st.session_state.trainer:
            st.session_state.trainer.stop_training()
        st.session_state.is_training = False
    
    # Main content area
    if st.session_state.trainer is not None:
        trainer = st.session_state.trainer
        
        # Get current state
        state = trainer.get_shared_state()
        
        # Top section: Board and info
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.subheader("Current Puzzle")
            render_sudoku_board(
                state.get('current_board'),
                state.get('last_action')
            )
            
            # Last action info
            if state.get('last_action'):
                row, col, digit = state['last_action']
                st.caption(f"Last action: Place {digit} at ({row}, {col})")
        
        with col2:
            st.subheader("Training Info")
            
            status = "🟢 Training" if st.session_state.is_training else "🔴 Stopped"
            st.markdown(f"**Status:** {status}")
            st.markdown(f"**Difficulty:** {state.get('difficulty', 'easy')}")
            st.markdown(f"**Episode:** {state.get('episode', 0)}")
            st.markdown(f"**Step:** {state.get('step', 0)}")
            
            # Progress bar
            if total_steps > 0:
                progress = min(state.get('step', 0) / total_steps, 1.0)
                st.progress(progress)
                st.caption(f"{progress:.1%} complete")
        
        st.markdown("---")
        
        # Metrics section
        st.subheader("Training Metrics")
        metrics = state.get('metrics', {})
        render_metrics(metrics)
        
        st.markdown("---")
        
        # Charts section
        st.subheader("Learning Progress")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Create dummy chart data (in practice, maintain history)
            if metrics:
                chart_data = pd.DataFrame({
                    'Reward': [metrics.get('mean_reward', 0)],
                    'Solve Rate': [metrics.get('solve_rate', 0) * 100]
                })
                st.line_chart(chart_data)
        
        with col2:
            if metrics:
                chart_data = pd.DataFrame({
                    'Policy Loss': [metrics.get('policy_loss', 0)],
                    'Value Loss': [metrics.get('value_loss', 0)],
                    'Entropy': [metrics.get('entropy', 0)]
                })
                st.line_chart(chart_data)
        
        # Auto-refresh
        if st.session_state.is_training:
            time.sleep(refresh_rate)
            st.rerun()
    
    else:
        # Welcome screen
        st.info("👈 Configure settings and click **Start** to begin training")
        
        st.markdown("""
        ### Features
        
        - **Real-time Board Visualization**: Watch the agent solve puzzles live
        - **Training Metrics**: Monitor rewards, solve rates, and losses
        - **Action Masking**: Only valid actions are considered
        - **Curriculum Learning**: Automatically increase difficulty
        - **PPO Algorithm**: State-of-the-art policy gradient method
        
        ### How to Use
        
        1. Configure training parameters in the sidebar
        2. Click **Start** to begin training
        3. Watch the agent learn in real-time
        4. Click **Stop** to pause training
        5. Models are automatically saved to `./checkpoints/`
        
        ### Architecture
        
        - **CNN Encoder**: Extracts spatial features from the board
        - **Residual Blocks**: Deep feature learning
        - **Spatial Attention**: Captures cell relationships
        - **Dual Heads**: Policy (729 actions) and Value (state estimation)
        """)


def render_advisor_tab():
    """Render the Agent Advisor interactive tab."""
    st.subheader("🤖 Agent Advisor")
    st.markdown("Input a Sudoku puzzle and let the agent suggest where to place your next number!")
    
    # Initialize session state for advisor
    if 'advisor_agent' not in st.session_state:
        st.session_state.advisor_agent = None
    if 'advisor_board' not in st.session_state:
        st.session_state.advisor_board = None
    if 'advisor_env' not in st.session_state:
        st.session_state.advisor_env = SudokuEnv(difficulty='easy')
    
    # Sidebar for advisor
    st.sidebar.markdown("---")
    st.sidebar.header("Agent Advisor Settings")
    
    # Load model
    checkpoint_dir = './checkpoints'
    checkpoints = []
    if os.path.exists(checkpoint_dir):
        checkpoints = [f for f in os.listdir(checkpoint_dir) if f.endswith('.pt')]
        checkpoints.sort(reverse=True)
    
    if checkpoints:
        selected_checkpoint = st.sidebar.selectbox(
            "Select Model Checkpoint",
            checkpoints,
            index=0
        )
        checkpoint_path = os.path.join(checkpoint_dir, selected_checkpoint)
        
        if st.sidebar.button("🔄 Load Model"):
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            agent = load_trained_agent(checkpoint_path, device)
            if agent:
                st.session_state.advisor_agent = agent
                st.sidebar.success(f"Loaded {selected_checkpoint}")
            else:
                st.sidebar.error("Failed to load model")
    else:
        st.sidebar.warning("No checkpoints found. Train a model first!")
    
    # Main content
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("### Input Puzzle")
        
        # Puzzle input method
        input_method = st.radio(
            "Input Method",
            ["Generate Random", "Enter Puzzle String", "Manual Grid Input"],
            horizontal=True
        )
        
        if input_method == "Generate Random":
            difficulty = st.selectbox("Difficulty", ['easy', 'medium', 'hard', 'expert'])
            if st.button("🎲 Generate New Puzzle"):
                env = SudokuEnv(difficulty=difficulty)
                obs, _ = env.reset()
                st.session_state.advisor_board = env.current_board.copy()
                st.session_state.advisor_env = env
        
        elif input_method == "Enter Puzzle String":
            st.markdown("""
            Enter 81 characters (use 0 or . for empty cells):
            """)
            puzzle_str = st.text_area(
                "Puzzle String",
                placeholder="530070000600195000098000060800060003400803001700020006060000280000419005000080079",
                height=100
            )
            if st.button("📥 Load Puzzle"):
                board = parse_puzzle_string(puzzle_str)
                if board is not None:
                    st.session_state.advisor_board = board
                    st.success("Puzzle loaded!")
                else:
                    st.error("Invalid puzzle format. Need exactly 81 digits (0-9).")
        
        else:  # Manual Grid Input
            st.markdown("Enter digits (leave blank for empty):")
            
            # Create 9x9 grid of inputs
            if st.session_state.advisor_board is None:
                st.session_state.advisor_board = np.zeros((9, 9), dtype=int)
            
            board = st.session_state.advisor_board.copy()
            
            for box_row in range(3):
                cols = st.columns(3)
                for box_col in range(3):
                    with cols[box_col]:
                        # Create a 3x3 mini-grid
                        for i in range(3):
                            row = box_row * 3 + i
                            mini_cols = st.columns(3)
                            for j in range(3):
                                col = box_col * 3 + j
                                with mini_cols[j]:
                                    val = board[row, col]
                                    new_val = st.text_input(
                                        f"Cell ({row},{col})",
                                        value=str(val) if val != 0 else "",
                                        max_chars=1,
                                        key=f"cell_{row}_{col}",
                                        label_visibility="collapsed"
                                    )
                                    try:
                                        board[row, col] = int(new_val) if new_val else 0
                                    except:
                                        pass
            
            if st.button("✅ Confirm Grid"):
                st.session_state.advisor_board = board
                st.success("Grid updated!")
    
    with col2:
        st.markdown("### Select Digit to Place")
        
        target_digit = st.selectbox(
            "Which digit do you want to place?",
            options=list(range(1, 10)),
            format_func=lambda x: f"Digit {x}"
        )
        
        top_k = st.slider("Show top N recommendations", 1, 9, 5)
        
        show_all = st.checkbox("Show all digits heatmap", value=False)
    
    st.markdown("---")
    
    # Show recommendations
    if st.session_state.advisor_board is not None:
        board = st.session_state.advisor_board
        
        st.markdown("### Current Puzzle with Agent Recommendations")
        
        if st.session_state.advisor_agent is not None:
            agent = st.session_state.advisor_agent
            env = st.session_state.advisor_env
            
            # Get recommendations for target digit
            recommendations = get_agent_recommendations(agent, env, board, target_digit)
            
            if recommendations:
                # Render board with recommendations
                render_interactive_board(board, recommendations, target_digit, top_k)
                
                st.markdown(f"### Top Recommendations for Digit {target_digit}")
                
                # Create a nice table
                rec_data = []
                for i, (row, col, conf) in enumerate(recommendations[:top_k]):
                    rec_data.append({
                        "Rank": i + 1,
                        "Position": f"Row {row + 1}, Column {col + 1}",
                        "Confidence": f"{conf:.2f}%",
                        "Cell": f"({row}, {col})"
                    })
                
                if rec_data:
                    st.table(pd.DataFrame(rec_data))
                
                # Show confidence bar chart
                st.markdown("### Confidence Distribution")
                chart_data = pd.DataFrame({
                    'Position': [f"({r},{c})" for r, c, _ in recommendations[:top_k]],
                    'Confidence (%)': [conf for _, _, conf in recommendations[:top_k]]
                })
                st.bar_chart(chart_data.set_index('Position'))
                
                # Show all digits heatmap
                if show_all:
                    st.markdown("### All Digits Overview")
                    all_recs = render_all_digit_heatmap(agent, env, board)
                    
                    cols = st.columns(3)
                    for digit in range(1, 10):
                        with cols[(digit - 1) % 3]:
                            recs = all_recs[digit]
                            if recs:
                                best = recs[0]
                                st.metric(
                                    f"Digit {digit}",
                                    f"({best[0]}, {best[1]})",
                                    f"{best[2]:.1f}% confidence"
                                )
                            else:
                                st.metric(f"Digit {digit}", "N/A", "No valid positions")
            else:
                render_interactive_board(board)
                st.warning(f"No valid positions for digit {target_digit}")
        else:
            # Just show the board without recommendations
            render_interactive_board(board)
            st.info("👆 Load a trained model to see agent recommendations")
    else:
        st.info("👆 Generate or input a puzzle to get started")


if __name__ == "__main__":
    main()
