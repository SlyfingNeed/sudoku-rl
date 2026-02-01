"""
Streamlit GUI for Live Sudoku RL Training Visualization

Features:
- Real-time board visualization
- Training metrics dashboard
- Action confidence display
- Training controls
- Auto-refresh
"""

import streamlit as st
import numpy as np
import pandas as pd
import time
import threading
import torch
from typing import Dict, Optional

from trainer import SudokuTrainer
from ppo_agent import PPOConfig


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


def training_thread_func(trainer: SudokuTrainer, total_steps: int):
    """Function to run training in background thread."""
    trainer.train(total_steps=total_steps, log_interval=5)


def main():
    """Main Streamlit app."""
    
    st.title("🧩 Sudoku RL Training Dashboard")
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


if __name__ == "__main__":
    main()
