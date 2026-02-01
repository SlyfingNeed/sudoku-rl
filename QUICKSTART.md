# 🚀 Quick Start Guide - Sudoku RL with PPO

## Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

**Required packages:**
- `gymnasium` - RL environment framework
- `numpy` - Numerical computing
- `torch` - Deep learning framework
- `streamlit` - Web-based GUI
- `pandas` - Data manipulation

## Step 2: Verify Installation

```bash
python test_setup.py
```

This will test all components and verify everything is working correctly.

## Step 3: Start Training

### Option A: With Live GUI (Recommended)

```bash
python main.py gui
```

Then open your browser to **http://localhost:8501**

**What you'll see:**
- 🎮 **Interactive board** showing agent's moves in real-time
- 📊 **Metrics dashboard** with rewards, solve rates, and losses
- ⚙️ **Training controls** to start/stop and configure parameters
- 📈 **Live charts** tracking learning progress

### Option B: Headless Training (No GUI)

```bash
python main.py train --difficulty easy --num-envs 4 --total-steps 100000 --curriculum --cuda
```

**Parameters:**
- `--difficulty`: easy, medium, hard, or expert
- `--num-envs`: Number of parallel environments (default: 4)
- `--total-steps`: Total training steps (default: 100000)
- `--curriculum`: Enable automatic difficulty progression
- `--cuda`: Use GPU if available

### Option C: Test Single Episode

```bash
python main.py test --difficulty easy --seed 42
```

Watch a single episode with detailed step-by-step output.

## Step 4: Evaluate Trained Model

After training, evaluate your model:

```bash
python main.py eval --model checkpoints/final_model.pt --difficulty medium --eval-episodes 10 --render
```

## 📊 Understanding the Metrics

### During Training

**Episode Metrics:**
- **Mean Reward**: Should increase over time (target: > 5.0 for easy puzzles)
- **Solve Rate**: Percentage of puzzles completely solved (target: > 80% for easy)
- **Invalid Rate**: Should decrease to near 0% with training
- **Mean Filled**: Average cells filled (target: close to 81/81)

**Training Metrics:**
- **Policy Loss**: Should stabilize after initial volatility
- **Value Loss**: Should decrease over time
- **Entropy**: Should gradually decrease (exploration → exploitation)

### Good Training Signs ✅
- Solve rate increasing steadily
- Invalid rate decreasing
- Mean filled cells increasing
- Entropy decreasing gradually

### Warning Signs ⚠️
- Solve rate stuck at 0%
- High invalid rate (> 50%)
- Policy loss exploding
- Value loss increasing

## 🎯 Training Tips

1. **Start Easy**: Begin with `easy` difficulty to let the agent learn basic constraints
2. **Use Curriculum**: Enable `--curriculum` for automatic difficulty progression
3. **Be Patient**: Good performance requires 100k+ steps
4. **Monitor Metrics**: Watch entropy and invalid rate closely
5. **Use GPU**: Training is 5-10× faster with CUDA

## 📁 File Outputs

```
sudoku-rl/
├── checkpoints/
│   ├── checkpoint_20.pt      # Saved every 20 updates
│   ├── checkpoint_40.pt
│   └── final_model.pt         # Final trained model
└── logs/                       # Training logs (if enabled)
```

## ⚡ Performance Expectations

### After 100k Steps (Easy Difficulty)
- Solve Rate: ~70%
- Mean Filled: ~75/81 cells
- Invalid Rate: < 5%

### After 500k Steps (With Curriculum)
- Easy: ~95% solve rate
- Medium: ~75% solve rate
- Hard: ~45% solve rate
- Expert: ~20% solve rate

## 🐛 Troubleshooting

### "CUDA out of memory"
```bash
# Reduce network size or batch size
python main.py train --num-envs 2 --batch-size 32
```

### "Training too slow"
```bash
# Use GPU and more environments
python main.py train --cuda --num-envs 8
```

### "Agent not learning"
```bash
# Check that action masking is working
python test_setup.py
```

### "GUI not updating"
- Check that Streamlit is running
- Verify training thread started successfully
- Try increasing refresh rate in sidebar

## 🎓 Advanced Usage

### Custom Architecture

Edit `network.py` to modify:
- `base_channels`: Network capacity (64, 128, 256)
- `num_residual_blocks`: Depth (2, 4, 6)
- `num_attention_heads`: Attention capacity (4, 8)

### Custom Rewards

Edit `sudoku_env.py` to modify reward structure:
- Valid placement reward
- Completion bonuses
- Invalid action penalties

### Hyperparameter Tuning

Edit `ppo_agent.py` PPOConfig:
- `learning_rate`: Learning speed
- `clip_range`: PPO clipping threshold
- `ent_coef`: Exploration vs exploitation
- `gamma`: Future reward discount

## 📚 Next Steps

1. **Experiment**: Try different hyperparameters
2. **Analyze**: Study which puzzles the agent solves
3. **Improve**: Modify rewards or architecture
4. **Scale**: Train longer or on harder puzzles
5. **Compare**: Test against other algorithms

## 🤝 Need Help?

- Check `README_PPO.md` for comprehensive documentation
- Run `python test_setup.py` to verify installation
- Review console output for error messages
- Check that all dependencies are installed correctly

---

**Ready?** Start with: `python main.py gui` 🚀
