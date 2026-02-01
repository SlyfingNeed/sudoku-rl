"""
Quick test script to verify all components work correctly.

Run this before starting training to ensure everything is set up properly.
"""

import sys
import torch
import numpy as np


def test_imports():
    """Test that all required packages are installed."""
    print("Testing imports...")
    
    try:
        import gymnasium
        print("  ✓ gymnasium")
    except ImportError:
        print("  ✗ gymnasium - run: pip install gymnasium")
        return False
    
    try:
        import torch
        print(f"  ✓ torch {torch.__version__}")
    except ImportError:
        print("  ✗ torch - run: pip install torch")
        return False
    
    try:
        import streamlit
        print("  ✓ streamlit")
    except ImportError:
        print("  ✗ streamlit - run: pip install streamlit")
        return False
    
    try:
        import pandas
        print("  ✓ pandas")
    except ImportError:
        print("  ✗ pandas - run: pip install pandas")
        return False
    
    try:
        import numpy
        print("  ✓ numpy")
    except ImportError:
        print("  ✗ numpy - run: pip install numpy")
        return False
    
    return True


def test_environment():
    """Test Sudoku environment."""
    print("\nTesting Sudoku environment...")
    
    try:
        from sudoku_env import SudokuEnv
        
        env = SudokuEnv(difficulty='easy')
        obs, info = env.reset(seed=42)
        
        assert obs.shape == (9, 9, 23), f"Wrong obs shape: {obs.shape}"
        assert 'action_mask' in info, "Missing action_mask in info"
        assert info['action_mask'].shape == (729,), f"Wrong mask shape: {info['action_mask'].shape}"
        
        # Test step
        action_mask = info['action_mask']
        valid_actions = np.where(action_mask)[0]
        assert len(valid_actions) > 0, "No valid actions!"
        
        action = valid_actions[0]
        obs, reward, terminated, truncated, info = env.step(action)
        
        env.close()
        
        print("  ✓ Environment works correctly")
        return True
    
    except Exception as e:
        print(f"  ✗ Environment error: {e}")
        return False


def test_network():
    """Test neural network."""
    print("\nTesting neural network...")
    
    try:
        from network import ActorCritic
        
        device = torch.device('cpu')
        net = ActorCritic(
            input_channels=23,
            base_channels=64,
            num_residual_blocks=2,
            num_attention_heads=4
        ).to(device)
        
        # Test forward pass
        batch_size = 2
        obs = torch.randn(batch_size, 9, 9, 23).to(device)
        action_mask = torch.ones(batch_size, 729).bool().to(device)
        
        logits, value = net(obs, action_mask)
        
        assert logits.shape == (batch_size, 729), f"Wrong logits shape: {logits.shape}"
        assert value.shape == (batch_size, 1), f"Wrong value shape: {value.shape}"
        
        # Test action sampling
        action, log_prob, entropy, value = net.get_action_and_value(obs, action_mask)
        
        assert action.shape == (batch_size,), f"Wrong action shape: {action.shape}"
        
        print("  ✓ Network works correctly")
        print(f"    Network parameters: {sum(p.numel() for p in net.parameters()):,}")
        return True
    
    except Exception as e:
        print(f"  ✗ Network error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_ppo_agent():
    """Test PPO agent."""
    print("\nTesting PPO agent...")
    
    try:
        from ppo_agent import PPOAgent, PPOConfig, RolloutBuffer
        
        device = torch.device('cpu')
        config = PPOConfig(
            base_channels=64,
            num_residual_blocks=2
        )
        
        agent = PPOAgent(
            obs_shape=(9, 9, 23),
            action_dim=729,
            config=config,
            device=device
        )
        
        # Test action sampling
        obs = np.random.randn(9, 9, 23).astype(np.float32)
        action_mask = np.ones(729, dtype=bool)
        
        action, value, log_prob = agent.get_action_and_value(obs, action_mask)
        
        assert isinstance(action, int), "Action should be int"
        assert isinstance(value, float), "Value should be float"
        assert isinstance(log_prob, float), "Log prob should be float"
        
        # Test rollout buffer
        buffer = RolloutBuffer(
            buffer_size=100,
            obs_shape=(9, 9, 23),
            device=device
        )
        
        for i in range(10):
            buffer.add(obs, action, 0.5, False, value, log_prob, action_mask)
        
        buffer.compute_returns_and_advantages(0.0, True, 0.99, 0.95)
        
        # Test update
        metrics = agent.update(buffer)
        
        assert 'policy_loss' in metrics, "Missing policy_loss"
        assert 'value_loss' in metrics, "Missing value_loss"
        assert 'entropy' in metrics, "Missing entropy"
        
        print("  ✓ PPO agent works correctly")
        return True
    
    except Exception as e:
        print(f"  ✗ PPO agent error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_trainer():
    """Test trainer."""
    print("\nTesting trainer...")
    
    try:
        from trainer import SudokuTrainer
        from ppo_agent import PPOConfig
        
        device = torch.device('cpu')
        config = PPOConfig(
            base_channels=64,
            num_residual_blocks=2
        )
        
        trainer = SudokuTrainer(
            config=config,
            device=device,
            rollout_steps=128,
            num_envs=2,
            difficulty='easy',
            curriculum=False
        )
        
        # Test one training step
        trainer.reset_envs()
        metrics = trainer.train_step()
        
        assert 'mean_reward' in metrics, "Missing mean_reward"
        assert 'policy_loss' in metrics, "Missing policy_loss"
        
        print("  ✓ Trainer works correctly")
        return True
    
    except Exception as e:
        print(f"  ✗ Trainer error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_cuda():
    """Test CUDA availability."""
    print("\nTesting CUDA...")
    
    if torch.cuda.is_available():
        print(f"  ✓ CUDA available")
        print(f"    Device: {torch.cuda.get_device_name(0)}")
        print(f"    Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        print("  ⚠️  CUDA not available - will use CPU (slower)")
    
    return True


def main():
    """Run all tests."""
    print("="*60)
    print("Sudoku RL Environment Test Suite")
    print("="*60)
    
    tests = [
        ("Imports", test_imports),
        ("Environment", test_environment),
        ("Network", test_network),
        ("PPO Agent", test_ppo_agent),
        ("Trainer", test_trainer),
        ("CUDA", test_cuda)
    ]
    
    results = []
    
    for name, test_func in tests:
        try:
            result = test_func()
            results.append((name, result))
        except Exception as e:
            print(f"\n✗ {name} failed with exception: {e}")
            results.append((name, False))
    
    print("\n" + "="*60)
    print("Test Summary")
    print("="*60)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{status}: {name}")
    
    print("-"*60)
    print(f"Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n✓ All tests passed! Ready to train.")
        print("\nQuick start:")
        print("  python main.py gui           # Launch with GUI")
        print("  python main.py train --cuda  # Train headless")
        print("  python main.py test          # Test single episode")
        return 0
    else:
        print("\n✗ Some tests failed. Please fix errors before training.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
