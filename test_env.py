#!/usr/bin/env python3
"""
Test script for Drakarys RL environment.
Verifies basic functionality without running a full training loop.
"""

import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from drakarys_env import DrakarysEnv, OPERATOR_PRIVATE_KEY


def test_environment(engine: str = "chain", record: bool = False, record_dir: str = "recordings"):
    """Test basic environment functionality"""
    print(f"Testing Drakarys RL environment (engine={engine}, record={record})...")

    try:
        # Initialize environment
        env = DrakarysEnv(
            operator_key=OPERATOR_PRIVATE_KEY,
            engine=engine,
            record=record,
            record_dir=record_dir,
            agent_names=("Test Agent", "Random Opponent"),
        )
        print("✓ Environment initialized")
        print(f"  Contract address: {env.contract.contract_address if env.contract else 'None'}")
        
        # Test reset
        obs, info = env.reset()
        print("✓ Environment reset")
        print(f"  Match index: {info['match_idx']}")
        print(f"  State index: {obs['state_idx'][0]}")
        
        # Test step
        action = env.action_space.sample()
        print("✓ Action sampled")
        print(f"  Action keys: {list(action.keys())}")
        
        obs, reward, terminated, truncated, info = env.step(action)
        print("✓ Step executed")
        print(f"  Reward: {reward}")
        print(f"  Terminated: {terminated}")
        print(f"  Truncated: {truncated}")
        print(f"  New state index: {obs['state_idx'][0]}")
        
        # Test multiple steps
        steps = 20 if record else 5
        print(f"\nRunning {steps} steps...")
        for i in range(steps):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            print(f"  Step {i+1}: state_idx={obs['state_idx'][0]}, reward={reward:.2f}")
            
            if terminated or truncated:
                if info.get("recording_path"):
                    print(f"  Recording saved -> {info['recording_path']}")
                break
        
        env.close()
        print("\n✓ All tests passed!")
        
    except Exception as e:
        print(f"\n✗ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", choices=["chain", "sim"], default="chain")
    parser.add_argument("--record", action="store_true", help="Record the match to JSON")
    parser.add_argument("--record-dir", default="recordings", help="Directory for recorded matches")
    args = parser.parse_args()
    success = test_environment(engine=args.engine, record=args.record, record_dir=args.record_dir)
    sys.exit(0 if success else 1)
