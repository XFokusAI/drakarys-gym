#!/usr/bin/env python3
"""
Test script for Drakarys RL environment.
Verifies basic functionality without running a full training loop.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from drakarys_env import DrakarysEnv


def test_environment(record: bool = False, record_dir: str = "recordings"):
    """Test basic environment functionality"""
    print(f"Testing Drakarys RL environment (record={record})...")

    try:
        env = DrakarysEnv(
            record=record,
            record_dir=record_dir,
            agent_names=("Test Agent", "Random Opponent"),
        )
        print("✓ Environment initialized")

        obs, info = env.reset()
        print("✓ Environment reset")
        print(f"  Match index: {info['match_idx']}")
        print(f"  State index: {obs['state_idx'][0]}")

        action = env.action_space.sample()
        print("✓ Action sampled")
        print(f"  Action keys: {list(action.keys())}")

        obs, reward, terminated, truncated, info = env.step(action)
        print("✓ Step executed")
        print(f"  Reward: {reward}")
        print(f"  Terminated: {terminated}")
        print(f"  Truncated: {truncated}")
        print(f"  New state index: {obs['state_idx'][0]}")

        steps = 20 if record else 5
        print(f"\nRunning {steps} steps...")
        for i in range(steps):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            print(f"  Step {i + 1}: state_idx={obs['state_idx'][0]}, reward={reward:.2f}")

            if terminated or truncated:
                if info.get("recording_path"):
                    print(f"  Recording saved -> {info['recording_path']}")
                break

        env.close()
        test_team_switching_and_balanced_training()
        print("\n✓ All tests passed!")

    except Exception as e:
        print(f"\n✗ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

    return True


def test_team_switching_and_balanced_training():
    """Verify env team switching, DQN symmetry, and 50/50 team distribution in training."""
    import json
    import tempfile
    import numpy as np

    from dqn_agent import DQNAgent, encode_state
    from dqn_v2_agent import DQNv2Agent
    import train_agent as ta
    import train_dqn
    import train_dqn_v2

    # 1. DrakarysEnv reset options={"player_team": 0/1}, obs["player_team"], and recorder names
    env = DrakarysEnv(record=True, agent_names=("MyAgent", "Opp"))
    obs0, info0 = env.reset(seed=1, options={"player_team": 0})
    assert env.player_team == 0 and info0["player_team"] == 0 and obs0["player_team"] == 0
    rec0 = env.get_recording()
    assert rec0["agent0"] == "MyAgent" and rec0["agent1"] == "Opp"

    obs1, info1 = env.reset(seed=1, options={"player_team": 1})
    assert env.player_team == 1 and info1["player_team"] == 1 and obs1["player_team"] == 1
    rec1 = env.get_recording()
    assert rec1["agent0"] == "Opp" and rec1["agent1"] == "MyAgent"

    # 2. DQN state symmetry, team indicator feature, & attack/defend direction for team 1
    e0 = encode_state(obs0)
    e1 = encode_state(obs1)
    assert e0.shape == (94,) and e1.shape == (94,)
    assert e0[-1] == 0.0 and e1[-1] == 1.0
    assert np.allclose(e0[2:22], e1[2:22])
    assert np.allclose(e0[24:44], e1[24:44])

    q_check = ta.QLearningAgent(state_size=100, action_size=22)
    assert q_check.get_state_key(obs0).startswith("0_")
    assert q_check.get_state_key(obs1).startswith("1_")

    dqn0 = DQNAgent(player_team=0, device="cpu", seed=0)
    dqn1 = DQNAgent(player_team=1, device="cpu", seed=0)
    assert dqn0._team_deltas("attack", obs0)[1][0] > 0
    assert dqn1._team_deltas("attack", obs0)[1][0] < 0
    assert dqn0._team_deltas("defend", obs0)[1][0] < 0
    assert dqn1._team_deltas("defend", obs0)[1][0] > 0

    # 3. Equal 0/1 team distribution in train_dqn (sequential & parallel)
    with tempfile.TemporaryDirectory() as tmp:
        for workers in (1, 2):
            m_path = f"{tmp}/dqn_w{workers}.pt"
            met_path = f"{tmp}/dqn_w{workers}.json"
            t_env = DrakarysEnv()
            t_agent = DQNAgent(device="cpu", seed=42)
            train_dqn.train(
                t_env, t_agent, episodes=6, model_path=m_path,
                save_every=0, eval_every=0, metrics_path=met_path,
                workers=workers, update_every=2, seed=42,
            )
            with open(met_path) as f:
                teams = json.load(f)["player_team"]
            assert teams.count(0) == 3 and teams.count(1) == 3, f"dqn w={workers}: {teams}"

        # 4. Equal 0/1 team distribution in train_dqn_v2 (sequential & parallel)
        for workers in (1, 2):
            m_path = f"{tmp}/dqn_v2_w{workers}.pt"
            met_path = f"{tmp}/dqn_v2_w{workers}.json"
            t_env = DrakarysEnv()
            t_agent = DQNv2Agent(device="cpu", seed=42, hidden_dim=64)
            train_dqn_v2.train(
                t_env, t_agent, episodes=6, model_path=m_path,
                save_every=0, eval_every=0, metrics_path=met_path,
                workers=workers, update_every=2, seed=42,
            )
            with open(met_path) as f:
                teams = json.load(f)["player_team"]
            assert teams.count(0) == 3 and teams.count(1) == 3, f"dqn_v2 w={workers}: {teams}"

    # 5. Equal 0/1 team distribution in train_agent and evaluate_agent
    seen_train_teams = []
    seen_eval_teams = []
    t_env = DrakarysEnv()
    orig_reset = t_env.reset

    def tracking_reset(seed=None, options=None):
        res = orig_reset(seed=seed, options=options)
        seen_train_teams.append(t_env.player_team)
        return res

    t_env.reset = tracking_reset
    q_agent = ta.QLearningAgent(state_size=100, action_size=22)
    ta.train_agent(t_env, q_agent, episodes=6, save_interval=100)
    assert seen_train_teams.count(0) == 3 and seen_train_teams.count(1) == 3

    def tracking_eval_reset(seed=None, options=None):
        res = orig_reset(seed=seed, options=options)
        seen_eval_teams.append(t_env.player_team)
        return res

    t_env.reset = tracking_eval_reset
    ta.evaluate_agent(t_env, q_agent, episodes=6)
    assert seen_eval_teams.count(0) == 3 and seen_eval_teams.count(1) == 3
    print("✓ Team switching and equal 0/1 training distribution verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", action="store_true", help="Record the match to JSON")
    parser.add_argument("--record-dir", default="recordings", help="Directory for recorded matches")
    args = parser.parse_args()
    success = test_environment(record=args.record, record_dir=args.record_dir)
    sys.exit(0 if success else 1)
