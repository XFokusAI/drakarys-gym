#!/usr/bin/env python3
"""
Unit and integration tests for the Drakarys MCTS + Policy-Value NN agent.

Run: python3 test_mcts.py
"""

import os
import random
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from drakarys_env import DrakarysEnv
from mcts_agent import (
    N_ACTIONS,
    STATE_DIM,
    MCTSAgent,
    action_from_index,
    encode_state,
    is_terminal,
    step_obs,
    terminal_value,
    visit_counts_to_policy,
)
from sim_engine import FIELD_H, FIELD_W, GOALKEEPER_X, N_PLAYERS, N_ROUNDS
from train_mcts import (
    evaluate_against,
    fixed_strategy_action,
    new_sim_obs,
    play_self_play_game,
    train,
)


def test_step_obs_and_symmetry():
    rng = random.Random(42)
    s = new_sim_obs(rng)
    assert s["state_idx"] == [1]
    gk0 = list(s["player_positions"][0][0])
    gk1 = list(s["player_positions"][1][0])
    assert gk0 == [GOALKEEPER_X, FIELD_H // 2]

    v0 = encode_state(s, 0)
    v1 = encode_state(s, 1)
    assert v0.shape == (STATE_DIM,)
    assert v0[-1] == 0.0 and v1[-1] == 1.0
    # Outfield 4-3-3 kickoff positions are mirrored across x = FIELD_W / 2
    assert np.allclose(v0[2:22], v1[2:22])
    assert np.allclose(v0[24:44], v1[24:44])

    for _ in range(N_ROUNDS - 1):
        a0 = {"player_deltas": [[5, -5]] * N_PLAYERS, "pass_target": 10, "shoot": 1}
        a1 = {"player_deltas": [[-5, 5]] * N_PLAYERS, "pass_target": 10, "shoot": 1}
        s = step_obs(s, a0, a1, rng)
        assert s["player_positions"][0][0] == gk0
        assert s["player_positions"][1][0] == gk1

    assert is_terminal(s)
    assert terminal_value(s, 0) == -terminal_value(s, 1)


def test_mcts_search_and_persistence():
    agent = MCTSAgent(n_simulations=16, seed=123, device="cpu")
    s = new_sim_obs(random.Random(123))

    act, idx, pi = agent.get_action_and_policy(s, team=0, temperature=1.0, add_noise=True)
    assert 0 <= idx < N_ACTIONS
    assert pi.shape == (N_ACTIONS,)
    assert np.isclose(pi.sum(), 1.0, atol=1e-5)
    assert len(act["player_deltas"]) == N_PLAYERS
    assert 0 <= act["pass_target"] < N_PLAYERS
    assert act["shoot"] in (0, 1)

    greedy_pi = visit_counts_to_policy(
        np.array([0, 5, 2] + [0] * (N_ACTIONS - 3)), temperature=0.0
    )
    assert greedy_pi[1] == 1.0 and greedy_pi.sum() == 1.0

    act1 = action_from_index(1 * 3 + 0, s, team=1)  # "attack" for team 1 -> -x
    assert act1["player_deltas"][1][0] < 0

    with tempfile.TemporaryDirectory() as tmp:
        ckpt = os.path.join(tmp, "mcts_test.pt")
        agent.save(ckpt)
        agent2 = MCTSAgent(n_simulations=16, seed=999, device="cpu")
        agent2.load(ckpt)
        v_in = encode_state(s, 0)
        p1, val1 = agent.net.predict(v_in, agent.device)
        p2, val2 = agent2.net.predict(v_in, agent2.device)
        assert np.allclose(p1, p2, atol=1e-6)
        assert abs(val1 - val2) < 1e-6

        # Custom hidden_dim checkpoint loads cleanly into default-width agent
        narrow = MCTSAgent(n_simulations=8, hidden_dim=64, seed=7, device="cpu")
        narrow_ckpt = os.path.join(tmp, "mcts_narrow.pt")
        narrow.save(narrow_ckpt)
        loader = MCTSAgent(n_simulations=8, hidden_dim=256, seed=8, device="cpu")
        loader.load(narrow_ckpt)
        assert loader.hidden_dim == 64
        pn, vn = narrow.net.predict(v_in, narrow.device)
        pl, vl = loader.net.predict(v_in, loader.device)
        assert np.allclose(pn, pl, atol=1e-6)
        assert abs(vn - vl) < 1e-6


def test_self_play_training_and_env_compat():
    agent = MCTSAgent(n_simulations=12, seed=42, device="cpu")
    examples, score = play_self_play_game(agent, random.Random(42))
    assert len(examples) == (N_ROUNDS - 1) * 2
    assert len(score) == 2

    with tempfile.TemporaryDirectory() as tmp:
        model_path = os.path.join(tmp, "mcts.pt")
        metrics_path = os.path.join(tmp, "metrics.json")
        metrics = train(
            agent,
            iterations=2,
            games_per_iter=3,
            train_epochs=2,
            batch_size=32,
            model_path=model_path,
            metrics_path=metrics_path,
            eval_every=2,
            eval_games=4,
            seed=42,
        )
        assert os.path.exists(model_path)
        assert os.path.exists(metrics_path)
        assert len(metrics["iterations"]) == 2
        assert agent.train_steps > 0

    wr, dr, _ = evaluate_against(
        agent, lambda st, t, r: fixed_strategy_action(st, t), games=2, seed=99
    )
    assert 0.0 <= wr <= 1.0 and 0.0 <= dr <= 1.0

    # Verify drop-in compatibility with DrakarysEnv
    env = DrakarysEnv(player_key=agent.private_key)
    obs, _ = env.reset(seed=7)
    done = truncated = False
    while not (done or truncated):
        obs, _, done, truncated, _ = env.step(agent.get_action(obs))
    env.close()


if __name__ == "__main__":
    test_step_obs_and_symmetry()
    test_mcts_search_and_persistence()
    test_self_play_training_and_env_compat()
    print("test_mcts.py PASS")
