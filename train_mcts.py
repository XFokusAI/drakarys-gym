#!/usr/bin/env python3
"""
AlphaZero-style self-play training script for the Drakarys MCTS + NN agent.

Each iteration:
  1. Plays `games_per_iter` self-play matches using `sim_engine.DrakarysSim`
     with PUCT MCTS guided by the current PolicyValueNet.
  2. Records (encoded_state, mcts_policy, match_outcome) from both teams'
     perspectives into a rolling replay buffer.
  3. Runs minibatch SGD updates minimizing policy cross-entropy + value MSE.
  4. Periodically evaluates the greedy MCTS agent against random and
     fixed-strategy baselines (and optionally against DrakarysEnv).

Usage:
    python3 train_mcts.py --iterations 20 --games-per-iter 10 --simulations 48
    python3 train_mcts.py --resume mcts_model.pt --iterations 20
"""

import argparse
import json
import os
import random
import sys
import time
from collections import deque
from pathlib import Path
from typing import Callable, Deque, Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from drakarys_env import DrakarysEnv
from sim_engine import (
    DELTA_X_RANGE,
    DELTA_Y_RANGE,
    FIELD_H,
    FIELD_W,
    N_PLAYERS,
    DrakarysSim,
)
from mcts_agent import (
    MCTSAgent,
    encode_state,
    is_terminal,
    step_obs,
    terminal_value,
)
from train_agent import RandomAgent, evaluate_agent


def new_sim_obs(rng: random.Random) -> Dict:
    """Create a fresh match observation at round 1 (post-kickoff) via DrakarysSim."""
    sim = DrakarysSim()
    idx = sim.new_match(seed=rng.getrandbits(256))
    # Advance round 0 (kickoff no-op, matches sim_engine convention)
    zero_move = {
        "stateIdx": 0,
        "deltaPlayerPositions": [[0, 0]] * N_PLAYERS,
        "commands": [0, 0],
        "seedPart": str(rng.getrandbits(128)),
    }
    sim.reveal(idx, [zero_move, zero_move])
    metadata, st = sim.get_match_data(idx)
    return {
        "player_positions": [
            [list(p) for p in team["playerPositions"]] for team in st["teams"]
        ],
        "ball_holder": [st["hasBallTeamIdx"], st["hasBallPlayerIdx"]],
        "score": list(st["score"]),
        "state_idx": [metadata["stateIdx"]],
        "player_stats": metadata["playerStats"],
        "player_team": 0,
    }


def random_action(rng: random.Random) -> Dict:
    return {
        "player_deltas": [
            [
                rng.randint(-DELTA_X_RANGE, DELTA_X_RANGE),
                rng.randint(-DELTA_Y_RANGE, DELTA_Y_RANGE),
            ]
            for _ in range(N_PLAYERS)
        ],
        "pass_target": rng.randint(0, N_PLAYERS - 1),
        "shoot": rng.randint(0, 1),
    }


def fixed_strategy_action(state: Dict, team: int) -> Dict:
    """Deterministic attack/press heuristic baseline."""
    attack_dir = 1 if team == 0 else -1
    my_players = state["player_positions"][team]
    holder_team = int(state["ball_holder"][0])
    holder_idx = int(state["ball_holder"][1])
    have_ball = holder_team == team

    if have_ball:
        hx, _ = my_players[holder_idx]
        in_opp_half = (hx > FIELD_W / 2) if team == 0 else (hx < FIELD_W / 2)
        if in_opp_half:
            pass_target, shoot = holder_idx, 1
        else:
            best_prog = -1e9
            pass_target = holder_idx
            for j, (x, _) in enumerate(my_players):
                if j == 0 or j == holder_idx:
                    continue
                prog = attack_dir * (x - hx)
                if prog > best_prog:
                    best_prog = prog
                    pass_target = j
            shoot = 0
    else:
        pass_target, shoot = 0, 0

    deltas: List[List[int]] = []
    bx, by = state["player_positions"][holder_team][holder_idx]
    for j, (x, y) in enumerate(my_players):
        if j == 0:
            deltas.append([0, 0])
        elif have_ball:
            dy = 1 if FIELD_H / 2 > y else (-1 if FIELD_H / 2 < y else 0)
            deltas.append([DELTA_X_RANGE * attack_dir, dy])
        else:
            sx = 1 if bx > x else (-1 if bx < x else 0)
            sy = 1 if by > y else (-1 if by < y else 0)
            deltas.append([sx * DELTA_X_RANGE, sy * DELTA_Y_RANGE])

    return {
        "player_deltas": deltas,
        "pass_target": pass_target,
        "shoot": shoot,
    }


def play_self_play_game(
    agent: MCTSAgent,
    rng: random.Random,
    temp_threshold: int = 10,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray, float]], List[int]]:
    """Run one full self-play match and return training examples + final score."""
    state = new_sim_obs(rng)
    trajectory: List[Tuple[np.ndarray, np.ndarray, int]] = []

    while not is_terminal(state):
        round_idx = int(state["state_idx"][0])
        temp = 1.0 if round_idx <= temp_threshold else 0.1

        act0, _, pi0 = agent.get_action_and_policy(
            state, team=0, temperature=temp, add_noise=True
        )
        act1, _, pi1 = agent.get_action_and_policy(
            state, team=1, temperature=temp, add_noise=True
        )

        trajectory.append((encode_state(state, 0), pi0, 0))
        trajectory.append((encode_state(state, 1), pi1, 1))

        state = step_obs(state, act0, act1, rng)

    z0 = terminal_value(state, 0)
    z1 = terminal_value(state, 1)
    examples = [
        (s_vec, pi, z0 if team == 0 else z1) for s_vec, pi, team in trajectory
    ]
    return examples, list(state["score"])


def evaluate_against(
    agent: MCTSAgent,
    opponent_fn: Callable,
    games: int = 20,
    seed: Optional[int] = None,
) -> Tuple[float, float, float]:
    """Evaluate greedy MCTSAgent (playing half as team 0, half as team 1)."""
    rng = random.Random(seed)
    wins = 0
    draws = 0
    goal_diffs = []

    for g in range(games):
        my_team = g % 2
        opp_team = 1 - my_team
        state = new_sim_obs(rng)

        while not is_terminal(state):
            my_act = agent.get_action(state, team=my_team, temperature=0.0)
            opp_act = opponent_fn(state, opp_team, rng)
            if my_team == 0:
                state = step_obs(state, my_act, opp_act, rng)
            else:
                state = step_obs(state, opp_act, my_act, rng)

        diff = state["score"][my_team] - state["score"][opp_team]
        goal_diffs.append(diff)
        if diff > 0:
            wins += 1
        elif diff == 0:
            draws += 1

    return wins / games, draws / games, float(np.mean(goal_diffs))


def train(
    agent: MCTSAgent,
    iterations: int = 20,
    games_per_iter: int = 10,
    train_epochs: int = 4,
    batch_size: int = 64,
    buffer_capacity: int = 20_000,
    model_path: str = "mcts_model.pt",
    metrics_path: Optional[str] = "mcts_metrics.json",
    eval_every: int = 5,
    eval_games: int = 10,
    seed: Optional[int] = None,
) -> dict:
    """Run AlphaZero-style self-play + network training."""
    rng = random.Random(seed)
    replay: Deque[Tuple[np.ndarray, np.ndarray, float]] = deque(maxlen=buffer_capacity)
    metrics = {
        "iterations": [],
        "total_loss": [],
        "policy_loss": [],
        "value_loss": [],
        "win_rate": [],
        "draw_rate": [],
        "avg_goals_per_game": [],
        "vs_random_win_rate": [],
        "vs_random_draw_rate": [],
        "vs_fixed_win_rate": [],
        "vs_fixed_draw_rate": [],
    }

    wins = draws = total_games = 0
    start = time.time()
    for it in range(1, iterations + 1):
        goals_total = 0
        for _ in range(games_per_iter):
            examples, score = play_self_play_game(agent, rng)
            replay.extend(examples)
            goals_total += score[0] + score[1]
            total_games += 1
            if score[0] > score[1]:
                wins += 1
            elif score[0] == score[1]:
                draws += 1

        avg_goals = goals_total / max(1, games_per_iter)
        win_rate = wins / max(1, total_games)
        draw_rate = draws / max(1, total_games)

        losses, p_losses, v_losses = [], [], []
        if len(replay) >= batch_size:
            data = list(replay)
            steps_per_epoch = max(1, len(data) // batch_size)
            for _ in range(train_epochs):
                rng.shuffle(data)
                for step_i in range(steps_per_epoch):
                    batch = data[step_i * batch_size : (step_i + 1) * batch_size]
                    if len(batch) < batch_size:
                        continue
                    s_b, pi_b, z_b = zip(*batch)
                    tot, pl, vl = agent.train_batch(
                        np.asarray(s_b, dtype=np.float32),
                        np.asarray(pi_b, dtype=np.float32),
                        np.asarray(z_b, dtype=np.float32),
                    )
                    losses.append(tot)
                    p_losses.append(pl)
                    v_losses.append(vl)

        mean_loss = float(np.mean(losses)) if losses else 0.0
        mean_pl = float(np.mean(p_losses)) if p_losses else 0.0
        mean_vl = float(np.mean(v_losses)) if v_losses else 0.0

        elapsed = time.time() - start
        print(
            f"iter {it:>3}/{iterations}"
            f" | win_rate {win_rate:.3f}"
            f" | draw_rate {draw_rate:.3f}"
            f" | loss {mean_loss:.4f} (pi {mean_pl:.4f}, v {mean_vl:.4f})"
            f" | avg_goals {avg_goals:.2f}"
            f" | buffer {len(replay)}"
            f" | {elapsed:.1f}s",
            flush=True,
        )

        vs_rand_wr = None
        vs_rand_dr = None
        vs_fixed_wr = None
        vs_fixed_dr = None
        if eval_every and (it % eval_every == 0 or it == iterations):
            r_wr, r_dr, r_gd = evaluate_against(
                agent, lambda s, t, r: random_action(r), games=eval_games, seed=seed
            )
            f_wr, f_dr, f_gd = evaluate_against(
                agent,
                lambda s, t, r: fixed_strategy_action(s, t),
                games=eval_games,
                seed=seed,
            )
            vs_rand_wr = r_wr
            vs_rand_dr = r_dr
            vs_fixed_wr = f_wr
            vs_fixed_dr = f_dr
            print(
                f"  eval ({eval_games} games):"
                f" vs random W={r_wr:.3f} D={r_dr:.3f} GD={r_gd:+.2f}"
                f" | vs fixed W={f_wr:.3f} D={f_dr:.3f} GD={f_gd:+.2f}",
                flush=True,
            )

        metrics["iterations"].append(it)
        metrics["total_loss"].append(mean_loss)
        metrics["policy_loss"].append(mean_pl)
        metrics["value_loss"].append(mean_vl)
        metrics["win_rate"].append(win_rate)
        metrics["draw_rate"].append(draw_rate)
        metrics["avg_goals_per_game"].append(avg_goals)
        metrics["vs_random_win_rate"].append(vs_rand_wr)
        metrics["vs_random_draw_rate"].append(vs_rand_dr)
        metrics["vs_fixed_win_rate"].append(vs_fixed_wr)
        metrics["vs_fixed_draw_rate"].append(vs_fixed_dr)

        agent.save(model_path)

    print(f"checkpoint saved -> {model_path}")
    if metrics_path:
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=2)
        print(f"metrics saved -> {metrics_path}")

    return metrics


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Train Drakarys MCTS + Policy-Value NN agent via self-play"
    )
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--games-per-iter", type=int, default=10)
    parser.add_argument("--simulations", type=int, default=48)
    parser.add_argument("--c-puct", type=float, default=1.5)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--train-epochs", type=int, default=4)
    parser.add_argument("--buffer-capacity", type=int, default=20_000)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--eval-games", type=int, default=10)
    parser.add_argument("--final-eval-episodes", type=int, default=20)
    parser.add_argument("--model-path", default=str(here / "mcts_model.pt"))
    parser.add_argument("--metrics-path", default=str(here / "mcts_metrics.json"))
    parser.add_argument("--resume", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default=None, help="e.g. cpu, cuda")
    args = parser.parse_args()

    agent = MCTSAgent(
        n_simulations=args.simulations,
        c_puct=args.c_puct,
        hidden_dim=args.hidden_dim,
        lr=args.lr,
        private_key=os.environ.get("MCTS_AGENT_KEY"),
        device=args.device,
        seed=args.seed,
    )
    if args.resume:
        agent.load(args.resume)
        print(f"resumed from {args.resume} (train_steps={agent.train_steps})")

    print(
        f"MCTS+NN agent {agent.address} | device={agent.device}"
        f" | sims={agent.n_simulations} | actions={agent.action_size}"
        f" | state_dim={agent.state_dim}"
    )

    train(
        agent,
        iterations=args.iterations,
        games_per_iter=args.games_per_iter,
        train_epochs=args.train_epochs,
        batch_size=args.batch_size,
        buffer_capacity=args.buffer_capacity,
        model_path=args.model_path,
        metrics_path=args.metrics_path,
        eval_every=args.eval_every,
        eval_games=args.eval_games,
        seed=args.seed,
    )

    if args.final_eval_episodes > 0:
        env = DrakarysEnv(agent_names=("MCTS Agent", "Random Opponent"))
        print("\nFinal greedy evaluation:")
        evaluate_agent(env, agent, episodes=args.final_eval_episodes)

        print("\nRandom-agent baseline:")
        random_agent = RandomAgent(private_key=os.environ.get("RANDOM_AGENT_KEY"))
        evaluate_agent(env, random_agent, episodes=args.final_eval_episodes)
        env.close()


if __name__ == "__main__":
    main()
