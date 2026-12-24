#!/usr/bin/env python3
"""
Training script for the Drakarys DQN agent.

In `--engine sim` mode, matches are rolled out in parallel across worker
processes (configured with `--workers` and `--batch-episodes`), and the
collected transitions are pushed to the replay buffer to update the network
after each parallel batch.

In `--engine chain` mode, episodes run sequentially against the local anvil
chain (2 transactions per round: commit + reveal). Learning only starts once
the replay buffer holds MIN_REPLAY_SIZE transitions (~13 episodes of warmup).

Checkpoints store policy/target/optimizer state plus epsilon, so
training can be resumed with --resume.

Usage:
    python3 train_dqn.py --engine sim --episodes 500 --workers 4
    python3 train_dqn.py --resume dqn_model.pt --engine sim --episodes 500
"""

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))

from drakarys_env import DrakarysEnv, N_ROUNDS
from dqn_agent import DQNAgent, TRAIN_FREQ, encode_state
from train_agent import RandomAgent, evaluate_agent


# Per-process state for parallel rollout workers
_WORKER_ENV: Optional[DrakarysEnv] = None
_WORKER_AGENT: Optional[DQNAgent] = None
_WORKER_WEIGHT_VERSION: int = -1


def _init_rollout_worker(
    player_team: int,
    record: bool,
    record_dir: str,
    record_every: int,
    agent_names: Tuple[str, str],
) -> None:
    """Initialize a persistent sim environment and CPU policy copy in each worker."""
    global _WORKER_ENV, _WORKER_AGENT, _WORKER_WEIGHT_VERSION
    torch.set_num_threads(1)
    _WORKER_ENV = DrakarysEnv(
        engine="sim",
        player_team=player_team,
        record=record,
        record_dir=record_dir,
        record_every=record_every,
        agent_names=agent_names,
    )
    _WORKER_AGENT = DQNAgent(player_team=player_team, device="cpu")
    _WORKER_ENV.player_account = _WORKER_AGENT.account
    _WORKER_ENV.player_key = _WORKER_AGENT.private_key
    _WORKER_ENV.player_address = _WORKER_AGENT.address
    _WORKER_WEIGHT_VERSION = -1


def _run_episode_worker(
    task: Tuple[int, Optional[int], int, Dict[str, torch.Tensor], float]
) -> Tuple[int, List[Tuple[np.ndarray, int, float, np.ndarray, bool]], float, int, int]:
    """Run one full match in a worker process and return encoded transitions."""
    global _WORKER_WEIGHT_VERSION
    episode_num, ep_seed, weight_version, weights, epsilon = task
    env = _WORKER_ENV
    agent = _WORKER_AGENT

    if weight_version != _WORKER_WEIGHT_VERSION:
        agent.policy_net.load_state_dict(weights)
        agent.policy_net.eval()
        _WORKER_WEIGHT_VERSION = weight_version

    agent.exploration_rate = epsilon

    if ep_seed is not None:
        random.seed(ep_seed)
        np.random.seed(ep_seed & 0xFFFFFFFF)
        torch.manual_seed(ep_seed)

    # Align episode number so optional match recordings don't collide across workers
    env._episode_count = episode_num - 1

    state, _ = env.reset()
    transitions: List[Tuple[np.ndarray, int, float, np.ndarray, bool]] = []
    total_reward = 0.0
    done = truncated = False

    while not (done or truncated):
        action = agent.get_action(state)
        action_idx = agent._action_to_index(action)
        next_state, reward, done, truncated, _ = env.step(action)

        s_enc = encode_state(state, agent.player_team)
        s_next_enc = encode_state(next_state, agent.player_team)
        is_done = bool(next_state["state_idx"][0] >= N_ROUNDS)
        transitions.append((s_enc, action_idx, float(reward), s_next_enc, is_done))

        state = next_state
        total_reward += float(reward)

    score = state["score"]
    s_for = int(score[env.player_team])
    s_against = int(score[1 - env.player_team])
    return episode_num, transitions, total_reward, s_for, s_against


def _record_episode_result(
    episode_num: int,
    total_reward: float,
    s_for: int,
    s_against: int,
    episode_rewards: List[float],
    metrics: Dict,
    wins: int,
    draws: int,
    agent: DQNAgent,
) -> Tuple[int, int]:
    """Update running counters and metrics after a completed episode."""
    episode_rewards.append(total_reward)
    if s_for > s_against:
        wins += 1
    elif s_for == s_against:
        draws += 1

    recent = episode_rewards[-100:]
    win_rate = wins / episode_num
    draw_rate = draws / episode_num

    metrics["episodes"].append(episode_num)
    metrics["avg_reward"].append(float(np.mean(recent)))
    metrics["win_rate"].append(win_rate)
    metrics["draw_rate"].append(draw_rate)
    metrics["epsilon"].append(agent.exploration_rate)
    metrics["loss"].append(agent.last_loss)
    metrics["score_for"].append(s_for)
    metrics["score_against"].append(s_against)
    return wins, draws


def _log_progress(
    episode_num: int,
    episodes: int,
    episode_rewards: List[float],
    metrics: Dict,
    wins: int,
    draws: int,
    agent: DQNAgent,
    start: float,
) -> None:
    recent = episode_rewards[-100:]
    win_rate = wins / episode_num
    draw_rate = draws / episode_num
    loss = agent.last_loss
    elapsed = time.time() - start
    loss_str = f"{loss:.4f}" if loss is not None else "warmup"
    print(
        f"episode {episode_num:>5}/{episodes}"
        f" | avg_reward(100) {np.mean(recent):+.3f}"
        f" | win_rate {win_rate:.3f}"
        f" | draw_rate {draw_rate:.3f}"
        f" | eps {agent.exploration_rate:.3f}"
        f" | loss {loss_str}"
        f" | goals {sum(metrics['score_for'][-10:])}-{sum(metrics['score_against'][-10:])}(10)"
        f" | replay {len(agent.replay)}"
        f" | {elapsed / 60:.1f}min"
    )


def train(
    env: DrakarysEnv,
    agent: DQNAgent,
    episodes: int,
    model_path: str,
    save_every: int = 50,
    eval_every: int = 0,
    eval_episodes: int = 20,
    metrics_path: str = None,
    workers: int = 1,
    batch_episodes: Optional[int] = None,
    update_every: Optional[int] = None,
    train_freq: Optional[int] = None,
    seed: Optional[int] = None,
):
    """Train the DQN agent, checkpointing and evaluating periodically.

    When `workers > 1` and `env.engine_mode == "sim"`, keeps `workers` matches
    running in parallel across worker processes and triggers a network update
    every `update_every` completed matches (default: 2), running 1 gradient
    step per `train_freq` collected transitions (default: 4).
    """
    env.player_account = agent.account
    env.player_key = agent.private_key
    env.player_address = agent.address

    if train_freq is not None:
        agent.train_freq = max(1, int(train_freq))

    if workers > 1 and env.engine_mode != "sim":
        print(
            f"warning: parallel workers ({workers}) require --engine sim; "
            "falling back to sequential execution for chain engine"
        )
        workers = 1

    episode_rewards: List[float] = []
    metrics = {
        "episodes": [], "avg_reward": [], "win_rate": [], "draw_rate": [],
        "epsilon": [], "loss": [], "score_for": [], "score_against": [],
    }
    wins = draws = 0
    start = time.time()

    if workers <= 1:
        for episode in range(episodes):
            state, _ = env.reset()
            total_reward = 0.0
            done = truncated = False

            while not (done or truncated):
                action = agent.get_action(state)
                next_state, reward, done, truncated, _ = env.step(action)
                agent.learn(state, action, reward, next_state)
                state = next_state
                total_reward += reward

            score = state["score"]
            s_for, s_against = score[env.player_team], score[1 - env.player_team]
            ep_num = episode + 1
            wins, draws = _record_episode_result(
                ep_num, total_reward, s_for, s_against,
                episode_rewards, metrics, wins, draws, agent,
            )

            if ep_num % 10 == 0:
                _log_progress(
                    ep_num, episodes, episode_rewards, metrics, wins, draws, agent, start
                )

            if save_every and ep_num % save_every == 0:
                agent.save(model_path)
                print(f"  checkpoint saved -> {model_path}")

            if eval_every and ep_num % eval_every == 0:
                print(f"  greedy eval ({eval_episodes} episodes):")
                evaluate_agent(env, agent, episodes=eval_episodes)
    else:
        trigger_every = max(1, update_every or batch_episodes or 2)
        seed_rng = random.Random(seed)
        completed = 0
        submitted = 0
        weight_version = 0
        cpu_weights = {
            k: v.detach().cpu()
            for k, v in agent.policy_net.state_dict().items()
        }

        print(
            f"parallel rollouts enabled: workers={workers} "
            f"| update_every={trigger_every} | train_freq={agent.train_freq}"
        )

        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_rollout_worker,
            initargs=(
                env.player_team,
                env.record,
                str(env.record_dir),
                env.record_every,
                env.agent_names,
            ),
        ) as pool:
            in_flight = set()
            pending_transitions: List[Tuple[np.ndarray, int, float, np.ndarray, bool]] = []
            pending_results: List[Tuple[int, float, int, int]] = []

            def _submit_next() -> None:
                nonlocal submitted
                submitted += 1
                task = (
                    submitted,
                    seed_rng.getrandbits(64) if seed is not None else None,
                    weight_version,
                    cpu_weights,
                    agent.exploration_rate,
                )
                in_flight.add(pool.submit(_run_episode_worker, task))

            for _ in range(min(workers, episodes)):
                _submit_next()

            while in_flight:
                done_futs, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
                for fut in done_futs:
                    ep_num, transitions, total_reward, s_for, s_against = fut.result()
                    pending_transitions.extend(transitions)
                    pending_results.append((ep_num, total_reward, s_for, s_against))

                if len(pending_results) >= trigger_every or (
                    submitted >= episodes and not in_flight
                ):
                    agent.learn_transitions(
                        pending_transitions,
                        train_freq=agent.train_freq,
                    )
                    weight_version += 1
                    cpu_weights = {
                        k: v.detach().cpu()
                        for k, v in agent.policy_net.state_dict().items()
                    }
                    pending_transitions.clear()

                    prev_completed = completed
                    pending_results.sort(key=lambda r: r[0])
                    for _, total_reward, s_for, s_against in pending_results:
                        completed += 1
                        wins, draws = _record_episode_result(
                            completed, total_reward, s_for, s_against,
                            episode_rewards, metrics, wins, draws, agent,
                        )
                    pending_results.clear()

                    if (prev_completed // 10) < (completed // 10):
                        _log_progress(
                            completed, episodes, episode_rewards, metrics, wins, draws, agent, start
                        )

                    if save_every and (prev_completed // save_every) < (completed // save_every):
                        agent.save(model_path)
                        print(f"  checkpoint saved -> {model_path}")

                    if eval_every and (prev_completed // eval_every) < (completed // eval_every):
                        print(f"  greedy eval ({eval_episodes} episodes):")
                        evaluate_agent(env, agent, episodes=eval_episodes)

                while submitted < episodes and len(in_flight) < workers:
                    _submit_next()

    agent.save(model_path)
    print(f"final checkpoint saved -> {model_path}")

    if metrics_path:
        with open(metrics_path, "w") as f:
            json.dump(metrics, f)
        print(f"metrics saved -> {metrics_path}")

    return episode_rewards


def main():
    parser = argparse.ArgumentParser(description="Train the Drakarys DQN agent")
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--model-path", default="dqn_model.pt")
    parser.add_argument("--metrics-path", default="dqn_metrics.json")
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--eval-every", type=int, default=100,
                        help="run a greedy eval every N episodes (0 to disable)")
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--final-eval-episodes", type=int, default=50)
    parser.add_argument("--resume", default=None,
                        help="checkpoint path to resume training from")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default=None, help="e.g. cpu, cuda")
    parser.add_argument("--engine", choices=["chain", "sim"], default="chain",
                        help="chain = anvil + contract, sim = local game engine (no foundry needed)")
    parser.add_argument("--workers", type=int, default=None,
                        help="number of parallel rollout workers in sim mode "
                             "(default: min(cpu_count, 8) for sim, 1 for chain)")
    parser.add_argument("--update-every", type=int, default=2,
                        help="trigger a network update after every N completed matches "
                             "in parallel mode (default: 2)")
    parser.add_argument("--batch-episodes", type=int, default=None,
                        help="deprecated alias for --update-every")
    parser.add_argument("--train-freq", type=int, default=TRAIN_FREQ,
                        help=f"run 1 gradient update every N collected transitions (default: {TRAIN_FREQ})")
    parser.add_argument("--record", action="store_true",
                        help="Record played matches as JSON for playout.py")
    parser.add_argument("--record-dir", default="recordings",
                        help="Directory to store recorded matches")
    parser.add_argument("--record-every", type=int, default=1,
                        help="Record 1 out of every N episodes when --record is enabled")
    args = parser.parse_args()

    workers = args.workers
    if workers is None:
        workers = min(os.cpu_count() or 1, 8) if args.engine == "sim" else 1

    env = DrakarysEnv(
        contract_path='./artifacts/Drakarys_GAME_0.json',
        engine=args.engine,
        record=args.record,
        record_dir=args.record_dir,
        record_every=args.record_every,
        agent_names=("DQN Agent", "Random Opponent"),
    )

    agent = DQNAgent(
        private_key=os.environ.get("DQN_AGENT_KEY"),
        player_team=env.player_team,
        device=args.device,
        seed=args.seed,
        train_freq=args.train_freq,
    )
    if args.resume:
        agent.load(args.resume)
        print(f"resumed from {args.resume} "
              f"(eps={agent.exploration_rate:.3f}, steps={agent.learn_steps})")

    print(f"DQN agent address: {agent.address}")
    print(f"device: {agent.device} | actions: {agent.action_size} | state_dim: {agent.state_dim}")

    train(
        env, agent,
        episodes=args.episodes,
        model_path=args.model_path,
        save_every=args.save_every,
        eval_every=args.eval_every,
        eval_episodes=args.eval_episodes,
        metrics_path=args.metrics_path,
        workers=workers,
        batch_episodes=args.batch_episodes,
        update_every=args.update_every if args.batch_episodes is None else args.batch_episodes,
        train_freq=args.train_freq,
        seed=args.seed,
    )

    if args.final_eval_episodes > 0:
        print("\nFinal greedy evaluation:")
        evaluate_agent(env, agent, episodes=args.final_eval_episodes)

        print("\nRandom-agent baseline:")
        random_agent = RandomAgent(private_key=os.environ.get("RANDOM_AGENT_KEY"))
        evaluate_agent(env, random_agent, episodes=args.final_eval_episodes)

    env.close()


if __name__ == "__main__":
    main()
