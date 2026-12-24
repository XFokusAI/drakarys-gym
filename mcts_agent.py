#!/usr/bin/env python3
"""
AlphaZero-style Monte Carlo Tree Search (MCTS) + Policy-Value Neural Network
agent for Drakarys_GAME_0.

Architecture:
  - PolicyValueNet: shared MLP trunk (93 -> 256 -> 256) with a policy head
    (18 macro-action logits) and a value head (expected outcome in [-1, 1]).
  - MCTS: PUCT tree search over the 18 macro-actions using `sim_engine.DrakarysSim`
    as the exact forward model, with progressive widening over stochastic
    skill-roll and simultaneous opponent-move outcomes.
  - MCTSAgent: drop-in agent with get_action(state), self-play policy
    extraction, batched policy+value training, and checkpoint save/load.

Requires PyTorch: pip install torch
"""

import math
import random
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torch.optim as optim
except ImportError:
    torch = None
    nn = None
    F = None
    optim = None

from eth_account import Account

from sim_engine import (
    DELTA_X_RANGE,
    DELTA_Y_RANGE,
    FIELD_H,
    FIELD_W,
    N_PLAYERS,
    N_ROUNDS,
    N_TEAMS,
    DrakarysSim,
)

# Macro-action space (same 6 x 3 = 18 structure as dqn_agent.py)
TEAM_MOVES = ["hold", "attack", "defend", "push_up", "push_down", "chase_ball"]
COMMANDS = ["none", "pass", "shoot"]
N_MOVES = len(TEAM_MOVES)
N_COMMANDS = len(COMMANDS)
N_ACTIONS = N_MOVES * N_COMMANDS

# Encoded observation dimension:
#   my_pos (22) + opp_pos (22) + ball (2) + score (2) + state_idx (1)
#   + my_stats (22) + opp_stats (22) + player_team (1) = 94
STATE_DIM = 94

# Default hyperparameters
DEFAULT_SIMULATIONS = 64
DEFAULT_C_PUCT = 1.5
DEFAULT_DIRICHLET_ALPHA = 0.3
DEFAULT_DIRICHLET_EPS = 0.25
DEFAULT_LR = 1e-3
DEFAULT_WEIGHT_DECAY = 1e-4


def is_terminal(state: Dict) -> bool:
    return int(state["state_idx"][0]) >= N_ROUNDS


def terminal_value(state: Dict, team: int) -> float:
    """Match outcome in [-1, 1] from `team`'s perspective."""
    s_my = int(state["score"][team])
    s_opp = int(state["score"][1 - team])
    if s_my > s_opp:
        return 1.0
    if s_my < s_opp:
        return -1.0
    return 0.0


def _action_to_sim_move(state_idx: int, action: Dict, rng: random.Random) -> Dict:
    return {
        "stateIdx": state_idx,
        "deltaPlayerPositions": [
            [int(dx), int(dy)] for dx, dy in action["player_deltas"]
        ],
        "commands": [int(action["pass_target"]), int(action["shoot"])],
        "seedPart": str(rng.getrandbits(128)),
    }


def step_obs(
    state: Dict,
    action0: Dict,
    action1: Dict,
    rng: Optional[random.Random] = None,
) -> Dict:
    """Advance an observation dict by one round using `sim_engine.DrakarysSim`."""
    cur_idx = int(state["state_idx"][0])
    if cur_idx >= N_ROUNDS:
        return state

    rng = rng or random.Random()
    sim = DrakarysSim()
    sim.matches[0] = {
        "stateIdx": cur_idx,
        "playerStats": state["player_stats"],
        "teams": [
            {
                "playerPositions": [[int(p[0]), int(p[1])] for p in team],
                "pass": False,
                "passingTo": 0,
                "shoot": False,
            }
            for team in state["player_positions"]
        ],
        "score": [int(state["score"][0]), int(state["score"][1])],
        "hasBallTeamIdx": int(state["ball_holder"][0]),
        "hasBallPlayerIdx": int(state["ball_holder"][1]),
        "lastEvents": [],
    }
    moves = [
        _action_to_sim_move(cur_idx, action0, rng),
        _action_to_sim_move(cur_idx, action1, rng),
    ]
    sim.reveal(0, moves)
    metadata, st = sim.get_match_data(0)
    return {
        "player_positions": [
            [list(p) for p in team["playerPositions"]] for team in st["teams"]
        ],
        "ball_holder": [st["hasBallTeamIdx"], st["hasBallPlayerIdx"]],
        "score": list(st["score"]),
        "state_idx": [metadata["stateIdx"]],
        "player_stats": metadata["playerStats"],
        "player_team": int(state.get("player_team", 0)),
    }


def encode_state(state: Dict, player_team: Optional[int] = None) -> np.ndarray:
    """Encode an observation dict into a team-symmetric 94-dim vector.

    The agent's team is always encoded first, and for team 1 the x-axis is
    mirrored (FIELD_W - x) so both teams always attack toward +x, with a final
    indicator feature for whether the agent is playing as team 0 (0.0) or
    team 1 (1.0).
    """
    if player_team is None:
        player_team = int(state.get("player_team", 0))
    t, o = player_team, 1 - player_team
    pos = np.asarray(state["player_positions"], dtype=np.float32)

    my_pos = pos[t].copy()
    opp_pos = pos[o].copy()
    if player_team == 1:
        my_pos[:, 0] = FIELD_W - my_pos[:, 0]
        opp_pos[:, 0] = FIELD_W - opp_pos[:, 0]

    field = np.array([FIELD_W, FIELD_H], dtype=np.float32)
    my_pos /= field
    opp_pos /= field

    stats = (
        np.asarray(
            state.get("player_stats", np.zeros((N_TEAMS, N_PLAYERS, 2))),
            dtype=np.float32,
        )
        / 99.0
    )

    bh_team, bh_player = int(state["ball_holder"][0]), int(state["ball_holder"][1])
    ball = np.array(
        [1.0 if bh_team == t else 0.0, bh_player / float(N_PLAYERS - 1)],
        dtype=np.float32,
    )
    score = np.asarray(state["score"], dtype=np.float32)
    rel_score = np.array([score[t], score[o]], dtype=np.float32) / float(N_ROUNDS)
    idx = np.array([float(state["state_idx"][0]) / float(N_ROUNDS)], dtype=np.float32)
    team_flag = np.array([1.0 if player_team == 1 else 0.0], dtype=np.float32)

    return np.concatenate(
        [
            my_pos.flatten(),
            opp_pos.flatten(),
            ball,
            rel_score,
            idx,
            stats[t].flatten(),
            stats[o].flatten(),
            team_flag,
        ]
    )


def _team_deltas(move: str, state: Dict, team: int) -> List[List[int]]:
    attack_dir = 1 if team == 0 else -1
    if move == "hold":
        return [[0, 0]] * N_PLAYERS
    if move == "attack":
        return [[DELTA_X_RANGE * attack_dir, 0]] * N_PLAYERS
    if move == "defend":
        return [[-DELTA_X_RANGE * attack_dir, 0]] * N_PLAYERS
    if move == "push_up":
        return [[0, -DELTA_Y_RANGE]] * N_PLAYERS
    if move == "push_down":
        return [[0, DELTA_Y_RANGE]] * N_PLAYERS
    if move == "chase_ball":
        bh_team, bh_player = int(state["ball_holder"][0]), int(state["ball_holder"][1])
        bx, by = state["player_positions"][bh_team][bh_player]
        deltas = []
        for px, py in state["player_positions"][team]:
            sx = 1 if bx > px else (-1 if bx < px else 0)
            sy = 1 if by > py else (-1 if by < py else 0)
            deltas.append([sx * DELTA_X_RANGE, sy * DELTA_Y_RANGE])
        return deltas
    return [[0, 0]] * N_PLAYERS


def _best_pass_target(state: Dict, team: int) -> int:
    """Most advanced field player other than the current holder (excludes GK 0)."""
    positions = state["player_positions"][team]
    bh_team, bh_player = int(state["ball_holder"][0]), int(state["ball_holder"][1])
    best_i = 1
    best_val = -1e9 if team == 0 else 1e9
    for i in range(1, N_PLAYERS):
        if bh_team == team and i == bh_player:
            continue
        x = positions[i][0]
        if (team == 0 and x > best_val) or (team == 1 and x < best_val):
            best_val = x
            best_i = i
    return best_i


def action_from_index(idx: int, state: Dict, team: int) -> Dict:
    """Decode a macro-action index [0, 17] into a Game 0 action dict."""
    move_i, cmd_i = divmod(int(idx), N_COMMANDS)
    deltas = _team_deltas(TEAM_MOVES[move_i], state, team)
    command = COMMANDS[cmd_i]

    holder = (
        int(state["ball_holder"][1])
        if int(state["ball_holder"][0]) == team
        else 0
    )
    pass_target = _best_pass_target(state, team) if command == "pass" else holder
    return {
        "player_deltas": deltas,
        "pass_target": pass_target,
        "shoot": 1 if command == "shoot" else 0,
    }


if nn is not None:

    class PolicyValueNet(nn.Module):
        """Dual-headed MLP predicting action priors P(a|s) and state value v(s)."""

        def __init__(
            self,
            state_dim: int = STATE_DIM,
            n_actions: int = N_ACTIONS,
            hidden_dim: int = 256,
        ):
            super().__init__()
            self.trunk = nn.Sequential(
                nn.Linear(state_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
            )
            self.policy_head = nn.Linear(hidden_dim, n_actions)
            self.value_head = nn.Sequential(
                nn.Linear(hidden_dim, 64),
                nn.ReLU(),
                nn.Linear(64, 1),
                nn.Tanh(),
            )

        def forward(self, x: "torch.Tensor") -> Tuple["torch.Tensor", "torch.Tensor"]:
            h = self.trunk(x)
            policy_logits = self.policy_head(h)
            value = self.value_head(h).squeeze(-1)
            return policy_logits, value

        @torch.no_grad()
        def predict(
            self, state_vec: np.ndarray, device: "torch.device"
        ) -> Tuple[np.ndarray, float]:
            t = torch.as_tensor(state_vec, dtype=torch.float32, device=device).unsqueeze(0)
            logits, value = self.forward(t)
            priors = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
            return priors, float(value.item())

else:
    PolicyValueNet = None


class _MCTSNode:
    """Single node in the Monte Carlo search tree."""

    __slots__ = (
        "state",
        "priors",
        "visit_counts",
        "total_values",
        "children",
        "expanded",
    )

    def __init__(self, state: Dict):
        self.state = state
        self.priors: Optional[np.ndarray] = None
        self.visit_counts = np.zeros(N_ACTIONS, dtype=np.int32)
        self.total_values = np.zeros(N_ACTIONS, dtype=np.float64)
        self.children: Dict[int, List["_MCTSNode"]] = {}
        self.expanded = False


class MCTS:
    """PUCT Monte Carlo Tree Search guided by a PolicyValueNet."""

    def __init__(
        self,
        net: "PolicyValueNet",
        device: "torch.device",
        n_simulations: int = DEFAULT_SIMULATIONS,
        c_puct: float = DEFAULT_C_PUCT,
        dirichlet_alpha: float = DEFAULT_DIRICHLET_ALPHA,
        dirichlet_eps: float = DEFAULT_DIRICHLET_EPS,
        seed: Optional[int] = None,
    ):
        self.net = net
        self.device = device
        self.n_simulations = n_simulations
        self.c_puct = c_puct
        self.dirichlet_alpha = dirichlet_alpha
        self.dirichlet_eps = dirichlet_eps
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)

    def _select_action(self, node: _MCTSNode) -> int:
        total_n = int(node.visit_counts.sum())
        sqrt_total = math.sqrt(total_n + 1e-8)
        q = np.divide(
            node.total_values,
            node.visit_counts,
            out=np.zeros(N_ACTIONS, dtype=np.float64),
            where=node.visit_counts > 0,
        )
        u = self.c_puct * node.priors * sqrt_total / (1.0 + node.visit_counts)
        return int(np.argmax(q + u))

    def _sample_opponent_action(self, state: Dict, opp_team: int) -> Dict:
        priors, _ = self.net.predict(encode_state(state, opp_team), self.device)
        priors = priors / priors.sum()
        opp_idx = int(self.np_rng.choice(N_ACTIONS, p=priors))
        return action_from_index(opp_idx, state, opp_team)

    def search(
        self,
        root_state: Dict,
        team: int,
        add_noise: bool = False,
    ) -> np.ndarray:
        """Run `n_simulations` PUCT rollouts and return root visit counts."""
        self.net.eval()
        root = _MCTSNode(root_state)
        priors, _ = self.net.predict(encode_state(root_state, team), self.device)

        if add_noise:
            noise = self.np_rng.dirichlet(
                np.full(N_ACTIONS, self.dirichlet_alpha, dtype=np.float64)
            )
            priors = (1.0 - self.dirichlet_eps) * priors + self.dirichlet_eps * noise

        root.priors = priors
        root.expanded = True

        opp_team = 1 - team
        for _ in range(self.n_simulations):
            node = root
            path: List[Tuple[_MCTSNode, int]] = []

            # Selection + progressive widening over stochastic/opponent outcomes
            while node.expanded and not is_terminal(node.state):
                a = self._select_action(node)
                path.append((node, a))
                outcomes = node.children.get(a)
                max_children = max(1, int(math.sqrt(int(node.visit_counts[a]) + 1)))
                if outcomes is None or len(outcomes) < max_children:
                    my_act = action_from_index(a, node.state, team)
                    opp_act = self._sample_opponent_action(node.state, opp_team)
                    if team == 0:
                        next_state = step_obs(node.state, my_act, opp_act, self.rng)
                    else:
                        next_state = step_obs(node.state, opp_act, my_act, self.rng)
                    child = _MCTSNode(next_state)
                    if outcomes is None:
                        node.children[a] = [child]
                    else:
                        outcomes.append(child)
                    node = child
                    break
                node = self.rng.choice(outcomes)

            # Leaf evaluation
            if is_terminal(node.state):
                value = terminal_value(node.state, team)
            else:
                leaf_priors, value = self.net.predict(
                    encode_state(node.state, team), self.device
                )
                node.priors = leaf_priors
                node.expanded = True

            # Backpropagation
            for parent, action_idx in reversed(path):
                parent.visit_counts[action_idx] += 1
                parent.total_values[action_idx] += value

        return root.visit_counts.copy()


def visit_counts_to_policy(
    visit_counts: np.ndarray, temperature: float = 1.0
) -> np.ndarray:
    """Convert MCTS root visit counts to an action probability distribution."""
    counts = visit_counts.astype(np.float64)
    if counts.sum() <= 0:
        return np.full(N_ACTIONS, 1.0 / N_ACTIONS, dtype=np.float32)

    if temperature <= 1e-6:
        pi = np.zeros(N_ACTIONS, dtype=np.float32)
        pi[int(np.argmax(counts))] = 1.0
        return pi

    scaled = np.power(counts, 1.0 / temperature)
    total = scaled.sum()
    if total <= 0 or not np.isfinite(total):
        pi = np.zeros(N_ACTIONS, dtype=np.float32)
        pi[int(np.argmax(counts))] = 1.0
        return pi
    return (scaled / total).astype(np.float32)


class MCTSAgent:
    """AlphaZero-style MCTS + Policy-Value Neural Network agent for Drakarys.

    Same get_action(state) / save(path) / load(path) / account interface as
    DQNAgent, plus get_action_and_policy() and train_batch() for self-play.
    """

    def __init__(
        self,
        player_team: int = 0,
        n_simulations: int = DEFAULT_SIMULATIONS,
        c_puct: float = DEFAULT_C_PUCT,
        hidden_dim: int = 256,
        lr: float = DEFAULT_LR,
        weight_decay: float = DEFAULT_WEIGHT_DECAY,
        private_key: Optional[str] = None,
        device: Optional[str] = None,
        seed: Optional[int] = None,
    ):
        if torch is None:
            raise ImportError("MCTSAgent requires PyTorch: pip install torch")

        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)
            random.seed(seed)

        self.player_team = player_team
        self.state_dim = STATE_DIM
        self.action_size = N_ACTIONS
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.weight_decay = weight_decay
        self.n_simulations = n_simulations
        self.c_puct = c_puct
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.net = PolicyValueNet(
            state_dim=self.state_dim,
            n_actions=self.action_size,
            hidden_dim=hidden_dim,
        ).to(self.device)
        self.optimizer = optim.AdamW(
            self.net.parameters(), lr=lr, weight_decay=weight_decay
        )

        self.mcts = MCTS(
            net=self.net,
            device=self.device,
            n_simulations=n_simulations,
            c_puct=c_puct,
            seed=seed,
        )
        self.np_rng = np.random.default_rng(seed)
        self.train_steps = 0
        self.last_loss: Optional[float] = None

        self.account = (
            Account.from_key(private_key) if private_key else Account.create()
        )
        self.private_key = self.account.key.hex()
        self.address = self.account.address

    def get_action_and_policy(
        self,
        state: Dict,
        team: Optional[int] = None,
        temperature: float = 1.0,
        add_noise: bool = False,
    ) -> Tuple[Dict, int, np.ndarray]:
        """Run MCTS from `state` and return (action_dict, action_idx, pi)."""
        t = self.player_team if team is None else team
        counts = self.mcts.search(state, team=t, add_noise=add_noise)
        pi = visit_counts_to_policy(counts, temperature=temperature)
        if temperature <= 1e-6:
            idx = int(np.argmax(pi))
        else:
            idx = int(self.np_rng.choice(N_ACTIONS, p=pi))
        return action_from_index(idx, state, t), idx, pi

    def get_action(
        self,
        state: Dict,
        team: Optional[int] = None,
        temperature: float = 0.0,
    ) -> Dict:
        """Select a move using MCTS (greedy by default for evaluation/play)."""
        action, _, _ = self.get_action_and_policy(
            state, team=team, temperature=temperature, add_noise=False
        )
        return action

    def train_batch(
        self,
        states: np.ndarray,
        target_pis: np.ndarray,
        target_vs: np.ndarray,
    ) -> Tuple[float, float, float]:
        """One gradient step on AlphaZero loss: MSE(v, z) - pi * log P(a|s)."""
        self.net.train()
        s = torch.as_tensor(states, dtype=torch.float32, device=self.device)
        pi = torch.as_tensor(target_pis, dtype=torch.float32, device=self.device)
        z = torch.as_tensor(target_vs, dtype=torch.float32, device=self.device)

        logits, v = self.net(s)
        log_probs = F.log_softmax(logits, dim=-1)
        policy_loss = -(pi * log_probs).sum(dim=-1).mean()
        value_loss = F.mse_loss(v, z)
        loss = policy_loss + value_loss

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.net.parameters(), 5.0)
        self.optimizer.step()

        self.train_steps += 1
        total = float(loss.item())
        self.last_loss = total
        return total, float(policy_loss.item()), float(value_loss.item())

    def save(self, filepath: str) -> None:
        torch.save(
            {
                "net": self.net.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "train_steps": self.train_steps,
                "hidden_dim": self.hidden_dim,
                "state_dim": self.state_dim,
                "action_size": self.action_size,
            },
            filepath,
        )

    def load(self, filepath: str) -> None:
        ckpt = torch.load(filepath, map_location=self.device, weights_only=True)
        ckpt_hidden = int(ckpt.get("hidden_dim", self.hidden_dim))
        if ckpt_hidden != self.hidden_dim:
            self.hidden_dim = ckpt_hidden
            self.net = PolicyValueNet(
                state_dim=self.state_dim,
                n_actions=self.action_size,
                hidden_dim=self.hidden_dim,
            ).to(self.device)
            self.optimizer = optim.AdamW(
                self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay
            )
            self.mcts.net = self.net
        self.net.load_state_dict(ckpt["net"])
        if "optimizer" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer"])
        self.train_steps = int(ckpt.get("train_steps", 0))
