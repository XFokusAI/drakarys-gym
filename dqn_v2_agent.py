#!/usr/bin/env python3
"""
DQN v2 (Branching Dueling Double DQN) agent for Drakarys.

Expands the v1 action space so the 10 outfield players are split into 3
independent tactical groups (3-3-4 split matching the 4-3-3 kickoff formation):
  - Group 0 (3 forwards):    players [8, 9, 10]
  - Group 1 (3 midfielders): players [5, 6, 7]
  - Group 2 (4 defenders):   players [1, 2, 3, 4]
  (Player 0 is the pinned goalkeeper and always receives [0, 0].)

Each group independently selects from the 6 movement patterns, combined with
3 ball commands (none / pass / shoot) -> 6 * 6 * 6 * 3 = 648 joint actions.

Uses a Branching Dueling Q-Network (shared trunk + shared V(s) + 4 advantage
heads) so all 648 joint actions are represented with only 22 output neurons
and sample-efficient per-branch TD learning.
"""

import random
from collections import deque
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
except ImportError:
    torch = None
    nn = None
    optim = None

from eth_account import Account

from drakarys_env import (
    DELTA_X_RANGE,
    DELTA_Y_RANGE,
    FIELD_H,
    FIELD_W,
    N_PLAYERS,
    N_ROUNDS,
    N_TEAMS,
)
from dqn_agent import (
    BATCH_SIZE,
    COMMANDS,
    DISCOUNT_FACTOR,
    EXPLORATION_DECAY,
    EXPLORATION_RATE,
    LEARNING_RATE,
    MIN_EXPLORATION_RATE,
    MIN_REPLAY_SIZE,
    N_COMMANDS,
    N_MOVES,
    REPLAY_CAPACITY,
    STATE_DIM,
    TARGET_UPDATE_INTERVAL,
    TEAM_MOVES,
    TRAIN_FREQ,
    encode_state,
)

# 3-3-4 outfield player split (player 0 is the pinned goalkeeper)
PLAYER_GROUPS: Tuple[Tuple[str, Tuple[int, ...]], ...] = (
    ("forwards", (8, 9, 10)),       # 3 players
    ("midfielders", (5, 6, 7)),     # 3 players
    ("defenders", (1, 2, 3, 4)),    # 4 players
)
N_GROUPS = len(PLAYER_GROUPS)

# 4 action branches: (forwards_move, midfielders_move, defenders_move, ball_cmd)
BRANCH_DIMS: Tuple[int, ...] = (N_MOVES, N_MOVES, N_MOVES, N_COMMANDS)
N_BRANCHES = len(BRANCH_DIMS)
N_JOINT_ACTIONS = N_MOVES * N_MOVES * N_MOVES * N_COMMANDS  # 648


class BranchingDQNetwork(nn.Module):
    """Branching Dueling Q-Network for independent 3-3-4 group actions + command."""

    def __init__(
        self,
        state_dim: int = STATE_DIM,
        branch_dims: Sequence[int] = BRANCH_DIMS,
        hidden_dim: int = 256,
    ):
        super().__init__()
        self.state_dim = state_dim
        self.branch_dims = tuple(branch_dims)
        self.hidden_dim = hidden_dim

        self.trunk = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.value_head = nn.Linear(hidden_dim, 1)
        self.adv_heads = nn.ModuleList(
            [nn.Linear(hidden_dim, dim) for dim in self.branch_dims]
        )

    def forward(self, x: "torch.Tensor") -> List["torch.Tensor"]:
        h = self.trunk(x)
        v = self.value_head(h)  # (B, 1)
        qs: List[torch.Tensor] = []
        for head in self.adv_heads:
            adv = head(h)  # (B, dim_i)
            qs.append(v + adv - adv.mean(dim=1, keepdim=True))
        return qs


class ReplayBufferV2:
    """Fixed-size experience replay buffer storing 4-branch action tuples."""

    def __init__(self, capacity: int):
        self.buffer = deque(maxlen=capacity)

    def push(
        self,
        s: np.ndarray,
        actions: Tuple[int, int, int, int],
        r: float,
        s_next: np.ndarray,
        done: bool,
    ) -> None:
        self.buffer.append((s, tuple(int(a) for a in actions), float(r), s_next, bool(done)))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        s, a, r, s_next, done = zip(*batch)
        return (
            np.asarray(s, dtype=np.float32),
            np.asarray(a, dtype=np.int64),       # (B, 4)
            np.asarray(r, dtype=np.float32),
            np.asarray(s_next, dtype=np.float32),
            np.asarray(done, dtype=np.float32),
        )

    def __len__(self) -> int:
        return len(self.buffer)


class DQNv2Agent:
    """Branching Dueling Double DQN agent with independent 3-3-4 group movement.

    Same external interface as DQNAgent:
    get_action(state) -> action dict, learn(state, action, reward, next_state),
    learn_transitions(transitions, train_freq), save/load(filepath),
    account/private_key/address.
    """

    def __init__(
        self,
        state_size: int = None,
        action_size: int = None,
        private_key: str = None,
        player_team: int = 0,
        device: str = None,
        seed: int = None,
        train_freq: int = TRAIN_FREQ,
        hidden_dim: int = 256,
    ):
        if torch is None:
            raise ImportError("DQNv2Agent requires PyTorch: pip install torch")

        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)
            random.seed(seed)

        self.player_team = player_team
        self.state_dim = STATE_DIM
        self.branch_dims = BRANCH_DIMS
        self.action_size = N_JOINT_ACTIONS
        self.hidden_dim = hidden_dim
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.policy_net = BranchingDQNetwork(
            self.state_dim, self.branch_dims, hidden_dim=hidden_dim
        ).to(self.device)
        self.target_net = BranchingDQNetwork(
            self.state_dim, self.branch_dims, hidden_dim=hidden_dim
        ).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=LEARNING_RATE)
        self.replay = ReplayBufferV2(REPLAY_CAPACITY)

        self.exploration_rate = EXPLORATION_RATE
        self.discount_factor = DISCOUNT_FACTOR
        self.train_freq = max(1, int(train_freq))
        self.env_steps = 0
        self.learn_steps = 0
        self.last_loss = None

        if private_key:
            self.account = Account.from_key(private_key)
        else:
            self.account = Account.create()
        self.private_key = self.account.key.hex()
        self.address = self.account.address

        # Maps returned action dict id -> 4-branch action tuple
        self._last_action: Optional[Tuple[int, Tuple[int, int, int, int]]] = None

    # ------------------------------------------------------------------
    # Action selection
    # ------------------------------------------------------------------

    def get_action(self, state: Dict) -> Dict:
        """Epsilon-greedy action selection across all 4 branches."""
        if random.random() < self.exploration_rate:
            branches = tuple(random.randrange(dim) for dim in self.branch_dims)
        else:
            branches = self._greedy_branches(state)

        action = self._action_from_branches(branches, state)
        self._last_action = (id(action), branches)
        return action

    def _greedy_branches(self, state: Dict) -> Tuple[int, int, int, int]:
        with torch.no_grad():
            s = torch.as_tensor(
                encode_state(state, self.player_team),
                dtype=torch.float32,
                device=self.device,
            ).unsqueeze(0)
            q_branches = self.policy_net(s)
            return tuple(int(q.argmax(1).item()) for q in q_branches)

    def _action_from_branches(
        self,
        branches: Tuple[int, int, int, int],
        state: Dict,
    ) -> Dict:
        fwd_m, mid_m, def_m, cmd_i = branches
        group_moves = (fwd_m, mid_m, def_m)

        deltas: List[List[int]] = [[0, 0] for _ in range(N_PLAYERS)]
        attack_dir = 1 if self.player_team == 0 else -1
        bh_team, bh_player = int(state["ball_holder"][0]), int(state["ball_holder"][1])
        bx, by = state["player_positions"][bh_team][bh_player]
        my_positions = state["player_positions"][self.player_team]

        for (_, player_indices), move_i in zip(PLAYER_GROUPS, group_moves):
            move = TEAM_MOVES[move_i]
            for idx in player_indices:
                deltas[idx] = self._player_delta(move, my_positions[idx], bx, by, attack_dir)

        command = COMMANDS[cmd_i]
        holder = bh_player if bh_team == self.player_team else 0
        pass_target = self._best_pass_target(state) if command == "pass" else holder

        return {
            "player_deltas": deltas,
            "pass_target": pass_target,
            "shoot": 1 if command == "shoot" else 0,
        }

    @staticmethod
    def _player_delta(
        move: str,
        pos: Sequence[int],
        bx: int,
        by: int,
        attack_dir: int,
    ) -> List[int]:
        if move == "hold":
            return [0, 0]
        if move == "attack":
            return [attack_dir * DELTA_X_RANGE, 0]
        if move == "defend":
            return [-attack_dir * DELTA_X_RANGE, 0]
        if move == "push_up":
            return [0, -DELTA_Y_RANGE]
        if move == "push_down":
            return [0, DELTA_Y_RANGE]
        if move == "chase_ball":
            px, py = pos
            return [
                int(np.sign(bx - px)) * DELTA_X_RANGE,
                int(np.sign(by - py)) * DELTA_Y_RANGE,
            ]
        return [0, 0]

    def _best_pass_target(self, state: Dict) -> int:
        """Heuristic pass target: most advanced outfield player other than holder."""
        positions = np.asarray(
            state["player_positions"][self.player_team], dtype=np.float32
        )
        xs = positions[:, 0].copy()
        xs[0] = -np.inf
        bh_team, bh_player = int(state["ball_holder"][0]), int(state["ball_holder"][1])
        if bh_team == self.player_team and 0 <= bh_player < N_PLAYERS:
            xs[bh_player] = -np.inf
        if self.player_team == 0:
            return int(np.argmax(xs))
        return int(np.argmin(np.where(np.isfinite(xs), xs, np.inf)))

    def _action_to_branches(self, action: Dict) -> Tuple[int, int, int, int]:
        """Map an env action dict back to its 4-branch action tuple."""
        if self._last_action is not None and id(action) == self._last_action[0]:
            return self._last_action[1]

        deltas = np.asarray(
            action.get("player_deltas") or [[0, 0]] * N_PLAYERS, dtype=float
        )
        attack_dir = 1 if self.player_team == 0 else -1
        moves: List[int] = []
        for _, indices in PLAYER_GROUPS:
            grp = deltas[list(indices)]
            if not grp.any():
                moves.append(0)
            else:
                mean = grp.mean(axis=0)
                if abs(mean[0]) >= abs(mean[1]):
                    moves.append(1 if mean[0] * attack_dir > 0 else 2)
                else:
                    moves.append(3 if mean[1] < 0 else 4)

        shoot = int(action.get("shoot", 0))
        cmd_i = 2 if shoot else (1 if action.get("pass_target") else 0)
        return (moves[0], moves[1], moves[2], cmd_i)

    # ------------------------------------------------------------------
    # Learning
    # ------------------------------------------------------------------

    def learn(self, state: Dict, action: Dict, reward: float, next_state: Dict) -> None:
        """Store transition and run a gradient step every `train_freq` transitions."""
        branches = self._action_to_branches(action)
        s = encode_state(state, self.player_team)
        s_next = encode_state(next_state, self.player_team)
        done = bool(next_state["state_idx"][0] >= N_ROUNDS)
        self.replay.push(s, branches, float(reward), s_next, done)
        self.env_steps += 1

        self.exploration_rate = max(
            MIN_EXPLORATION_RATE,
            self.exploration_rate * EXPLORATION_DECAY,
        )

        if len(self.replay) >= MIN_REPLAY_SIZE and self.env_steps % self.train_freq == 0:
            self._update()

    def learn_transitions(
        self,
        transitions: List[
            Tuple[np.ndarray, Tuple[int, int, int, int], float, np.ndarray, bool]
        ],
        train_freq: Optional[int] = None,
    ) -> None:
        """Push pre-encoded transitions from parallel rollouts and run 1 gradient
        update every `train_freq` transitions."""
        freq = max(1, int(train_freq if train_freq is not None else self.train_freq))
        n_updates = 0
        for s, branches, reward, s_next, done in transitions:
            self.replay.push(s, branches, float(reward), s_next, bool(done))
            self.env_steps += 1
            self.exploration_rate = max(
                MIN_EXPLORATION_RATE,
                self.exploration_rate * EXPLORATION_DECAY,
            )
            if len(self.replay) >= MIN_REPLAY_SIZE and self.env_steps % freq == 0:
                n_updates += 1

        for _ in range(n_updates):
            self._update()

    def _update(self) -> None:
        s, a, r, s_next, done = self.replay.sample(BATCH_SIZE)
        s_t = torch.as_tensor(s, dtype=torch.float32, device=self.device)
        a_t = torch.as_tensor(a, dtype=torch.long, device=self.device)  # (B, 4)
        r_t = torch.as_tensor(r, dtype=torch.float32, device=self.device)
        s_next_t = torch.as_tensor(s_next, dtype=torch.float32, device=self.device)
        done_t = torch.as_tensor(done, dtype=torch.float32, device=self.device)

        q_branches = self.policy_net(s_t)

        with torch.no_grad():
            next_policy_qs = self.policy_net(s_next_t)
            next_target_qs = self.target_net(s_next_t)
            next_vals = []
            for b in range(N_BRANCHES):
                next_a = next_policy_qs[b].argmax(1, keepdim=True)
                next_q = next_target_qs[b].gather(1, next_a).squeeze(1)
                next_vals.append(next_q)
            mean_next_q = torch.stack(next_vals, dim=0).mean(dim=0)
            target = r_t + self.discount_factor * mean_next_q * (1.0 - done_t)

        loss = sum(
            nn.functional.smooth_l1_loss(
                q_branches[b].gather(1, a_t[:, b : b + 1]).squeeze(1), target
            )
            for b in range(N_BRANCHES)
        ) / N_BRANCHES

        self.last_loss = float(loss.item())
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), 10.0)
        self.optimizer.step()

        self.learn_steps += 1
        if self.learn_steps % TARGET_UPDATE_INTERVAL == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, filepath: str) -> None:
        torch.save(
            {
                "version": 2,
                "hidden_dim": self.hidden_dim,
                "branch_dims": self.branch_dims,
                "policy": self.policy_net.state_dict(),
                "target": self.target_net.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "exploration_rate": self.exploration_rate,
                "learn_steps": self.learn_steps,
                "env_steps": self.env_steps,
            },
            filepath,
        )

    def load(self, filepath: str) -> None:
        ckpt = torch.load(filepath, map_location=self.device)
        ckpt_hidden = ckpt.get("hidden_dim", self.hidden_dim)
        if ckpt_hidden != self.hidden_dim:
            self.hidden_dim = ckpt_hidden
            self.policy_net = BranchingDQNetwork(
                self.state_dim, self.branch_dims, hidden_dim=self.hidden_dim
            ).to(self.device)
            self.target_net = BranchingDQNetwork(
                self.state_dim, self.branch_dims, hidden_dim=self.hidden_dim
            ).to(self.device)
            self.optimizer = optim.Adam(self.policy_net.parameters(), lr=LEARNING_RATE)

        self.policy_net.load_state_dict(ckpt["policy"])
        self.target_net.load_state_dict(ckpt["target"])
        try:
            self.optimizer.load_state_dict(ckpt["optimizer"])
        except ValueError:
            print("optimizer state incompatible - starting fresh")
        self.exploration_rate = ckpt["exploration_rate"]
        self.learn_steps = ckpt["learn_steps"]
        self.env_steps = ckpt.get("env_steps", 0)
