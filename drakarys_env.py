#!/usr/bin/env python3
"""
Drakarys GAME_0 Reinforcement Learning Environment.

Gym-compatible environment backed by the pure-Python DrakarysSim game engine.
"""

import random
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:
    gym = None
    spaces = None

from eth_account import Account

from match_recorder import MatchRecorder
from sim_engine import DrakarysSim

# Game constants
FIELD_W, FIELD_H = 1024, 512
N_PLAYERS = 11
N_TEAMS = 2
N_ROUNDS = 20
DELTA_X_RANGE = 5
DELTA_Y_RANGE = 5


class DrakarysEnv(gym.Env if gym else object):
    """
    Gym-compatible environment for Drakarys GAME_0.

    Observation space:
    - player_positions: (2, 11, 2) - x,y coordinates for each player
    - ball_holder: (2,) - team_idx, player_idx
    - score: (2,) - goals for each team
    - state_idx: (1,) - current round
    - player_stats: (2, 11, 2) - skill and speed for each player
    - player_team: int - which team the agent is playing as (0 or 1)

    Action space:
    - player_deltas: (11, 2) - x,y movement for each player
    - pass_target: (1,) - player index to pass to (0-10)
    - shoot: (1,) - whether to shoot (0 or 1)
    """

    def __init__(
        self,
        player_key: Optional[str] = None,
        player_team: int = 0,
        record: bool = False,
        record_dir: str = "recordings",
        record_every: int = 1,
        agent_names: Optional[Tuple[str, str]] = None,
    ):
        super().__init__()

        if player_key:
            self.player_account = Account.from_key(player_key)
        else:
            self.player_account = Account.create()
        self.player_key = self.player_account.key.hex()
        self.player_address = self.player_account.address

        self.player_team = player_team
        self.sim = DrakarysSim()
        self.match_idx: Optional[int] = None
        self.current_state_idx = 0
        self.revealed_states = set()
        self.episode_rewards = []
        self.last_score = [0, 0]
        self.record = record
        self.record_dir = Path(record_dir)
        self.record_every = max(1, int(record_every))
        self.agent_names = agent_names
        self._episode_count = 0
        self._recorder: Optional[MatchRecorder] = None
        self.last_recording_path: Optional[Path] = None

        if spaces:
            self.action_space = spaces.Dict({
                "player_deltas": spaces.Box(
                    low=-DELTA_X_RANGE,
                    high=DELTA_X_RANGE,
                    shape=(N_PLAYERS, 2),
                    dtype=int,
                ),
                "pass_target": spaces.Discrete(N_PLAYERS),
                "shoot": spaces.Discrete(2),
            })

            self.observation_space = spaces.Dict({
                "player_positions": spaces.Box(
                    low=0,
                    high=max(FIELD_W, FIELD_H),
                    shape=(N_TEAMS, N_PLAYERS, 2),
                    dtype=int,
                ),
                "ball_holder": spaces.Box(low=0, high=N_TEAMS - 1, shape=(2,), dtype=int),
                "score": spaces.Box(low=0, high=N_ROUNDS, shape=(2,), dtype=int),
                "state_idx": spaces.Box(low=0, high=N_ROUNDS, shape=(1,), dtype=int),
                "player_stats": spaces.Box(
                    low=0,
                    high=99,
                    shape=(N_TEAMS, N_PLAYERS, 2),
                    dtype=int,
                ),
                "player_team": spaces.Discrete(N_TEAMS),
            })

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict] = None,
    ) -> Tuple[Dict, Dict]:
        """Reset the environment and start a new match."""
        if seed is not None:
            random.seed(seed)

        if options and options.get("player_team") is not None:
            team = int(options["player_team"])
            if team not in (0, 1):
                raise ValueError(f"player_team must be 0 or 1, got {team}")
            self.player_team = team

        self.match_idx = self.sim.new_match()
        self.current_state_idx = 0
        self.revealed_states = set()
        self.episode_rewards = []
        self.last_score = [0, 0]
        self._episode_count += 1
        self._recorder = None
        self.last_recording_path = None

        obs = self._get_observation()

        if self.record and (self._episode_count - 1) % self.record_every == 0:
            if self.agent_names:
                agent0, agent1 = (
                    self.agent_names
                    if self.player_team == 0
                    else (self.agent_names[1], self.agent_names[0])
                )
            elif self.player_team == 0:
                agent0, agent1 = self.player_address, "Opponent"
            else:
                agent0, agent1 = "Opponent", self.player_address
            self._recorder = MatchRecorder(
                match_idx=self.match_idx,
                engine="sim",
                agent0=agent0,
                agent1=agent1,
                episode=self._episode_count,
            )
            self._recorder.record_initial(obs)

        return obs, self._get_info()

    def step(self, action: Dict) -> Tuple[Dict, float, bool, bool, Dict]:
        """Advance the match by one round."""
        move = self._action_to_move(action)
        opponent_move = self._generate_opponent_move()
        self._execute_round(move, opponent_move)

        obs = self._get_observation()
        reward = self._calculate_reward(obs)
        self.episode_rewards.append(reward)

        terminated = self._is_terminated()
        truncated = self._is_truncated()

        if self._recorder is not None:
            events = self.sim.get_last_events(self.match_idx)
            commands = (
                {"A": move["commands"], "B": opponent_move["commands"]}
                if self.player_team == 0
                else {"A": opponent_move["commands"], "B": move["commands"]}
            )
            self._recorder.record_step(obs, reward=reward, events=events, commands=commands)
            if terminated or truncated:
                self._recorder.finish()
                self.last_recording_path = self.save_recording()

        return obs, reward, terminated, truncated, self._get_info()

    def _get_observation(self) -> Dict:
        metadata, state = self.sim.get_match_data(self.match_idx)
        return self._obs_from_match_data(metadata, state, player_team=self.player_team)

    @staticmethod
    def _obs_from_match_data(metadata: Dict, state: Dict, player_team: int = 0) -> Dict:
        return {
            "player_positions": [
                [list(p) for p in team["playerPositions"]]
                for team in state["teams"]
            ],
            "ball_holder": [state["hasBallTeamIdx"], state["hasBallPlayerIdx"]],
            "score": list(state["score"]),
            "state_idx": [metadata["stateIdx"]],
            "player_stats": [
                [list(p) for p in team]
                for team in metadata["playerStats"]
            ],
            "player_team": int(player_team),
        }

    def _action_to_move(self, action: Dict) -> Dict:
        deltas = [[int(x), int(y)] for x, y in action["player_deltas"]]
        return {
            "stateIdx": int(self.current_state_idx),
            "deltaPlayerPositions": deltas,
            "commands": [int(action["pass_target"]), int(action["shoot"])],
            "seedPart": str(random.getrandbits(128)),
        }

    def _generate_opponent_move(self) -> Dict:
        return {
            "stateIdx": self.current_state_idx,
            "deltaPlayerPositions": [
                [
                    random.randint(-DELTA_X_RANGE, DELTA_X_RANGE),
                    random.randint(-DELTA_Y_RANGE, DELTA_Y_RANGE),
                ]
                for _ in range(N_PLAYERS)
            ],
            "commands": [random.randint(0, N_PLAYERS - 1), random.randint(0, 1)],
            "seedPart": str(random.getrandbits(128)),
        }

    def _execute_round(self, my_move: Dict, opponent_move: Dict) -> None:
        moves = (
            [my_move, opponent_move]
            if self.player_team == 0
            else [opponent_move, my_move]
        )
        if self.sim.reveal(self.match_idx, moves):
            self.revealed_states.add(self.current_state_idx)
            self.current_state_idx += 1

    def _calculate_reward(self, obs: Dict) -> float:
        score = obs["score"]
        my_score = score[self.player_team]
        opp_score = score[1 - self.player_team]

        score_diff = my_score - self.last_score[self.player_team]
        opp_score_diff = opp_score - self.last_score[1 - self.player_team]
        self.last_score = score.copy()

        reward = 0.0
        if score_diff > 0:
            reward += 1.0
        if opp_score_diff > 0:
            reward -= 1.0

        if self.current_state_idx >= N_ROUNDS:
            if my_score > opp_score:
                reward += 5.0
            elif my_score < opp_score:
                reward -= 5.0

        return reward

    def _is_terminated(self) -> bool:
        return self.current_state_idx >= N_ROUNDS

    def _is_truncated(self) -> bool:
        return False

    def get_recording(self) -> Optional[Dict]:
        """Return the current episode's recorded match payload, if recording is active."""
        return self._recorder.to_dict() if self._recorder is not None else None

    def save_recording(self, filepath: Optional[str] = None) -> Optional[Path]:
        """Save the current episode's recording to disk and return the file path."""
        if self._recorder is None:
            return None
        if filepath is not None:
            target = Path(filepath)
        else:
            ts = time.strftime("%Y%m%d_%H%M%S")
            target = self.record_dir / f"match_{ts}_ep{self._episode_count:04d}_m{self.match_idx}.json"
        return self._recorder.save(target)

    def _get_info(self) -> Dict:
        return {
            "match_idx": self.match_idx,
            "current_state_idx": self.current_state_idx,
            "player_team": self.player_team,
            "episode_rewards": self.episode_rewards,
            "recording_path": str(self.last_recording_path) if self.last_recording_path else None,
        }

    def render(self) -> None:
        pass

    def close(self) -> None:
        pass


if __name__ == "__main__":
    env = DrakarysEnv()
    obs, info = env.reset()

    for _ in range(5):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        print(f"Step {info['current_state_idx']}: reward={reward}")

        if terminated or truncated:
            break

    env.close()
