#!/usr/bin/env python3
"""
Match recorder for DrakarysEnv.

Captures each state of a match in a JSON format compatible with the
xfokus-ai Drakarys match viewer (roster, normalized 0..1 coordinates,
ball holder, score, actions/events, and per-step rewards).
"""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

FIELD_W, FIELD_H = 1024, 512
N_PLAYERS = 11
N_TEAMS = 2

# Same roster surnames as xfokus-ai/back/matchView.js
SURNAMES = [
    "Vaughn",
    "Halloran",
    "Petrov",
    "Iversen",
    "Okafor",
    "Mendes",
    "Draycott",
    "Lindqvist",
    "Basara",
    "Kovac",
    "Whitlock",
    "Sorensen",
    "Duarte",
    "Ellington",
    "Nakamura",
    "Bianchi",
    "Rusanov",
    "Faraday",
    "Adeyemi",
    "Castellan",
    "Voss",
    "Mbeki",
]


def player_id(team_idx: int, player_idx: int) -> str:
    return f"{'A' if team_idx == 0 else 'B'}{player_idx + 1}"


def _norm(value: float, size: float) -> float:
    return min(1.0, max(0.0, float(value) / size))


def _clamp_stat(value: int) -> int:
    return min(99, max(0, int(value)))


def short_label(label: Optional[str], fallback: str) -> str:
    if not label:
        return fallback
    if label.startswith("0x") and len(label) == 42:
        return f"{label[:6]}…{label[-4:]}"
    return str(label)


def roster_from_stats(player_stats: List[List[List[int]]]) -> Dict[str, Dict]:
    roster: Dict[str, Dict] = {}
    for t in range(N_TEAMS):
        for j in range(N_PLAYERS):
            stats = player_stats[t][j] if t < len(player_stats) and j < len(player_stats[t]) else [0, 0]
            roster[player_id(t, j)] = {
                "number": j + 1,
                "name": SURNAMES[t * N_PLAYERS + j],
                "skill": _clamp_stat(stats[0]),
                "speed": _clamp_stat(stats[1]),
            }
    return roster


def _has_nonzero_stats(player_stats: List[List[List[int]]]) -> bool:
    for team in player_stats:
        for stats in team:
            if stats[0] or stats[1]:
                return True
    return False


def _derive_action(prev_obs: Optional[Dict], curr_obs: Dict, events: Optional[List[Dict]]) -> Optional[Dict]:
    """Build a front-end action object from sim events or state deltas."""
    if events:
        shots = [e for e in events if e.get("kind") == "shot"]
        if shots:
            s = shots[0]
            return {"type": "shoot", "from": player_id(s["teamIdx"], s["playerIdx"])}
        interceptions = [e for e in events if e.get("kind") == "interception"]
        if interceptions:
            ic = interceptions[0]
            return {
                "type": "intercept",
                "from": player_id(ic["fromTeam"], ic["fromPlayer"]),
                "to": player_id(ic["toTeam"], ic["toPlayer"]),
            }
        passes = [e for e in events if e.get("kind") == "pass"]
        if passes:
            p = passes[0]
            return {
                "type": "pass",
                "from": player_id(p["teamIdx"], p["fromPlayer"]),
                "to": player_id(p["teamIdx"], p["toPlayer"]),
            }

    if prev_obs is None:
        return None

    prev_t, prev_p = int(prev_obs["ball_holder"][0]), int(prev_obs["ball_holder"][1])
    curr_t, curr_p = int(curr_obs["ball_holder"][0]), int(curr_obs["ball_holder"][1])
    prev_id = player_id(prev_t, prev_p)
    curr_id = player_id(curr_t, curr_p)
    if prev_id == curr_id:
        return None
    if prev_t == curr_t:
        return {"type": "pass", "from": prev_id, "to": curr_id}
    if curr_p != 0:
        return {"type": "intercept", "from": prev_id, "to": curr_id}

    positions = curr_obs["player_positions"][prev_t]
    holder_pos = positions[prev_p]
    in_opposing_half = (holder_pos[0] > FIELD_W / 2) if prev_t == 0 else (holder_pos[0] < FIELD_W / 2)
    if in_opposing_half:
        return {"type": "shoot", "from": prev_id}
    shooter = 0
    for j, pos in enumerate(positions):
        if (prev_t == 0 and pos[0] > positions[shooter][0]) or (prev_t == 1 and pos[0] < positions[shooter][0]):
            shooter = j
    return {"type": "shoot", "from": player_id(prev_t, shooter)}


def _obs_to_state(
    obs: Dict,
    prev_obs: Optional[Dict] = None,
    reward: Optional[float] = None,
    events: Optional[List[Dict]] = None,
    commands: Optional[Dict] = None,
) -> Dict:
    players = []
    positions = obs["player_positions"]
    for t in range(N_TEAMS):
        team_label = "A" if t == 0 else "B"
        for j in range(N_PLAYERS):
            raw_x, raw_y = positions[t][j]
            players.append({
                "id": player_id(t, j),
                "team": team_label,
                "x": round(_norm(raw_x, FIELD_W), 6),
                "y": round(_norm(raw_y, FIELD_H), 6),
            })

    holder_team = int(obs["ball_holder"][0])
    holder_player = int(obs["ball_holder"][1])
    holder = player_id(holder_team, holder_player) if holder_player < N_PLAYERS else None
    ball_raw = positions[holder_team][holder_player] if holder else [0, 0]

    state_entry = {
        "stateIdx": int(obs["state_idx"][0]),
        "players": players,
        "ball": {
            "x": round(_norm(ball_raw[0], FIELD_W), 6),
            "y": round(_norm(ball_raw[1], FIELD_H), 6),
            "hasBall": holder,
        },
        "score": {"A": int(obs["score"][0]), "B": int(obs["score"][1])},
        "action": _derive_action(prev_obs, obs, events),
        "events": list(events) if events else [],
    }
    if reward is not None:
        state_entry["reward"] = round(float(reward), 6)
    if commands is not None:
        state_entry["commands"] = commands
    return state_entry


class MatchRecorder:
    """Records a single Drakarys match from reset through termination."""

    def __init__(
        self,
        match_idx: int,
        engine: str = "sim",
        agent0: Optional[str] = None,
        agent1: Optional[str] = None,
        episode: Optional[int] = None,
    ):
        self.match_idx = match_idx
        self.engine = engine
        self.agent0 = short_label(agent0, "Agent A")
        self.agent1 = short_label(agent1, "Opponent B")
        self.episode = episode
        self.created_at = datetime.now(timezone.utc).isoformat()
        self.roster: Dict[str, Dict] = {}
        self.states: List[Dict] = []
        self.status = "in_progress"
        self.total_reward = 0.0
        self._last_obs: Optional[Dict] = None
        self._roster_initialized = False

    def record_initial(self, obs: Dict) -> None:
        stats = obs.get("player_stats")
        if stats:
            self.roster = roster_from_stats(stats)
            self._roster_initialized = _has_nonzero_stats(stats)
        self.states = [_obs_to_state(obs)]
        self._last_obs = obs

    def record_step(
        self,
        obs: Dict,
        reward: Optional[float] = None,
        events: Optional[List[Dict]] = None,
        commands: Optional[Dict] = None,
    ) -> None:
        stats = obs.get("player_stats")
        if stats and not self._roster_initialized and _has_nonzero_stats(stats):
            self.roster = roster_from_stats(stats)
            self._roster_initialized = True
        if reward is not None:
            self.total_reward += float(reward)
        self.states.append(_obs_to_state(obs, self._last_obs, reward=reward, events=events, commands=commands))
        self._last_obs = obs

    def finish(self) -> None:
        self.status = "finished"

    def to_dict(self) -> Dict:
        final_score = self.states[-1]["score"] if self.states else {"A": 0, "B": 0}
        return {
            "id": str(self.match_idx),
            "episode": self.episode,
            "engine": self.engine,
            "agent0": self.agent0,
            "agent1": self.agent1,
            "createdAt": self.created_at,
            "status": self.status,
            "finalScore": final_score,
            "totalReward": round(self.total_reward, 6),
            "stateCount": len(self.states),
            "roster": self.roster,
            "states": self.states,
        }

    def save(self, filepath: Path) -> Path:
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)
        return path


def load_recording(filepath: Path) -> Dict:
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def list_recordings(record_dir: Path) -> List[Dict]:
    """Return summary metadata for all recorded match JSON files in a directory."""
    directory = Path(record_dir)
    if not directory.exists():
        return []
    items = []
    for path in sorted(directory.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            data = load_recording(path)
            if not isinstance(data, dict) or "states" not in data:
                continue
            states = data.get("states", [])
            final_score = data.get("finalScore") or (states[-1]["score"] if states else {"A": 0, "B": 0})
            items.append({
                "file": path.name,
                "id": str(data.get("id", path.stem)),
                "episode": data.get("episode"),
                "engine": data.get("engine", "sim"),
                "agent0": data.get("agent0", "Agent A"),
                "agent1": data.get("agent1", "Opponent B"),
                "createdAt": data.get("createdAt"),
                "status": data.get("status", "finished"),
                "finalScore": final_score,
                "totalReward": data.get("totalReward"),
                "stateCount": len(states),
            })
        except (OSError, json.JSONDecodeError, KeyError, TypeError):
            continue
    return items
