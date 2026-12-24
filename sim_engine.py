#!/usr/bin/env python3
"""
Pure-Python game engine for Drakarys_GAME_0.

A faithful port of the on-chain `reveal` logic in Drakarys_GAME_0.sol:
same constants, same formation/stat initialization, same movement +
press/pass/shot resolution order, and the same keccak-based rng chain.
Given identical seedParts, produces identical match state to the
contract - without needing anvil or any transactions.

Only the game engine is simulated: commit-reveal verification and
signature checks are skipped (the environment generates both moves).
"""

import random
from typing import Dict, List

from eth_utils import keccak

# Constants matching Drakarys_GAME_0_Data.sol
FIELD_W, FIELD_H = 1024, 512
N_PLAYERS = 11
N_TEAMS = 2
N_ROUNDS = 20
N_STATS = 2
DELTA_X_RANGE = 5
DELTA_Y_RANGE = 5
GOALKEEPER_X = FIELD_W // 20  # 51
N_BALL_STEPS = 3
INTERCEPTION_DISTANCE_SQUARED = 100

UINT256 = 1 << 256
INT256_SIGN = 1 << 255


def _to_int256(value: int) -> int:
    """Reinterpret a uint256 as a signed int256."""
    value %= UINT256
    return value - UINT256 if value >= INT256_SIGN else value


def _rng(seed: int) -> int:
    """Solidity: int256(uint256(keccak256(abi.encodePacked(seed))))."""
    digest = int.from_bytes(keccak((seed % UINT256).to_bytes(32, "big")), "big")
    return _to_int256(digest)


def _smod(a: int, b: int) -> int:
    """Solidity signed modulo (truncated toward zero)."""
    return a % b if a >= 0 else -((-a) % b)


def _sdiv(a: int, b: int) -> int:
    """Solidity signed division (truncated toward zero)."""
    q = abs(a) // abs(b)
    return -q if (a < 0) != (b < 0) else q


def _clamp(value: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, value))


class DrakarysSim:
    """Simulated engine for Drakarys_GAME_0 matches."""

    def __init__(self):
        self.matches: Dict[int, Dict] = {}
        self._next_match_idx = 0

    def new_match(self, seed: int = None) -> int:
        """Create a fresh match and draw its kickoff state immediately.

        Unlike the contract (which initializes inside the first reveal),
        stats and formation are drawn at match creation so the reset
        observation already shows them. Driven by the module `random`
        generator - env.reset(seed=k) reproduces the same stat sheet,
        unseeded resets give a different one every episode.
        """
        match_idx = self._next_match_idx
        self._next_match_idx += 1
        m = self.matches[match_idx] = {
            "stateIdx": 0,
            "playerStats": [
                [[0] * N_STATS for _ in range(N_PLAYERS)] for _ in range(N_TEAMS)
            ],
            "teams": [
                {
                    "playerPositions": [[0, 0] for _ in range(N_PLAYERS)],
                    "pass": False,
                    "passingTo": 0,
                    "shoot": False,
                }
                for _ in range(N_TEAMS)
            ],
            "score": [0, 0],
            "hasBallTeamIdx": 0,
            "hasBallPlayerIdx": 0,
            "lastEvents": [],
        }
        base = seed if seed is not None else random.getrandbits(256)
        self._init_round(m, _rng(base))
        return match_idx

    def get_match_data(self, match_idx: int):
        """Return (metadata, state) in the same shape as the contract wrapper."""
        m = self.matches[match_idx]
        metadata = {"stateIdx": m["stateIdx"], "playerStats": m["playerStats"]}
        state = {
            "teams": m["teams"],
            "score": m["score"],
            "hasBallTeamIdx": m["hasBallTeamIdx"],
            "hasBallPlayerIdx": m["hasBallPlayerIdx"],
        }
        return metadata, state

    def get_last_events(self, match_idx: int) -> List[Dict]:
        """Return events emitted during the most recent reveal for this match."""
        return list(self.matches[match_idx].get("lastEvents", []))

    def reveal(self, match_idx: int, moves: List[Dict]) -> bool:
        """Advance the match by one round. Returns False if the match is over."""
        m = self.matches[match_idx]
        if m["stateIdx"] == N_ROUNDS:
            return False

        m["lastEvents"] = []
        seed = _rng(_to_int256(
            int(moves[0]["seedPart"]) // 2 + int(moves[1]["seedPart"])
        ))

        if m["stateIdx"] == 0:
            # init already happened at match creation - the first round only
            # advances stateIdx (its deltas/commands are ignored on-chain too)
            m["stateIdx"] += 1
            return True

        self._move_players(m, moves)
        seed = self._resolve_ball(m, moves, seed)
        m["stateIdx"] += 1
        return True

    def _init_round(self, m: Dict, seed: int) -> None:
        """First reveal: draw player stats and set the 4-3-3 kickoff formation."""
        for t in range(N_TEAMS):
            for i in range(N_PLAYERS):
                for s in range(N_STATS):
                    seed = _rng(seed)
                    stat = 10 + _smod(seed, 90)
                    m["playerStats"][t][i][s] = abs(stat)
                if i == 0:
                    x = GOALKEEPER_X if t == 0 else FIELD_W - GOALKEEPER_X
                    y = FIELD_H // 2
                elif i <= 4:
                    x = FIELD_W // 5
                    y = (FIELD_H * i) // 5
                elif i <= 7:
                    x = (FIELD_W * 2) // 5
                    y = (FIELD_H * (2 * (i - 5) + 3)) // 10
                else:
                    x = (FIELD_W * 3) // 5
                    y = (FIELD_H * (i - 7)) // 4
                m["teams"][t]["playerPositions"][i] = [
                    x if t == 0 else FIELD_W - x, y
                ]
        # implicit kickoff: team 0's goalkeeper holds the ball
        m["hasBallTeamIdx"] = 0
        m["hasBallPlayerIdx"] = 0

    def _move_players(self, m: Dict, moves: List[Dict]) -> None:
        """Phase 1: apply clamped deltas scaled by each player's speed stat."""
        for i in range(N_TEAMS):
            for j in range(N_PLAYERS):
                if j == 0:
                    continue  # goalkeeper never leaves the goal line
                pos = m["teams"][i]["playerPositions"][j]
                dx = _clamp(int(moves[i]["deltaPlayerPositions"][j][0]),
                            -DELTA_X_RANGE, DELTA_X_RANGE)
                dy = _clamp(int(moves[i]["deltaPlayerPositions"][j][1]),
                            -DELTA_Y_RANGE, DELTA_Y_RANGE)
                speed = m["playerStats"][i][j][1]
                pos[0] = _clamp(pos[0] + dx * speed, 0, FIELD_W)
                pos[1] = _clamp(pos[1] + dy * speed, 0, FIELD_H)

    def _resolve_ball(self, m: Dict, moves: List[Dict], seed: int) -> int:
        """Phases 2-3: press, then pass, then shot - same order as the contract."""
        holder_team = m["hasBallTeamIdx"]
        holder_player = m["hasBallPlayerIdx"]

        intercepted, seed = self._resolve_press(m, seed)

        pass_target = (int(moves[holder_team]["commands"][0]) & 0xFF) % N_PLAYERS
        if not intercepted and holder_player != pass_target:
            intercepted, seed = self._resolve_pass(
                m, holder_team, holder_player, pass_target, seed
            )

        if not intercepted and int(moves[holder_team]["commands"][1]) != 0:
            self._resolve_shot(m, seed)

        return seed

    def _resolve_press(self, m: Dict, seed: int):
        """Opponents within press range of the holder each get a steal roll."""
        holder_team = m["hasBallTeamIdx"]
        holder_player = m["hasBallPlayerIdx"]
        bx, by = m["teams"][holder_team]["playerPositions"][holder_player]

        for j in range(N_PLAYERS):
            ox, oy = m["teams"][1 - holder_team]["playerPositions"][j]
            if (ox - bx) ** 2 + (oy - by) ** 2 >= INTERCEPTION_DISTANCE_SQUARED:
                continue
            holder_skill = m["playerStats"][holder_team][holder_player][0]
            press_skill = m["playerStats"][1 - holder_team][j][0]
            if holder_skill + press_skill <= 0:
                continue
            seed = _rng(seed)
            if _smod(seed, holder_skill + press_skill) < press_skill:
                m["hasBallTeamIdx"] = 1 - holder_team
                m["hasBallPlayerIdx"] = j
                m["lastEvents"].append({
                    "kind": "interception",
                    "phase": "press",
                    "fromTeam": holder_team,
                    "fromPlayer": holder_player,
                    "toTeam": 1 - holder_team,
                    "toPlayer": j,
                    "x": ox,
                    "y": oy,
                })
                return True, seed
        return False, seed

    def _resolve_pass(self, m: Dict, holder_team: int, holder_player: int,
                      target: int, seed: int):
        """Ball travels N_BALL_STEPS to the target; interceptable each step."""
        bx, by = m["teams"][holder_team]["playerPositions"][holder_player]
        tx, ty = m["teams"][holder_team]["playerPositions"][target]
        dx = _sdiv(tx - bx, N_BALL_STEPS)
        dy = _sdiv(ty - by, N_BALL_STEPS)

        for _ in range(N_BALL_STEPS):
            bx += dx
            by += dy
            for j in range(N_PLAYERS):
                ox, oy = m["teams"][1 - holder_team]["playerPositions"][j]
                if (bx - ox) ** 2 + (by - oy) ** 2 < INTERCEPTION_DISTANCE_SQUARED:
                    skill0 = m["playerStats"][holder_team][holder_player][0]
                    skill1 = m["playerStats"][1 - holder_team][j][0]
                    if skill0 + skill1 > 0:
                        seed = _rng(seed)
                        intercepted = _smod(seed, skill0 + skill1) < skill1
                        if intercepted:
                            m["hasBallTeamIdx"] = 1 - holder_team
                            m["hasBallPlayerIdx"] = j
                            m["lastEvents"].append({
                                "kind": "interception",
                                "phase": "pass",
                                "fromTeam": holder_team,
                                "fromPlayer": holder_player,
                                "toTeam": 1 - holder_team,
                                "toPlayer": j,
                                "x": ox,
                                "y": oy,
                            })
                            return True, seed
                    break  # only the first in-range opponent gets a roll

        m["hasBallPlayerIdx"] = target
        m["lastEvents"].append({
            "kind": "pass",
            "teamIdx": holder_team,
            "fromPlayer": holder_player,
            "toPlayer": target,
            "x": tx,
            "y": ty,
        })
        return False, seed

    def _resolve_shot(self, m: Dict, seed: int) -> None:
        """Ball travels N_BALL_STEPS at the opposing goal; may be blocked or scored."""
        shooter_team = m["hasBallTeamIdx"]
        shooter_player = m["hasBallPlayerIdx"]
        start_x, start_y = m["teams"][shooter_team]["playerPositions"][shooter_player]
        bx, by = start_x, start_y

        in_range = bx > FIELD_W // 2 if shooter_team == 0 else bx < FIELD_W // 2
        goal_x = FIELD_W if shooter_team == 0 else 0
        dx = _sdiv(goal_x - bx, N_BALL_STEPS)
        dy = _sdiv(FIELD_H // 2 - by, N_BALL_STEPS)

        intercepted = False
        interceptor_idx = None
        interceptor_pos = None
        for _ in range(N_BALL_STEPS):
            bx += dx
            by += dy
            for j in range(N_PLAYERS):
                ox, oy = m["teams"][1 - shooter_team]["playerPositions"][j]
                if (bx - ox) ** 2 + (by - oy) ** 2 < INTERCEPTION_DISTANCE_SQUARED:
                    skill0 = m["playerStats"][shooter_team][shooter_player][0]
                    skill1 = m["playerStats"][1 - shooter_team][j][0]
                    if skill0 + skill1 > 0:
                        seed = _rng(seed)
                        if _smod(seed, skill0 + skill1) < skill1:
                            intercepted = True
                            interceptor_idx = j
                            interceptor_pos = (ox, oy)
                            m["hasBallTeamIdx"] = 1 - shooter_team
                            m["hasBallPlayerIdx"] = j
                    break  # only the first in-range opponent gets a roll
            if intercepted:
                break

        is_goal = False
        if not intercepted and in_range:
            shooter_skill = m["playerStats"][shooter_team][shooter_player][0]
            gk_skill = m["playerStats"][1 - shooter_team][0][0]
            if shooter_skill + gk_skill > 0:
                seed = _rng(seed)
                is_goal = _smod(seed, shooter_skill + gk_skill) < shooter_skill

        if intercepted:
            m["lastEvents"].append({
                "kind": "interception",
                "phase": "shot",
                "fromTeam": shooter_team,
                "fromPlayer": shooter_player,
                "toTeam": 1 - shooter_team,
                "toPlayer": interceptor_idx,
                "x": interceptor_pos[0],
                "y": interceptor_pos[1],
            })
            return
        m["lastEvents"].append({
            "kind": "shot",
            "teamIdx": shooter_team,
            "playerIdx": shooter_player,
            "x": start_x,
            "y": start_y,
            "inRange": in_range,
            "goal": is_goal,
        })
        if is_goal:
            m["score"][shooter_team] += 1
        # goal or not, the ball ends up with the opposing goalkeeper
        m["hasBallTeamIdx"] = 1 - shooter_team
        m["hasBallPlayerIdx"] = 0


def _random_move(state_idx: int) -> Dict:
    """A random move - handy for smoke tests."""
    return {
        "stateIdx": state_idx,
        "deltaPlayerPositions": [
            [random.randint(-DELTA_X_RANGE, DELTA_X_RANGE),
             random.randint(-DELTA_Y_RANGE, DELTA_Y_RANGE)]
            for _ in range(N_PLAYERS)
        ],
        "commands": [random.randint(0, N_PLAYERS - 1), random.randint(0, 1)],
        "seedPart": str(random.getrandbits(128)),
    }


if __name__ == "__main__":
    sim = DrakarysSim()
    idx = sim.new_match()
    for _ in range(N_ROUNDS):
        md, st = sim.get_match_data(idx)
        sim.reveal(idx, [_random_move(md["stateIdx"]), _random_move(md["stateIdx"])])
    md, st = sim.get_match_data(idx)
    print(f"match {idx} finished: score {st['score']}, state_idx {md['stateIdx']}")
