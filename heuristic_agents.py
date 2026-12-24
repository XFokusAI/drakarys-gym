#!/usr/bin/env python3
"""
Tactical / Utility-AI heuristic agents for Drakarys GAME_0.

All agents are team-symmetric (reading ``state["player_team"]`` when present,
falling back to ``self.player_team``), use exact speed-scaled movement deltas,
and expose ``get_action(state)`` compatible with ``DrakarysEnv`` and
``train_agent.evaluate_agent``.

Run directly for a balanced 50/50 (team 0 / team 1) round-robin tournament:
    python3 heuristic_agents.py --episodes 40 --dqn-model dqn_model.pt
"""

import argparse
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from sim_engine import (
    DELTA_X_RANGE,
    DELTA_Y_RANGE,
    FIELD_H,
    FIELD_W,
    INTERCEPTION_DISTANCE_SQUARED,
    N_BALL_STEPS,
    N_PLAYERS,
    N_ROUNDS,
    DrakarysSim,
)


def _clamp(v: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, v))


def _sdiv(a: int, b: int) -> int:
    q = abs(a) // abs(b)
    return -q if (a < 0) != (b < 0) else q


def _dist2(a: Sequence[int], b: Sequence[int]) -> int:
    return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2


def _delta_toward(
    pos: Sequence[int], target: Sequence[int], speed: int
) -> Tuple[List[int], List[int]]:
    """Return (delta, predicted_pos) moving as close as possible to target."""
    sp = max(1, int(speed))
    dx = _clamp(round((target[0] - pos[0]) / sp), -DELTA_X_RANGE, DELTA_X_RANGE)
    dy = _clamp(round((target[1] - pos[1]) / sp), -DELTA_Y_RANGE, DELTA_Y_RANGE)
    nx = _clamp(pos[0] + dx * sp, 0, FIELD_W)
    ny = _clamp(pos[1] + dy * sp, 0, FIELD_H)
    return [dx, dy], [nx, ny]


def _delta_away(
    pos: Sequence[int], threats: Sequence[Sequence[int]], speed: int, pref_x: int
) -> Tuple[List[int], List[int]]:
    """Pick the (dx, dy) maximizing clearance from threats while staying near pref_x."""
    sp = max(1, int(speed))
    best_score = -1e18
    best_d = [0, 0]
    best_p = [pos[0], pos[1]]
    for dx in (-DELTA_X_RANGE, -2, 0, 2, DELTA_X_RANGE):
        nx = _clamp(pos[0] + dx * sp, 10, FIELD_W - 10)
        for dy in (-DELTA_Y_RANGE, -2, 0, 2, DELTA_Y_RANGE):
            ny = _clamp(pos[1] + dy * sp, 10, FIELD_H - 10)
            min_d2 = min((_dist2((nx, ny), t) for t in threats), default=10**9)
            score = min(min_d2, 250**2) - 0.05 * abs(nx - pref_x)
            if score > best_score:
                best_score = score
                best_d = [dx, dy]
                best_p = [nx, ny]
    return best_d, best_p


def _ball_waypoints(start: Sequence[int], end: Sequence[int]) -> List[Tuple[int, int]]:
    """Exact N_BALL_STEPS discrete waypoints checked by sim_engine."""
    dx = _sdiv(end[0] - start[0], N_BALL_STEPS)
    dy = _sdiv(end[1] - start[1], N_BALL_STEPS)
    bx, by = int(start[0]), int(start[1])
    pts = []
    for _ in range(N_BALL_STEPS):
        bx += dx
        by += dy
        pts.append((bx, by))
    return pts


def _lane_risk(
    start: Sequence[int],
    end: Sequence[int],
    opp_positions: Sequence[Sequence[int]],
    opp_skills: Sequence[int],
    my_skill: int,
    margin_sq: int = 900,
) -> float:
    """Estimate interception risk along the 3 discrete ball steps."""
    risk = 0.0
    for wx, wy in _ball_waypoints(start, end):
        for j, (ox, oy) in enumerate(opp_positions):
            d2 = (wx - ox) ** 2 + (wy - oy) ** 2
            if d2 < INTERCEPTION_DISTANCE_SQUARED:
                risk += opp_skills[j] / max(1, my_skill + opp_skills[j])
            elif d2 < margin_sq:
                proximity = 1.0 - math.sqrt(d2) / math.sqrt(margin_sq)
                risk += 0.35 * proximity * (opp_skills[j] / max(1, my_skill + opp_skills[j]))
    return risk


def _in_shooting_range(x: int, team: int) -> bool:
    return x > FIELD_W // 2 if team == 0 else x < FIELD_W // 2


def _goal_pos(team: int) -> Tuple[int, int]:
    return (FIELD_W if team == 0 else 0, FIELD_H // 2)


class BaseHeuristicAgent:
    """Shared team-aware helpers for Drakarys heuristic agents."""

    name = "BaseHeuristic"

    def __init__(self, player_team: int = 0):
        self.player_team = player_team

    def _team(self, state: Dict) -> int:
        return int(state.get("player_team", self.player_team))

    def _unpack(self, state: Dict):
        t = self._team(state)
        o = 1 - t
        my_pos = [list(p) for p in state["player_positions"][t]]
        opp_pos = [list(p) for p in state["player_positions"][o]]
        stats = state.get("player_stats")
        if stats is None:
            my_skill = [50] * N_PLAYERS
            my_speed = [50] * N_PLAYERS
            opp_skill = [50] * N_PLAYERS
            opp_speed = [50] * N_PLAYERS
        else:
            my_skill = [int(p[0]) for p in stats[t]]
            my_speed = [int(p[1]) for p in stats[t]]
            opp_skill = [int(p[0]) for p in stats[o]]
            opp_speed = [int(p[1]) for p in stats[o]]
        bh_team, bh_player = int(state["ball_holder"][0]), int(state["ball_holder"][1])
        my_score, opp_score = int(state["score"][t]), int(state["score"][o])
        round_idx = int(state["state_idx"][0])
        return (
            t,
            o,
            my_pos,
            opp_pos,
            my_skill,
            my_speed,
            opp_skill,
            opp_speed,
            bh_team,
            bh_player,
            my_score,
            opp_score,
            round_idx,
        )

    def _attack_x(self, team: int, depth: int) -> int:
        """Convert team-relative x (0=own goal, 1024=opp goal) to field x."""
        return depth if team == 0 else FIELD_W - depth

    def get_action(self, state: Dict) -> Dict:
        raise NotImplementedError


class SniperAgent(BaseHeuristicAgent):
    """One-touch star-striker: feeds the highest-skill forward in shooting
    range and shoots on the same turn; presses holder + star on defense."""

    name = "Sniper"

    def get_action(self, state: Dict) -> Dict:
        (
            t, o, my_pos, opp_pos, my_skill, my_speed, opp_skill, _opp_speed,
            bh_team, bh_player, _my_score, _opp_score, _round_idx,
        ) = self._unpack(state)

        deltas = [[0, 0] for _ in range(N_PLAYERS)]
        pred_pos = [list(p) for p in my_pos]

        # Rank outfield players by skill (highest skill = primary sniper)
        by_skill = sorted(range(1, N_PLAYERS), key=lambda i: my_skill[i], reverse=True)
        star = by_skill[0]
        backup = by_skill[1]

        # Place star & backup cleanly inside attacking half, spread in y
        star_target = [self._attack_x(t, 640), FIELD_H // 3]
        backup_target = [self._attack_x(t, 640), (2 * FIELD_H) // 3]
        deltas[star], pred_pos[star] = _delta_toward(my_pos[star], star_target, my_speed[star])
        deltas[backup], pred_pos[backup] = _delta_toward(my_pos[backup], backup_target, my_speed[backup])

        # Remaining outfield players press the ball / opponent's top forwards
        opp_by_skill = sorted(range(1, N_PLAYERS), key=lambda i: opp_skill[i], reverse=True)
        ball_xy = opp_pos[bh_player] if bh_team == o else my_pos[bh_player]
        others = [i for i in by_skill[2:]]
        for k, idx in enumerate(others):
            if k < 3:
                tgt = ball_xy
            else:
                tgt = opp_pos[opp_by_skill[(k - 3) % len(opp_by_skill)]]
            deltas[idx], pred_pos[idx] = _delta_toward(my_pos[idx], tgt, my_speed[idx])

        if bh_team != t:
            return {"player_deltas": deltas, "pass_target": 0, "shoot": 0}

        # Offense: pick best in-range shooter (star first) for one-touch pass + shoot
        goal = _goal_pos(t)
        holder_pos = pred_pos[bh_player]
        best_target = bh_player
        best_ev = -1e9
        for cand in range(1, N_PLAYERS):
            if not _in_shooting_range(pred_pos[cand][0], t):
                continue
            p_risk = (
                0.0
                if cand == bh_player
                else _lane_risk(holder_pos, pred_pos[cand], opp_pos, opp_skill, my_skill[bh_player])
            )
            s_risk = _lane_risk(pred_pos[cand], goal, opp_pos, opp_skill, my_skill[cand])
            goal_prob = my_skill[cand] / max(1, my_skill[cand] + opp_skill[0])
            ev = goal_prob * max(0.0, 1.0 - p_risk) * max(0.0, 1.0 - s_risk)
            if ev > best_ev:
                best_ev = ev
                best_target = cand

        shoot = 1 if _in_shooting_range(pred_pos[best_target][0], t) else 0
        return {"player_deltas": deltas, "pass_target": best_target, "shoot": shoot}


class TikiTakaAgent(BaseHeuristicAgent):
    """Possession & clock-management agent: protects leads late in the match
    by evading defenders instead of giving possession back to the opp GK."""

    name = "TikiTaka"

    def get_action(self, state: Dict) -> Dict:
        (
            t, o, my_pos, opp_pos, my_skill, my_speed, opp_skill, _opp_speed,
            bh_team, bh_player, my_score, opp_score, round_idx,
        ) = self._unpack(state)

        deltas = [[0, 0] for _ in range(N_PLAYERS)]
        pred_pos = [list(p) for p in my_pos]
        protect_lead = (my_score > opp_score) and (round_idx >= 13) and (round_idx < N_ROUNDS - 1)

        if bh_team == t:
            # Spread teammates into open passing triangles
            by_skill = sorted(range(1, N_PLAYERS), key=lambda i: my_skill[i], reverse=True)
            for rank, i in enumerate(by_skill):
                if i == bh_player:
                    pref = self._attack_x(t, 360 if protect_lead else 600)
                    deltas[i], pred_pos[i] = _delta_away(my_pos[i], opp_pos, my_speed[i], pref)
                elif rank < 4:
                    depth = 420 if protect_lead else 620
                    lane_y = int(FIELD_H * (rank + 1) / 5)
                    deltas[i], pred_pos[i] = _delta_toward(
                        my_pos[i], [self._attack_x(t, depth), lane_y], my_speed[i]
                    )
                else:
                    pref = self._attack_x(t, 320)
                    deltas[i], pred_pos[i] = _delta_away(my_pos[i], opp_pos, my_speed[i], pref)

            if protect_lead:
                # Hold ball with an open high-skill player; only pass if holder is pressured
                holder_pos = pred_pos[bh_player]
                pressured = min(_dist2(holder_pos, op) for op in opp_pos) < 900
                if not pressured and bh_player != 0:
                    return {"player_deltas": deltas, "pass_target": bh_player, "shoot": 0}
                safest = max(
                    range(1, N_PLAYERS),
                    key=lambda c: min(_dist2(pred_pos[c], op) for op in opp_pos)
                    - 5000.0 * _lane_risk(holder_pos, pred_pos[c], opp_pos, opp_skill, my_skill[bh_player]),
                )
                return {"player_deltas": deltas, "pass_target": safest, "shoot": 0}

            # Score every candidate receiver by expected goal value
            goal = _goal_pos(t)
            holder_pos = pred_pos[bh_player]
            best_target = bh_player
            best_ev = -1e9
            for cand in range(1, N_PLAYERS):
                if not _in_shooting_range(pred_pos[cand][0], t):
                    continue
                p_risk = (
                    0.0
                    if cand == bh_player
                    else _lane_risk(holder_pos, pred_pos[cand], opp_pos, opp_skill, my_skill[bh_player])
                )
                s_risk = _lane_risk(pred_pos[cand], goal, opp_pos, opp_skill, my_skill[cand])
                goal_prob = my_skill[cand] / max(1, my_skill[cand] + opp_skill[0])
                ev = goal_prob * max(0.0, 1.0 - p_risk) * max(0.0, 1.0 - s_risk)
                if ev > best_ev:
                    best_ev = ev
                    best_target = cand

            shoot = 1 if _in_shooting_range(pred_pos[best_target][0], t) else 0
            return {"player_deltas": deltas, "pass_target": best_target, "shoot": shoot}

        # Defense: press ball holder with 3 fastest/skilled players, mark top opp forwards
        ball_xy = opp_pos[bh_player]
        avail = sorted(
            range(1, N_PLAYERS),
            key=lambda i: _dist2(my_pos[i], ball_xy) / max(1, my_speed[i] ** 2),
        )
        for i in avail[:3]:
            deltas[i], _ = _delta_toward(my_pos[i], ball_xy, my_speed[i])
        opp_goal = _goal_pos(o)
        opp_stars = sorted(range(1, N_PLAYERS), key=lambda j: opp_skill[j], reverse=True)
        for k, i in enumerate(avail[3:]):
            star_j = opp_stars[k % len(opp_stars)]
            wps = _ball_waypoints(opp_pos[star_j], opp_goal)
            tgt = wps[k % len(wps)]
            deltas[i], _ = _delta_toward(my_pos[i], tgt, my_speed[i])
        return {"player_deltas": deltas, "pass_target": 0, "shoot": 0}


class GegenpressAgent(BaseHeuristicAgent):
    """High-press & waypoint-interception specialist: swarms the ball holder
    and camps on the exact 3-step pass/shot waypoints of opposing threats."""

    name = "Gegenpress"

    def get_action(self, state: Dict) -> Dict:
        (
            t, o, my_pos, opp_pos, my_skill, my_speed, opp_skill, _opp_speed,
            bh_team, bh_player, _my_score, _opp_score, _round_idx,
        ) = self._unpack(state)

        deltas = [[0, 0] for _ in range(N_PLAYERS)]
        pred_pos = [list(p) for p in my_pos]
        by_skill = sorted(range(1, N_PLAYERS), key=lambda i: my_skill[i], reverse=True)

        # Always keep 1 counter-attacking striker parked just past midfield
        striker = by_skill[0]
        deltas[striker], pred_pos[striker] = _delta_toward(
            my_pos[striker], [self._attack_x(t, 580), FIELD_H // 2], my_speed[striker]
        )

        # Remaining 9 outfield players build interception traps
        defenders = by_skill[1:]
        if bh_team == o:
            holder_xy = opp_pos[bh_player]
            own_goal = _goal_pos(o)
            opp_stars = sorted(range(1, N_PLAYERS), key=lambda j: opp_skill[j], reverse=True)

            # Build priority interception targets: holder (x3), pass waypoints to top stars, shot waypoints
            targets: List[Tuple[int, int]] = [
                (holder_xy[0], holder_xy[1]),
                (holder_xy[0], holder_xy[1]),
                (holder_xy[0], holder_xy[1]),
            ]
            for j in opp_stars[:2]:
                targets.extend(_ball_waypoints(holder_xy, opp_pos[j])[:2])
            for j in opp_stars[:2]:
                targets.extend(_ball_waypoints(opp_pos[j], own_goal)[:2])

            used = set()
            for tgt in targets:
                best_d = None
                best_dist = 1e18
                for d in defenders:
                    if d in used:
                        continue
                    _, p = _delta_toward(my_pos[d], tgt, my_speed[d])
                    dist = _dist2(p, tgt) - 2 * my_skill[d]
                    if dist < best_dist:
                        best_dist = dist
                        best_d = d
                if best_d is not None:
                    used.add(best_d)
                    deltas[best_d], pred_pos[best_d] = _delta_toward(
                        my_pos[best_d], tgt, my_speed[best_d]
                    )
            return {"player_deltas": deltas, "pass_target": 0, "shoot": 0}

        # On turnover: immediate direct pass + shoot to best open in-range attacker
        for rank, i in enumerate(defenders[:3]):
            y = int(FIELD_H * (rank + 1) / 4)
            deltas[i], pred_pos[i] = _delta_toward(
                my_pos[i], [self._attack_x(t, 600), y], my_speed[i]
            )
        for i in defenders[3:]:
            deltas[i], pred_pos[i] = _delta_away(
                my_pos[i], opp_pos, my_speed[i], self._attack_x(t, 520)
            )

        goal = _goal_pos(t)
        holder_pos = pred_pos[bh_player]
        best_target = striker
        best_ev = -1e9
        for cand in range(1, N_PLAYERS):
            if not _in_shooting_range(pred_pos[cand][0], t):
                continue
            p_risk = (
                0.0
                if cand == bh_player
                else _lane_risk(holder_pos, pred_pos[cand], opp_pos, opp_skill, my_skill[bh_player])
            )
            s_risk = _lane_risk(pred_pos[cand], goal, opp_pos, opp_skill, my_skill[cand])
            ev = (my_skill[cand] / max(1, my_skill[cand] + opp_skill[0])) * max(0.0, 1.0 - p_risk) * max(0.0, 1.0 - s_risk)
            if ev > best_ev:
                best_ev = ev
                best_target = cand

        shoot = 1 if _in_shooting_range(pred_pos[best_target][0], t) else 0
        return {"player_deltas": deltas, "pass_target": best_target, "shoot": shoot}


class BalancedTacticalAgent(BaseHeuristicAgent):
    """Adaptive utility-AI combining star-striker one-touch shots, lane-clear
    positioning, waypoint defense, and late-game lead protection."""

    name = "BalancedTactical"

    def get_action(self, state: Dict) -> Dict:
        (
            t, o, my_pos, opp_pos, my_skill, my_speed, opp_skill, _opp_speed,
            bh_team, bh_player, my_score, opp_score, round_idx,
        ) = self._unpack(state)

        deltas = [[0, 0] for _ in range(N_PLAYERS)]
        pred_pos = [list(p) for p in my_pos]
        by_skill = sorted(range(1, N_PLAYERS), key=lambda i: my_skill[i], reverse=True)
        lead = my_score - opp_score
        late_lead = lead >= 1 and round_idx >= 15 and round_idx < N_ROUNDS - 1

        if bh_team == t:
            # Top 2 skilled players move into open shooting positions inside opp half
            for k, i in enumerate(by_skill[:2]):
                pref_x = self._attack_x(t, 400 if late_lead else 620)
                if i == bh_player or late_lead:
                    deltas[i], pred_pos[i] = _delta_away(my_pos[i], opp_pos, my_speed[i], pref_x)
                else:
                    lane_y = FIELD_H // 3 if k == 0 else (2 * FIELD_H) // 3
                    deltas[i], pred_pos[i] = _delta_toward(my_pos[i], [pref_x, lane_y], my_speed[i])

            # Next 3 players create passing support / draw space
            for k, i in enumerate(by_skill[2:5]):
                pref_x = self._attack_x(t, 520)
                deltas[i], pred_pos[i] = _delta_away(my_pos[i], opp_pos, my_speed[i], pref_x)

            # Back 5 pre-position near opposing star forwards in case of turnover
            opp_stars = sorted(range(1, N_PLAYERS), key=lambda j: opp_skill[j], reverse=True)
            for k, i in enumerate(by_skill[5:]):
                tgt = opp_pos[opp_stars[k % len(opp_stars)]]
                deltas[i], pred_pos[i] = _delta_toward(my_pos[i], tgt, my_speed[i])

            if late_lead:
                holder_pos = pred_pos[bh_player]
                if bh_player != 0 and min(_dist2(holder_pos, op) for op in opp_pos) >= 625:
                    return {"player_deltas": deltas, "pass_target": bh_player, "shoot": 0}
                safest = max(
                    range(1, N_PLAYERS),
                    key=lambda c: min(_dist2(pred_pos[c], op) for op in opp_pos)
                    - 8000.0 * _lane_risk(holder_pos, pred_pos[c], opp_pos, opp_skill, my_skill[bh_player]),
                )
                return {"player_deltas": deltas, "pass_target": safest, "shoot": 0}

            goal = _goal_pos(t)
            holder_pos = pred_pos[bh_player]
            best_target = bh_player
            best_ev = -1e9
            for cand in range(1, N_PLAYERS):
                if not _in_shooting_range(pred_pos[cand][0], t):
                    continue
                p_risk = (
                    0.0
                    if cand == bh_player
                    else _lane_risk(holder_pos, pred_pos[cand], opp_pos, opp_skill, my_skill[bh_player])
                )
                s_risk = _lane_risk(pred_pos[cand], goal, opp_pos, opp_skill, my_skill[cand])
                goal_prob = my_skill[cand] / max(1, my_skill[cand] + opp_skill[0])
                ev = goal_prob * max(0.0, 1.0 - p_risk) * max(0.0, 1.0 - s_risk)
                if ev > best_ev:
                    best_ev = ev
                    best_target = cand

            shoot = 1 if _in_shooting_range(pred_pos[best_target][0], t) else 0
            return {"player_deltas": deltas, "pass_target": best_target, "shoot": shoot}

        # Defense: keep #1 striker ready for instant counter; others press + block lanes
        striker = by_skill[0]
        deltas[striker], _ = _delta_toward(
            my_pos[striker], [self._attack_x(t, 560), FIELD_H // 2], my_speed[striker]
        )
        holder_xy = opp_pos[bh_player]
        own_goal = _goal_pos(o)
        opp_stars = sorted(range(1, N_PLAYERS), key=lambda j: opp_skill[j], reverse=True)
        def_targets = [
            holder_xy,
            holder_xy,
            *_ball_waypoints(holder_xy, opp_pos[opp_stars[0]])[:2],
            *_ball_waypoints(opp_pos[opp_stars[0]], own_goal)[:2],
            opp_pos[opp_stars[0]],
            opp_pos[opp_stars[1]],
            opp_pos[opp_stars[2]],
        ]
        used = {striker}
        for tgt in def_targets:
            best_d = None
            best_cost = 1e18
            for d in range(1, N_PLAYERS):
                if d in used:
                    continue
                _, p = _delta_toward(my_pos[d], tgt, my_speed[d])
                cost = _dist2(p, tgt) - 2 * my_skill[d]
                if cost < best_cost:
                    best_cost = cost
                    best_d = d
            if best_d is not None:
                used.add(best_d)
                deltas[best_d], _ = _delta_toward(my_pos[best_d], tgt, my_speed[best_d])

        return {"player_deltas": deltas, "pass_target": 0, "shoot": 0}


HEURISTIC_AGENTS = {
    "sniper": SniperAgent,
    "tikitaka": TikiTakaAgent,
    "gegenpress": GegenpressAgent,
    "balanced": BalancedTacticalAgent,
}


def _action_to_move(state_idx: int, action: Dict, seed_val: int) -> Dict:
    return {
        "stateIdx": state_idx,
        "deltaPlayerPositions": [list(d) for d in action["player_deltas"]],
        "commands": [int(action["pass_target"]), int(action["shoot"])],
        "seedPart": str(seed_val),
    }


def play_match(agent0, agent1, seed: int) -> Tuple[int, int]:
    """Run one full DrakarysSim match between agent0 (team 0) and agent1 (team 1)."""
    sim = DrakarysSim()
    idx = sim.new_match(seed=seed)
    if hasattr(agent0, "player_team"):
        agent0.player_team = 0
    if hasattr(agent1, "player_team"):
        agent1.player_team = 1

    for step in range(N_ROUNDS):
        md, st = sim.get_match_data(idx)
        base_obs = {
            "player_positions": [[list(p) for p in tm["playerPositions"]] for tm in st["teams"]],
            "ball_holder": [st["hasBallTeamIdx"], st["hasBallPlayerIdx"]],
            "score": list(st["score"]),
            "state_idx": [md["stateIdx"]],
            "player_stats": [[list(p) for p in tm] for tm in md["playerStats"]],
        }
        if step == 0:
            zero = {"player_deltas": [[0, 0]] * N_PLAYERS, "pass_target": 0, "shoot": 0}
            a0, a1 = zero, zero
        else:
            obs0 = dict(base_obs, player_team=0)
            obs1 = dict(base_obs, player_team=1)
            a0 = agent0.get_action(obs0)
            a1 = agent1.get_action(obs1)
        m0 = _action_to_move(md["stateIdx"], a0, seed * 1009 + step * 2 + 1)
        m1 = _action_to_move(md["stateIdx"], a1, seed * 1009 + step * 2 + 2)
        sim.reveal(idx, [m0, m1])

    _, st = sim.get_match_data(idx)
    return int(st["score"][0]), int(st["score"][1])


def run_tournament(episodes_per_pair: int = 40, dqn_model: Optional[str] = None):
    """Balanced 50/50 (team 0 / team 1) round-robin tournament."""
    from train_agent import RandomAgent

    roster: List[Tuple[str, object]] = [
        ("Random", RandomAgent()),
        ("Sniper", SniperAgent()),
        ("TikiTaka", TikiTakaAgent()),
        ("Gegenpress", GegenpressAgent()),
        ("BalancedTactical", BalancedTacticalAgent()),
    ]
    if dqn_model and Path(dqn_model).exists():
        from dqn_agent import DQNAgent

        dqn = DQNAgent(device="cpu")
        dqn.load(dqn_model)
        dqn.exploration_rate = 0.0
        roster.append(("DQN", dqn))

    stats = {name: {"w": 0, "d": 0, "l": 0, "gf": 0, "ga": 0} for name, _ in roster}
    h2h: Dict[Tuple[str, str], List[int]] = {}

    half = max(1, episodes_per_pair // 2)
    for i in range(len(roster)):
        for j in range(i + 1, len(roster)):
            n1, a1 = roster[i]
            n2, a2 = roster[j]
            w1 = d12 = w2 = 0
            for g in range(half):
                # First half: a1 as team 0, a2 as team 1
                s0, s1 = play_match(a1, a2, seed=10000 + g * 2)
                stats[n1]["gf"] += s0
                stats[n1]["ga"] += s1
                stats[n2]["gf"] += s1
                stats[n2]["ga"] += s0
                if s0 > s1:
                    w1 += 1; stats[n1]["w"] += 1; stats[n2]["l"] += 1
                elif s1 > s0:
                    w2 += 1; stats[n2]["w"] += 1; stats[n1]["l"] += 1
                else:
                    d12 += 1; stats[n1]["d"] += 1; stats[n2]["d"] += 1

                # Second half: swapped sides (a2 as team 0, a1 as team 1)
                s0, s1 = play_match(a2, a1, seed=10000 + g * 2 + 1)
                stats[n2]["gf"] += s0
                stats[n2]["ga"] += s1
                stats[n1]["gf"] += s1
                stats[n1]["ga"] += s0
                if s0 > s1:
                    w2 += 1; stats[n2]["w"] += 1; stats[n1]["l"] += 1
                elif s1 > s0:
                    w1 += 1; stats[n1]["w"] += 1; stats[n2]["l"] += 1
                else:
                    d12 += 1; stats[n1]["d"] += 1; stats[n2]["d"] += 1
            h2h[(n1, n2)] = [w1, d12, w2]

    ranked = sorted(
        stats.items(),
        key=lambda kv: (kv[1]["w"] + 0.5 * kv[1]["d"], kv[1]["gf"] - kv[1]["ga"]),
        reverse=True,
    )
    print(f"\nRound-robin ({half * 2} games/pair, 50/50 team 0/1):")
    print(f"{'Agent':<18} {'W':>4} {'D':>4} {'L':>4} {'Win%':>7} {'GF':>5} {'GA':>5} {'GD':>6}")
    for name, s in ranked:
        tot = s["w"] + s["d"] + s["l"]
        wr = 100.0 * s["w"] / max(1, tot)
        gd = s["gf"] - s["ga"]
        print(f"{name:<18} {s['w']:>4} {s['d']:>4} {s['l']:>4} {wr:>6.1f}% {s['gf']:>5} {s['ga']:>5} {gd:>+6}")

    print("\nHead-to-head (W-D-L for left agent):")
    for (n1, n2), (w1, d12, w2) in h2h.items():
        print(f"  {n1:<16} vs {n2:<16}: {w1:>2}-{d12:>2}-{w2:>2}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Benchmark Drakarys heuristic agents")
    p.add_argument("--episodes", type=int, default=40, help="Games per pair (split 50/50 team 0/1)")
    p.add_argument("--dqn-model", type=str, default="dqn_model.pt", help="Optional DQN checkpoint path")
    args = p.parse_args()
    run_tournament(episodes_per_pair=args.episodes, dqn_model=args.dqn_model)
