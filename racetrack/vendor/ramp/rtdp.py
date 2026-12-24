from __future__ import annotations

from dataclasses import dataclass
import math
import random

from .racetrack import ACTIONS, Action, Racetrack, State


@dataclass
class RTDPOutput:
    values: dict[State, float]
    policy: dict[State, Action]
    visits: int
    trials: int


@dataclass
class WBRTDPOutput:
    lower: dict[State, float]
    upper: dict[State, float]
    policy: dict[State, Action]
    visits: int
    trials: int

    @property
    def values(self) -> dict[State, float]:
        return self.upper


def heuristic(track: Racetrack, state: State) -> float:
    return max(0.0, (track.width - 1 - state[0]) / max(1, track.vmax))


def q_value(track: Racetrack, values: dict[State, float], state: State, action: Action, p_fail: float | None = None) -> float:
    return sum(prob * (cost + values.get(nxt, heuristic(track, nxt))) for prob, nxt, cost in track.transitions(state, action, p_fail))


def best_action(track: Racetrack, values: dict[State, float], state: State, actions: tuple[Action, ...] = ACTIONS) -> tuple[Action, float]:
    scored = [(q_value(track, values, state, action), action) for action in actions]
    value, action = min(scored, key=lambda item: (item[0], item[1]))
    return action, value


def bounded_rtdp(track: Racetrack, effort: int, seed: int) -> RTDPOutput:
    rng = random.Random(seed)
    values: dict[State, float] = {}
    policy: dict[State, Action] = {}
    visits = trials = 0
    while visits < effort:
        state = track.start
        trials += 1
        for _ in range(150):
            if track.goal(state) or visits >= effort:
                break
            action, value = best_action(track, values, state)
            values[state] = value
            policy[state] = action
            visits += 1
            state, _ = track.sample(state, action, rng)
    # Refresh the greedy policy on every state whose value was updated.
    for state in list(values):
        policy[state] = best_action(track, values, state)[0]
    return RTDPOutput(values, policy, visits, trials)


def nominal_prefix(track: Racetrack, output: RTDPOutput, length: int) -> list[Action]:
    state = track.start
    prefix = []
    for _ in range(length):
        if track.goal(state):
            break
        action = output.policy.get(state, track.default_action(state))
        prefix.append(action)
        # Most likely transition under the snapshot model.
        state = max(track.transitions(state, action), key=lambda item: item[0])[1]
    return prefix


def bounded_wbrtdp(track: Racetrack, effort: int, seed: int, lower_offset: float = 0.0) -> WBRTDPOutput:
    """Bounded RTDP with lower/upper backups and gap-weighted sampling."""
    rng = random.Random(seed)
    lower: dict[State, float] = {}
    upper: dict[State, float] = {}
    policy: dict[State, Action] = {}

    def lo(state: State) -> float:
        return lower.get(state, heuristic(track, state) + lower_offset)

    def up(state: State) -> float:
        return upper.get(state, 500.0 if not track.goal(state) else 0.0)

    def q(table_fn, state: State, action: Action) -> float:
        return sum(prob * (cost + table_fn(nxt)) for prob, nxt, cost in track.transitions(state, action))

    visits = trials = 0
    while visits < effort:
        state = track.start
        trials += 1
        for _ in range(200):
            if track.goal(state) or visits >= effort:
                break
            best_lower, action = min((q(lo, state, a), a) for a in ACTIONS)
            best_upper = min(q(up, state, a) for a in ACTIONS)
            lower[state] = best_lower
            upper[state] = max(best_lower, best_upper)
            policy[state] = min(ACTIONS, key=lambda a: (q(up, state, a), a))
            visits += 1
            outcomes = track.transitions(state, action)
            weights = [prob * max(1e-9, up(nxt) - lo(nxt)) for prob, nxt, _ in outcomes]
            draw = rng.random() * sum(weights)
            cumulative = 0.0
            state = outcomes[-1][1]
            for weight, (_, nxt, _) in zip(weights, outcomes):
                cumulative += weight
                if draw <= cumulative:
                    state = nxt
                    break
    for state in set(lower) | set(upper):
        policy[state] = min(ACTIONS, key=lambda a: (q(up, state, a), a))
    return WBRTDPOutput(lower, upper, policy, visits, trials)
