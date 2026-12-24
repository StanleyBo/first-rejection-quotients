from __future__ import annotations

from dataclasses import dataclass
import random

State = tuple[int, int, int, int]
Action = tuple[int, int]
ACTIONS: tuple[Action, ...] = tuple((ax, ay) for ax in (-1, 0, 1) for ay in (-1, 0, 1))


@dataclass
class Racetrack:
    width: int
    height: int
    driveable: set[tuple[int, int]]
    centerline: list[int]
    vmax: int
    p_fail: float

    @property
    def start(self) -> State:
        return 0, self.centerline[0], 0, 0

    def goal(self, state: State) -> bool:
        return state[0] >= self.width - 1 and (state[0], state[1]) in self.driveable

    def transitions(self, state: State, action: Action, p_fail: float | None = None) -> list[tuple[float, State, float]]:
        probability = self.p_fail if p_fail is None else p_fail
        success = self._step(state, action)
        failure = self._step(state, (0, 0))
        if success == failure or probability <= 0:
            return [(1.0, success[0], success[1])]
        return [(1.0 - probability, success[0], success[1]), (probability, failure[0], failure[1])]

    def _step(self, state: State, action: Action) -> tuple[State, float]:
        x, y, vx, vy = state
        nvx = max(-self.vmax, min(self.vmax, vx + action[0]))
        nvy = max(-self.vmax, min(self.vmax, vy + action[1]))
        nx, ny = x + nvx, y + nvy
        # Check every crossed cell; endpoint-only checks let fast cars jump walls.
        intervals = max(1, abs(nvx), abs(nvy))
        for i in range(1, intervals + 1):
            px = round(x + nvx * i / intervals)
            py = round(y + nvy * i / intervals)
            if px >= self.width and abs(py - self.centerline[-1]) <= 2:
                return (self.width - 1, self.centerline[-1], nvx, nvy), 1.0
            if (px, py) not in self.driveable:
                return (x, y, 0, 0), 4.0
        return (nx, ny, nvx, nvy), 1.0

    def sample(self, state: State, action: Action, rng: random.Random, p_fail: float | None = None) -> tuple[State, float]:
        outcomes = self.transitions(state, action, p_fail)
        draw = rng.random()
        cumulative = 0.0
        for probability, nxt, cost in outcomes:
            cumulative += probability
            if draw <= cumulative:
                return nxt, cost
        return outcomes[-1][1], outcomes[-1][2]

    def default_action(self, state: State) -> Action:
        x, y, vx, vy = state
        ahead = min(self.width - 1, x + max(2, abs(vx) + 1))
        target_y = self.centerline[ahead]
        ax = 1 if vx < 1 else (-1 if vx > 1 else 0)
        desired_vy = max(-1, min(1, target_y - y))
        ay = max(-1, min(1, desired_vy - vy))
        return ax, ay


def generate_racetrack(rng: random.Random, width: int = 28, height: int = 21, difficulty: str = "id") -> Racetrack:
    center = height // 2
    centerline = []
    for x in range(width):
        period = 2 if difficulty in ("ood", "ood2") else 3
        turns = (-4, -3, -2, -1, 0, 1, 2, 3, 4) if difficulty == "ood2" else (
            (-3, -2, -1, 0, 1, 2, 3) if difficulty == "ood" else (-2, -1, 0, 1, 2)
        )
        if x and x % period == 0:
            center += rng.choice(turns)
            center = max(3, min(height - 4, center))
        centerline.append(center)
    driveable = set()
    for x, cy in enumerate(centerline):
        half_width = rng.choice((1, 1, 1, 2)) if difficulty == "ood2" else (
            rng.choice((1, 1, 2)) if difficulty == "ood" else rng.choice((1, 2, 2))
        )
        for y in range(cy - half_width, cy + half_width + 1):
            driveable.add((x, y))
    vmax = rng.choice((5, 6)) if difficulty == "ood2" else (rng.choice((4, 5)) if difficulty == "ood" else rng.choice((3, 4)))
    p_fail = rng.uniform(0.35, 0.5) if difficulty == "ood2" else (rng.uniform(0.25, 0.45) if difficulty == "ood" else rng.uniform(0.0, 0.3))
    return Racetrack(width, height, driveable, centerline, vmax, p_fail)
