"""GridWorld MDP with Exact Bellman Value Iteration, Off-Policy Q-Learning, and On-Policy SARSA."""

from __future__ import annotations

import random

State = tuple[int, int]
ACTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # Up, Down, Left, Right


class GridWorldMDP:
    def __init__(self, rows: int = 4, cols: int = 4, goal: State = (3, 3), trap: State = (1, 1)) -> None:
        self.rows = rows
        self.cols = cols
        self.goal = goal
        self.trap = trap

    def is_terminal(self, state: State) -> bool:
        return state == self.goal or state == self.trap

    def step(self, state: State, action: int) -> tuple[State, float, bool]:
        if self.is_terminal(state):
            return state, 0.0, True
        dr, dc = ACTIONS[action]
        nr = max(0, min(self.rows - 1, state[0] + dr))
        nc = max(0, min(self.cols - 1, state[1] + dc))
        nxt = (nr, nc)
        if nxt == self.goal:
            return nxt, 10.0, True
        if nxt == self.trap:
            return nxt, -10.0, True
        return nxt, -0.1, False


def value_iteration(env: GridWorldMDP, gamma: float = 0.95, tol: float = 1e-6) -> dict[State, float]:
    """Exact dynamic programming solving the Bellman Optimality Equation."""
    v: dict[State, float] = {(r, c): 0.0 for r in range(env.rows) for c in range(env.cols)}
    while True:
        delta = 0.0
        for r in range(env.rows):
            for c in range(env.cols):
                s = (r, c)
                if env.is_terminal(s):
                    continue
                best = max(
                    env.step(s, a)[1] + gamma * v[env.step(s, a)[0]] for a in range(len(ACTIONS))
                )
                delta = max(delta, abs(best - v[s]))
                v[s] = best
        if delta < tol:
            break
    return v


def q_learning(
    env: GridWorldMDP,
    episodes: int = 300,
    alpha: float = 0.2,
    gamma: float = 0.95,
    epsilon: float = 0.15,
    seed: int = 42,
) -> dict[State, list[float]]:
    rng = random.Random(seed)
    q: dict[State, list[float]] = {(r, c): [0.0] * 4 for r in range(env.rows) for c in range(env.cols)}

    for _ in range(episodes):
        s: State = (0, 0)
        for _ in range(50):
            if env.is_terminal(s):
                break
            a = rng.randrange(4) if rng.random() < epsilon else max(range(4), key=lambda k: q[s][k])
            nxt, reward, done = env.step(s, a)
            target = reward + (0.0 if done else gamma * max(q[nxt]))
            q[s][a] += alpha * (target - q[s][a])
            s = nxt
    return q


def sarsa(
    env: GridWorldMDP,
    episodes: int = 300,
    alpha: float = 0.2,
    gamma: float = 0.95,
    epsilon: float = 0.15,
    seed: int = 42,
) -> dict[State, list[float]]:
    rng = random.Random(seed)
    q: dict[State, list[float]] = {(r, c): [0.0] * 4 for r in range(env.rows) for c in range(env.cols)}

    def pick(st: State) -> int:
        return rng.randrange(4) if rng.random() < epsilon else max(range(4), key=lambda k: q[st][k])

    for _ in range(episodes):
        s: State = (0, 0)
        a = pick(s)
        for _ in range(50):
            if env.is_terminal(s):
                break
            nxt, reward, done = env.step(s, a)
            a_next = pick(nxt)
            target = reward + (0.0 if done else gamma * q[nxt][a_next])
            q[s][a] += alpha * (target - q[s][a])
            s, a = nxt, a_next
    return q
