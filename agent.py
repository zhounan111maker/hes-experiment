"""HES 参考实现 —— 表格式 Q-learning 代理（纯标准库，零依赖）。"""

from __future__ import annotations

import random

from environment import N_ACTIONS, N_STATES, START, Env


def greedy_action(q: list[list[float]], s: int) -> int:
    """argmax；平局取第一个（确定性平局规则，保证策略可比）。"""
    best_a, best_v = 0, q[s][0]
    for a in range(1, N_ACTIONS):
        if q[s][a] > best_v:
            best_a, best_v = a, q[s][a]
    return best_a


def policy(q: list[list[float]]) -> tuple[int, ...]:
    """终态（策略）表示：逐状态的贪心动作。"""
    return tuple(greedy_action(q, s) for s in range(N_STATES))


def train(
    env: Env,
    seed: int,
    episodes: int,
    alpha: float = 0.2,
    gamma: float = 0.9,
    eps_schedule: list[float] | None = None,
    max_steps_per_episode: int = 60,
) -> list[list[float]]:
    """训练并返回 Q 表。

    eps_schedule：逐回合 epsilon 序列（条件 A 的长历史退火）；
    None：epsilon = 0.05 恒定（条件 B 的短历史）。
    max_steps_per_episode：单回合步数上限（有界视界，防止目标缺失时无限游荡）。
    """
    rng = random.Random(seed)
    q: list[list[float]] = [[0.0] * N_ACTIONS for _ in range(N_STATES)]
    for ep in range(episodes):
        eps = eps_schedule[ep] if eps_schedule is not None else 0.05
        s = START
        for _ in range(max_steps_per_episode):
            a = rng.randrange(N_ACTIONS) if rng.random() < eps else greedy_action(q, s)
            ns, r, done = env.step(s, a)
            best_next = max(q[ns])
            q[s][a] += alpha * (r + gamma * best_next - q[s][a])
            s = ns
            if done:
                break
    return q


def greedy_reaches(env: Env, q: list[list[float]], start: int = START, max_steps: int = 30) -> bool:
    """贪心策略是否在 max_steps 内从 start 到达 goal。"""
    s = start
    for _ in range(max_steps):
        if s == env.goal:
            return True
        s, _, done = env.step(s, greedy_action(q, s))
        if done:
            return True
    return s == env.goal


def episodes_until_reach(
    env: Env,
    q0: list[list[float]],
    seed: int,
    eps: float = 0.2,
    alpha: float = 0.2,
    gamma: float = 0.9,
    max_episodes: int = 200,
) -> int:
    """从已有 Q 继续学习（不重置），返回贪心策略首次可达新目标的回合数。

    达到上限仍未成功则返回 max_episodes（作为截断值参与比较）。
    """
    rng = random.Random(seed)
    q = [row[:] for row in q0]
    for ep in range(max_episodes):
        s = START
        for _ in range(60):  # 单回合步数上限（有界视界）
            a = rng.randrange(N_ACTIONS) if rng.random() < eps else greedy_action(q, s)
            ns, r, done = env.step(s, a)
            best_next = max(q[ns])
            q[s][a] += alpha * (r + gamma * best_next - q[s][a])
            s = ns
            if done:
                break
        if greedy_reaches(env, q):
            return ep + 1
    return max_episodes


def mean_greedy_return(
    env: Env,
    q: list[list[float]],
    seed: int,
    episodes: int = 50,
    max_steps: int = 60,
) -> float:
    """贪心策略在 episodes 个回合上的平均回报（扰动鲁棒性测量）。

    单回合步数上限 max_steps：防止贪心策略在障碍前反复撞墙导致无限循环；
    被卡住的回合将累计 -0.1 × max_steps 的回报（有界视界，诚实反映"卡死"）。
    """
    rng = random.Random(seed)
    total = 0.0
    for _ in range(episodes):
        s = START
        for _ in range(max_steps):
            s, r, done = env.step(s, greedy_action(q, s))
            total += r
            if done:
                break
    return total / episodes
