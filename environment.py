"""HES 参考实现 —— 环境：5x5 网格世界（纯标准库，零依赖）。

- 状态：0..24，row-major；(0,0)=0，(4,4)=24。
- 动作：0=上, 1=下, 2=左, 3=右。
- 奖励：每步 -0.1，到达 goal 得 +1.0 并终止。
- blocked：被占用的格子（不可进入，动作原地保留）。
"""

from __future__ import annotations

from dataclasses import dataclass

SIZE = 5
N_STATES = SIZE * SIZE
START = 0
GOAL = 24
N_ACTIONS = 4
MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # 上 下 左 右


def to_rc(state: int) -> tuple[int, int]:
    return divmod(state, SIZE)


def to_state(r: int, c: int) -> int:
    return r * SIZE + c


@dataclass(frozen=True)
class Env:
    goal: int = GOAL
    blocked: frozenset[int] = frozenset()

    def step(self, s: int, a: int) -> tuple[int, float, bool]:
        """返回 (next_state, reward, done)。"""
        r, c = to_rc(s)
        dr, dc = MOVES[a]
        nr, nc = r + dr, c + dc
        ns = to_state(nr, nc) if (0 <= nr < SIZE and 0 <= nc < SIZE) else s
        if ns in self.blocked:
            ns = s
        if ns == self.goal:
            return ns, 1.0, True
        return ns, -0.1, False
