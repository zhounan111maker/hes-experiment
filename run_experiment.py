"""HES 参考实现 —— 主实验入口（纯标准库，零依赖）。

用法：
    python3 run_experiment.py --selftest   # 健全性自检（环境与学习器）
    python3 run_experiment.py              # 主实验（输出汇总 + results/metrics.json）

复现性：全部随机性由固定种子控制；两次运行应逐位一致。

终态等价的定义（v0.2，绩效等价）：
    两个代理的贪心策略均达到最优解（最短曼哈顿路径，回报 = 1.0 + (-0.1)*(L*-1)）。
    策略表在平局状态上的分歧数（policy_diff_states）作为透明性指标单独报告，
    不参与等价判定——开放网格中多个状态存在多个最优动作，逐状态策略一致是过强条件。
"""

from __future__ import annotations

import json
import os
import random
import statistics
import sys

from agent import episodes_until_reach, mean_greedy_return, policy, train
from environment import N_ACTIONS, N_STATES, GOAL, START, to_rc, Env

# ---- 参数（占位值；正式实验按你的原始 HES 设计替换） ----
SEEDS = 24
TRAIN_EPISODES = 300
ALPHA = 0.2
GAMMA = 0.9
RELEARN_MAX = 200
RELEARN_EPS = 0.2
EVAL_EPISODES = 50
BOOTSTRAP_N = 1000
BOOTSTRAP_SEED = 42
NEW_GOAL = 12            # 重学习阶段的新目标：(2,2)
BLOCKED_CELL = frozenset({2})  # 扰动：堵住 (0,2)
STEP_REWARD = -0.1
GOAL_REWARD = 1.0


def optimal_return() -> float:
    """最优回报：沿最短曼哈顿路径到达目标。进入目标那一步 +1，其余 L*-1 步 -0.1。"""
    rs, cs = to_rc(START)
    rg, cg = to_rc(GOAL)
    manhattan = abs(rs - rg) + abs(cs - cg)
    return GOAL_REWARD + STEP_REWARD * (manhattan - 1)  # 5x5 下 = 0.3


def eps_schedule_long(
    episodes: int,
    eps_start: float = 0.5,
    eps_end: float = 0.05,
    anneal_until: int = 250,
) -> list[float]:
    """条件 A（长历史）：高探索 → 线性退火到低探索。"""
    out: list[float] = []
    for ep in range(episodes):
        if ep >= anneal_until:
            out.append(eps_end)
        else:
            t = ep / anneal_until
            out.append(eps_start + (eps_end - eps_start) * t)
    return out


def bootstrap_ci(
    diffs: list[float],
    n: int = BOOTSTRAP_N,
    alpha: float = 0.05,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float | None, float | None]:
    """配对差值的 Bootstrap 95% CI（百分位法，固定种子）。"""
    if not diffs:
        return None, None
    rng = random.Random(seed)
    m = len(diffs)
    means: list[float] = []
    for _ in range(n):
        total = 0.0
        for _ in range(m):
            total += diffs[rng.randrange(m)]
        means.append(total / m)
    means.sort()
    lo = means[int(n * alpha / 2)]
    hi = means[int(n * (1 - alpha / 2))]
    return lo, hi


def cohens_d(diffs: list[float]) -> float | None:
    if len(diffs) < 2:
        return None
    mean = sum(diffs) / len(diffs)
    sd = statistics.stdev(diffs)
    return mean / sd if sd > 0 else 0.0


def selftest() -> bool:
    """健全性自检：环境语义 + 学习器收敛。"""
    env = Env()
    ok = True

    # 1. 边界：在 (0,0) 向上越界 → 原地
    ns, _, done = env.step(0, 0)
    ok &= ns == 0 and not done

    # 2. 到达目标：(4,3) 向右 → (4,4)
    ns, r, done = env.step(23, 3)
    ok &= ns == 24 and abs(r - 1.0) < 1e-9 and done

    # 3. 普通步：(0,0) 向下 → (1,0)
    ns, r, done = env.step(0, 1)
    ok &= ns == 5 and abs(r - (-0.1)) < 1e-9 and not done

    # 4. 障碍：堵住 (0,2)，从 (0,1) 向右撞墙 → 原地
    envb = Env(blocked=frozenset({2}))
    ns, _, _ = envb.step(0, 3)
    ok &= ns == 1
    ns, _, _ = envb.step(1, 3)
    ok &= ns == 1

    # 5. 学习收敛：短历史训练后贪心应可达目标
    q = train(env, seed=0, episodes=200)
    from agent import greedy_reaches

    ok &= greedy_reaches(env, q)

    print("SELFTEST:", "PASS" if ok else "FAIL")
    return ok


def main() -> None:
    if "--selftest" in sys.argv:
        sys.exit(0 if selftest() else 1)

    base_env = Env()
    relearn_env = Env(goal=NEW_GOAL)
    perturb_env = Env(blocked=BLOCKED_CELL)
    schedule = eps_schedule_long(TRAIN_EPISODES)
    r_opt = optimal_return()

    rows: list[dict] = []
    for seed in range(SEEDS):
        q_a = train(
            base_env,
            seed=seed,
            episodes=TRAIN_EPISODES,
            alpha=ALPHA,
            gamma=GAMMA,
            eps_schedule=schedule,
        )
        q_b = train(
            base_env,
            seed=seed,
            episodes=TRAIN_EPISODES,
            alpha=ALPHA,
            gamma=GAMMA,
        )
        pol_a, pol_b = policy(q_a), policy(q_b)
        policy_diff_states = sum(1 for x, y in zip(pol_a, pol_b) if x != y)
        ret_base_a = mean_greedy_return(base_env, q_a, seed=seed * 2 + 3, episodes=EVAL_EPISODES)
        ret_base_b = mean_greedy_return(base_env, q_b, seed=seed * 2 + 3, episodes=EVAL_EPISODES)
        equivalent = abs(ret_base_a - r_opt) < 1e-9 and abs(ret_base_b - r_opt) < 1e-9
        row: dict = {
            "seed": seed,
            "terminal_equivalent": equivalent,
            "policy_diff_states": policy_diff_states,
            "ret_base_a": ret_base_a,
            "ret_base_b": ret_base_b,
        }
        if equivalent:
            q_dist = sum(
                abs(q_a[s][a] - q_b[s][a])
                for s in range(N_STATES)
                for a in range(N_ACTIONS)
            ) / (N_STATES * N_ACTIONS)
            rel_a = episodes_until_reach(
                relearn_env, q_a, seed=seed * 2 + 1, eps=RELEARN_EPS, max_episodes=RELEARN_MAX
            )
            rel_b = episodes_until_reach(
                relearn_env, q_b, seed=seed * 2 + 1, eps=RELEARN_EPS, max_episodes=RELEARN_MAX
            )
            ret_a = mean_greedy_return(perturb_env, q_a, seed=seed * 2 + 2, episodes=EVAL_EPISODES)
            ret_b = mean_greedy_return(perturb_env, q_b, seed=seed * 2 + 2, episodes=EVAL_EPISODES)
            row.update(
                {
                    "q_dist": q_dist,
                    "relearn_a": rel_a,
                    "relearn_b": rel_b,
                    "relearn_diff": rel_a - rel_b,
                    "ret_a": ret_a,
                    "ret_b": ret_b,
                    "ret_diff": ret_a - ret_b,
                }
            )
        rows.append(row)

    eq_rows = [r for r in rows if r["terminal_equivalent"]]
    n_eq = len(eq_rows)

    aggregates: dict = {}
    for label, key in [
        ("内部表征距离 q_dist", "q_dist"),
        ("重学习速度差 relearn_diff", "relearn_diff"),
        ("扰动后收益差 ret_diff", "ret_diff"),
    ]:
        diffs = [r[key] for r in eq_rows]
        lo, hi = bootstrap_ci(diffs)
        d = cohens_d(diffs)
        mean = sum(diffs) / len(diffs) if diffs else None
        verdict = (
            "支持 H1（历史效应可测）"
            if (lo is not None and (lo > 0 or hi < 0))
            else "未检出（H0）"
        )
        aggregates[label] = {
            "n": n_eq,
            "mean_diff": round(mean, 6) if mean is not None else None,
            "ci95": [round(lo, 6) if lo is not None else None, round(hi, 6) if hi is not None else None],
            "cohens_d": round(d, 6) if d is not None else None,
            "verdict": verdict,
        }

    mean_policy_diff = (
        sum(r["policy_diff_states"] for r in eq_rows) / n_eq if n_eq else None
    )

    result = {
        "note": (
            "HES 参考实现结果。此数据来自参考脚手架自身，非最终实验数据；"
            "接入你的原始 HES 设计并运行后替换。"
        ),
        "config": {
            "seeds": SEEDS,
            "train_episodes": TRAIN_EPISODES,
            "alpha": ALPHA,
            "gamma": GAMMA,
            "relearn_max": RELEARN_MAX,
            "eval_episodes": EVAL_EPISODES,
            "bootstrap": BOOTSTRAP_N,
            "terminal_equivalence": "绩效等价：均达最优解（回报 0.3，容差 1e-9）",
        },
        "terminal_equivalence_rate": n_eq / SEEDS,
        "equivalent_seeds": n_eq,
        "total_seeds": SEEDS,
        "mean_policy_diff_states": round(mean_policy_diff, 3) if mean_policy_diff is not None else None,
        "aggregates": aggregates,
        "per_seed": rows,
    }

    os.makedirs("results", exist_ok=True)
    with open("results/metrics.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    def fmt(x: float | None, spec: str = ".4f") -> str:
        return f"{x:{spec}}" if x is not None else "N/A"

    print(f"终态等价率：{n_eq}/{SEEDS}（{n_eq / SEEDS:.0%}）  平局状态平均分歧：{fmt(mean_policy_diff, '.1f')}")
    print(f"{'指标':<20}{'均值差':>10}{'95%CI':>22}{'Cohen d':>10}  判定")
    for label, agg in aggregates.items():
        lo, hi = agg["ci95"]
        ci = f"[{fmt(lo)}, {fmt(hi)}]"
        print(
            f"{label:<20}{fmt(agg['mean_diff']):>10}{ci:>22}{fmt(agg['cohens_d'], '.3f'):>10}  {agg['verdict']}"
        )
    print("明细已写入 results/metrics.json；报告见 results/report.md")


if __name__ == "__main__":
    main()
