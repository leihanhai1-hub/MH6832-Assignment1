# -*- coding: utf-8 -*-
"""
Task 3. First-visit Monte Carlo control (Sutton & Barto 2nd ed., Secs. 5.3-5.4).

Three learned policies:
  1. Exploring starts (Sec. 5.3): draw (X0, A0) uniformly over every feasible
     pair; take A0, then follow the current deterministic greedy policy.
  2. On-policy epsilon-greedy, epsilon = EPS1 (Sec. 5.4).
  3. On-policy epsilon-greedy, epsilon = EPS2.

Action values are sample means updated on the first visit to each (s, a),
using the discounted return from that visit. After each episode the greedy
policy g_n(x) = argmax_a q_hat(x, a) is updated; the previous policy is kept
at unvisited states.

An episode terminates when raw wealth leaves [L, H) (Low / High), or after
M_STREAK consecutive all-down weeks (every stock falls), which forces exit
to Low so that tau < infinity almost surely.

Outputs:
  figures/exploration_sensitivity.pdf  Figure 3: optimality gap vs episodes
  results/task3_summary.json            gaps, checkpoints, Table 2 exit stats
"""

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import market as m

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, "figures")
RES_DIR = os.path.join(HERE, "results")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(RES_DIR, exist_ok=True)

# ---- reproducibility ----
SEED = 20261207
TRAIN_EPISODES = 12000
CHECKPOINTS = [1, 100, 500, 2000, 6000, 12000]
EPS1 = 0.10
EPS2 = 0.25
EVAL_EPISODES = 1000     # fresh episodes per checkpoint evaluation
TEST_EPISODES = 2000     # fresh episodes per final policy for Table 2
MAX_STEPS = 400          # safety cap on episode length
M_STREAK = 3             # consecutive losing portfolio weeks -> exit Low

rng = np.random.default_rng(SEED)

N_G = len(m.GRID)
N_MENU = len(m.MENU_NAMES)
FEAS = [m.feasible_actions(x) for x in m.GRID]


def sample_weekly_return(rng):
    """Sample one weekly return vector Z; return (up mask, Z)."""
    up = rng.random(m.N_STOCKS) < m.P_UP
    z = np.where(up, m.R_UP, m.R_DOWN)
    return up, z


def step(x, a_idx, rng):
    """One transition.

    Returns (next_state_idx, reward, terminal, raw_y, all_down).
    all_down is True when every stock falls this week (an all-down week).
    """
    a = m.MENU[a_idx]
    up, z = sample_weekly_return(rng)
    pnl = float(a @ z)
    y = x + pnl
    reward = float(m.utility(y))
    nxt = m.project(y)
    terminal = nxt in (m.IDX_LOW, m.IDX_HIGH)
    all_down = not bool(up.any())
    return nxt, reward, terminal, y, all_down


def greedy_action_at(x, q_hat):
    si = int(np.searchsorted(m.GRID, x))
    acts = FEAS[si]
    best_a, best_q = acts[0], -np.inf
    for j in acts:
        q = q_hat[si, j]
        if q > best_q + 1e-12:
            best_a, best_q = j, q
    return best_a


def select_action(x, q_hat, eps, rng):
    si = int(np.searchsorted(m.GRID, x))
    acts = FEAS[si]
    if rng.random() < eps:
        return int(rng.choice(acts))
    return greedy_action_at(x, q_hat)


def simulate(x0, q_hat, mode, eps, rng, explore_start=False):
    """Run one episode.

    Returns (trajectory, G, exit_state, length).
    exit_state is IDX_LOW / IDX_HIGH on termination, None if capped.
    """
    if explore_start:
        si = int(rng.integers(N_G))
        ai = int(rng.choice(FEAS[si]))
        x = float(m.GRID[si])
    else:
        si = int(np.searchsorted(m.GRID, x0))
        x = x0
        ai = select_action(x, q_hat, eps, rng) if mode == "eps_greedy" \
            else greedy_action_at(x, q_hat)

    trajectory = []
    G = 0.0
    discount = 1.0
    exit_state = None
    down_streak = 0

    for _ in range(MAX_STEPS):
        nxt, reward, terminal, _, all_down = step(x, ai, rng)
        trajectory.append((si, ai, reward))
        G += discount * reward
        discount *= m.GAMMA

        down_streak = down_streak + 1 if all_down else 0

        if terminal:
            exit_state = nxt
            break
        if down_streak >= M_STREAK:
            exit_state = m.IDX_LOW  # forced exit after consecutive all-down weeks
            break

        si = nxt
        x = float(m.GRID[nxt])
        ai = select_action(x, q_hat, eps, rng) if mode == "eps_greedy" \
            else greedy_action_at(x, q_hat)

    return trajectory, G, exit_state, len(trajectory)


def first_visit_update(q_hat, n_visits, trajectory):
    """Update sample-mean action values on first visit to each (s, a)."""
    visited = {}
    for idx, (si, ai, _) in enumerate(trajectory):
        if (si, ai) not in visited:
            visited[(si, ai)] = idx
    for (si, ai), first in visited.items():
        G = 0.0
        discount = 1.0
        for k in range(first, len(trajectory)):
            G += discount * trajectory[k][2]
            discount *= m.GAMMA
        n_visits[si, ai] += 1
        n = n_visits[si, ai]
        q_hat[si, ai] += (G - q_hat[si, ai]) / n


def evaluate(q_hat, mode, eps, rng, n_episodes):
    """Monte Carlo estimate of v_pi(x0), exit fractions and mean episode length.

    Exit fractions and mean weeks are computed over terminated episodes;
    capped episodes still contribute their return to the value estimate.
    """
    returns, lows, highs, weeks = [], 0.0, 0.0, []
    for _ in range(n_episodes):
        _, G, exit_state, length = simulate(m.X0, q_hat, mode, eps, rng)
        returns.append(G)
        if exit_state is not None:
            weeks.append(length)
            if exit_state == m.IDX_LOW:
                lows += 1
            elif exit_state == m.IDX_HIGH:
                highs += 1
    terminated = lows + highs
    return {
        "value": float(np.mean(returns)),
        "terminated": int(terminated),
        "low_frac": lows / terminated if terminated else float("nan"),
        "high_frac": highs / terminated if terminated else float("nan"),
        "mean_weeks": float(np.mean(weeks)) if weeks else float("nan"),
    }


def train(mode, eps, v_star, rng):
    q_hat = np.zeros((N_G, N_MENU))
    n_visits = np.zeros((N_G, N_MENU), dtype=int)
    gaps, greedy_at = {}, {}

    for n in range(1, TRAIN_EPISODES + 1):
        sim_mode = "greedy" if mode == "es" else "eps_greedy"
        traj, _, _, _ = simulate(m.X0, q_hat, sim_mode, eps, rng,
                                 explore_start=(mode == "es"))
        first_visit_update(q_hat, n_visits, traj)

        if n in CHECKPOINTS:
            if mode == "es":
                ev = evaluate(q_hat, "greedy", 0.0, rng, EVAL_EPISODES)
            else:
                ev = evaluate(q_hat, "eps_greedy", eps, rng, EVAL_EPISODES)
            gaps[n] = v_star - ev["value"]
            greedy_at[n] = m.MENU_NAMES[greedy_action_at(m.X0, q_hat)]

    if mode == "es":
        final = evaluate(q_hat, "greedy", 0.0, rng, TEST_EPISODES)
    else:
        final = evaluate(q_hat, "eps_greedy", eps, rng, TEST_EPISODES)
    return q_hat, gaps, greedy_at, final, n_visits


def main():
    with open(os.path.join(RES_DIR, "task2_summary.json")) as f:
        v_star = json.load(f)["v_star_x0"]

    rng = np.random.default_rng(SEED)
    runs = {
        "Exploring starts": train("es", 0.0, v_star, rng),
        "eps-greedy (0.10)": train("eps", EPS1, v_star, rng),
        "eps-greedy (0.25)": train("eps", EPS2, v_star, rng),
    }
    runs = {k: v[:4] for k, v in runs.items()}

    # Figure 3
    plt.figure(figsize=(6.6, 4.0))
    colors = ["#174778", "#c0504d", "#4f81bd"]
    for (label, (_, gaps, greedy_at, _)), c in zip(runs.items(), colors):
        xs = sorted(gaps.keys())
        ys = [max(gaps[k], 0.0) for k in xs]
        plt.plot(xs, ys, marker="o", ms=5, lw=1.6, color=c, label=label)
    plt.xlabel("Training episodes n")
    plt.ylabel(r"Gap $v^*(x_0)-v_{\pi_n}(x_0)$")
    plt.title("Task 3: Optimality gap vs training episodes")
    plt.grid(alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    fig_path = os.path.join(FIG_DIR, "exploration_sensitivity.pdf")
    plt.savefig(fig_path)
    plt.close()

    es_final = runs["Exploring starts"][3]
    eps_final = runs["eps-greedy (0.10)"][3]
    table2 = {
        "N": TEST_EPISODES,
        "exploring_starts": es_final,
        "eps_greedy": {"eps": EPS1, **eps_final},
    }

    summary = {
        "seed": SEED,
        "train_episodes": TRAIN_EPISODES,
        "checkpoints": CHECKPOINTS,
        "eps1": EPS1, "eps2": EPS2,
        "eval_episodes": EVAL_EPISODES,
        "m_streak": M_STREAK,
        "v_star": v_star,
        "gaps": {k: {name: runs[name][1][k] for name in runs} for k in CHECKPOINTS},
        "greedy_at": {k: {name: runs[name][2][k] for name in runs} for k in CHECKPOINTS},
        "table2": table2,
    }
    with open(os.path.join(RES_DIR, "task3_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Benchmark v* = {v_star:.6f}")
    for label, (_, gaps, gat, final) in runs.items():
        print(f"\n{label}")
        for k in CHECKPOINTS:
            print(f"  n={k:4d}  gap={gaps[k]:.4f}  greedy(x0)={gat[k]}")
        print(f"  final: terminated={final['terminated']} low={final['low_frac']:.3f} "
              f"high={final['high_frac']:.3f} mean weeks={final['mean_weeks']:.2f}")
    print(f"\nFigure saved: {fig_path}")


if __name__ == "__main__":
    main()
