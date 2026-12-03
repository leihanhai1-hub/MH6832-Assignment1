# -*- coding: utf-8 -*-
"""
Task 2. Policy iteration (Sutton & Barto 2nd ed., Secs. 4.1-4.3).

Start from a feasible deterministic policy. Alternate policy evaluation under
the known law and greedy improvement (keep current portfolio on ties) until the
policy is unchanged.

Outputs:
  figures/policy_iteration.pdf  Figure 2: v_pi_j(x0) vs policy round j
  results/task2_summary.json    final policy, values, Table 1 rows, benchmark v*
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

ETA_EVAL = 1e-9
MAX_POLICY_ROUNDS = 50
TABLE_WEALTH = [35.0, 45.0, 55.0, 65.0]


def initial_policy():
    pi = np.zeros(len(m.GRID), dtype=int)
    for i, x in enumerate(m.GRID):
        pi[i] = m.feasible_actions(x)[0]
    return pi


def evaluate_policy(pi):
    v = np.zeros(m.N_STATES)
    for _ in range(10000):
        v_new = v.copy()
        for i, x in enumerate(m.GRID):
            v_new[i] = m.expected_backup(x, pi[i], v)
        if np.max(np.abs(v_new[:len(m.GRID)] - v[:len(m.GRID)])) <= ETA_EVAL:
            v = v_new
            break
        v = v_new
    return v


def improve_policy(pi, v):
    new_pi = pi.copy()
    changed = False
    for i, x in enumerate(m.GRID):
        acts = m.feasible_actions(x)
        best_a, best_val = pi[i], m.expected_backup(x, pi[i], v)
        for j in acts:
            val = m.expected_backup(x, j, v)
            if val > best_val + 1e-12:
                best_a, best_val = j, val
        if best_a != pi[i]:
            changed = True
        new_pi[i] = best_a
    return new_pi, changed


def policy_iteration():
    pi = initial_policy()
    x0_idx = int(np.searchsorted(m.GRID, m.X0))
    history = []
    policy_trace = []
    for j in range(MAX_POLICY_ROUNDS):
        v = evaluate_policy(pi)
        history.append(float(v[x0_idx]))
        policy_trace.append(pi.copy())
        new_pi, changed = improve_policy(pi, v)
        if not changed:
            break
        pi = new_pi
    v = evaluate_policy(pi)
    return pi, v, history, policy_trace


def main():
    pi, v, history, trace = policy_iteration()
    x0_idx = int(np.searchsorted(m.GRID, m.X0))

    plt.figure(figsize=(6.2, 3.8))
    plt.plot(range(len(history)), history, marker="s", ms=5, lw=1.6,
             color="#174778")
    plt.xlabel("Policy round j")
    plt.ylabel(r"$v_{\pi_j}(x_0)$")
    plt.title("Task 2: Policy iteration at $x_0 = 50$")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    fig_path = os.path.join(FIG_DIR, "policy_iteration.pdf")
    plt.savefig(fig_path)
    plt.close()

    table_rows = []
    for x in TABLE_WEALTH:
        i = int(np.searchsorted(m.GRID, x))
        table_rows.append({
            "wealth": x,
            "initial": m.MENU_NAMES[trace[0][i]],
            "first_improve": m.MENU_NAMES[trace[1][i]] if len(trace) > 1 else m.MENU_NAMES[trace[0][i]],
            "final": m.MENU_NAMES[pi[i]],
        })

    summary = {
        "rounds": len(history),
        "v_star_x0": float(v[x0_idx]),
        "final_policy": {m.MENU_NAMES[k]: int(pi[i]) for i, k in enumerate(pi)},
        "table1": table_rows,
        "history": history,
    }
    with open(os.path.join(RES_DIR, "task2_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Task 2 converged in {len(history)} policy rounds")
    print(f"Benchmark v*(x0) = {v[x0_idx]:.6f}")
    for r in table_rows:
        print(f"  x={r['wealth']:5.1f}  init={r['initial']:11s}  "
              f"first={r['first_improve']:11s}  final={r['final']:11s}")
    print(f"Figure saved: {fig_path}")


if __name__ == "__main__":
    main()
