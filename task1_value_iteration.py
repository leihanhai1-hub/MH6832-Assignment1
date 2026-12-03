# -*- coding: utf-8 -*-
"""
Task 1. Value iteration (Sutton & Barto 2nd ed., Sec. 4.4).

Start from v_0 = 0. In each sweep update every grid state with the Bellman
optimal backup; keep terminal values at zero. Stop when
max_x |v_{k+1}(x) - v_k(x)| <= eta.

Outputs:
  figures/value_iteration.pdf   Figure 1: v_k(x0) vs sweep k
  results/task1_summary.json    final value, greedy portfolio, tolerance, sweeps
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

ETA = 1e-6
MAX_SWEEPS = 1000


def greedy_action(x, v):
    acts = m.feasible_actions(x)
    best_a, best_val = acts[0], -np.inf
    for j in acts:
        val = m.expected_backup(x, j, v)
        if val > best_val + 1e-12:
            best_a, best_val = j, val
    return best_a, best_val


def value_iteration():
    v = np.zeros(m.N_STATES)
    x0_idx = int(np.searchsorted(m.GRID, m.X0))
    history = [0.0]
    sweeps = 0
    for k in range(1, MAX_SWEEPS + 1):
        v_new = v.copy()
        for i, x in enumerate(m.GRID):
            _, backup = greedy_action(x, v)
            v_new[i] = backup
        delta = float(np.max(np.abs(v_new[:len(m.GRID)] - v[:len(m.GRID)])))
        v = v_new
        sweeps = k
        history.append(float(v[x0_idx]))
        if delta <= ETA:
            break
    best_a, best_val = greedy_action(m.X0, v)
    return v, history, sweeps, delta, best_a, best_val


def main():
    v, history, sweeps, delta, best_a, best_val = value_iteration()
    x0_name = m.MENU_NAMES[best_a]

    plt.figure(figsize=(6.2, 3.8))
    plt.plot(range(len(history)), history, marker="o", ms=4, lw=1.6,
             color="#174778")
    plt.xlabel("Sweep number k")
    plt.ylabel(r"$v_k(x_0)$")
    plt.title("Task 1: Value iteration at $x_0 = 50$")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    fig_path = os.path.join(FIG_DIR, "value_iteration.pdf")
    plt.savefig(fig_path)
    plt.close()

    summary = {
        "eta": ETA,
        "sweeps": sweeps,
        "final_delta": delta,
        "v_star_x0": best_val,
        "greedy_portfolio": x0_name,
        "greedy_alloc": m.MENU[best_a].tolist(),
        "history": history,
    }
    with open(os.path.join(RES_DIR, "task1_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Task 1 converged in {sweeps} sweeps (eta={ETA}), final delta={delta:.2e}")
    print(f"v*(x0) = {best_val:.6f}")
    print(f"Greedy portfolio at x0: {x0_name}  alloc={np.round(m.MENU[best_a],2)}")
    print(f"Figure saved: {fig_path}")


if __name__ == "__main__":
    main()
