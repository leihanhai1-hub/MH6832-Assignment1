# -*- coding: utf-8 -*-
"""
Shared binomial market, wealth grid, portfolio menu and MDP transition machinery.

MH6832 Assignment 1: Portfolio optimization in a binomial market.
All three tasks use the same market, grid and menu defined here.
"""

import itertools
import numpy as np

# ---------------------------------------------------------------------------
# 1. Market parameters: d independent weekly binomial returns
# ---------------------------------------------------------------------------

N_STOCKS = 10

# Up weekly return r_i^+ (> 0), down weekly return r_i^- in (-1, 0)
R_UP = np.array([0.120, 0.100, 0.140, 0.090, 0.110,
                 0.130, 0.100, 0.150, 0.110, 0.120])
R_DOWN = np.array([-0.050, -0.045, -0.055, -0.040, -0.048,
                   -0.052, -0.042, -0.060, -0.046, -0.050])

# Pairwise distinct up probabilities p_i in (0, 1)
P_UP = np.array([0.60, 0.54, 0.64, 0.50, 0.58,
                 0.62, 0.53, 0.66, 0.56, 0.59])

# Constant absolute risk aversion and weekly discount factor
ALPHA = 0.02
GAMMA = 0.85

# ---------------------------------------------------------------------------
# 2. Wealth grid G inside [L, H); absorbing terminal states Low, High
# ---------------------------------------------------------------------------

L = 30.0
X0 = 50.0
H = 70.0
GRID_STEP = 5.0

GRID = np.arange(L, H, GRID_STEP).astype(float)  # 30, 35, ..., 65
assert X0 in GRID, "x0 must lie on the grid"

IDX_LOW = len(GRID)
IDX_HIGH = len(GRID) + 1
N_STATES = len(GRID) + 2

# ---------------------------------------------------------------------------
# 3. Portfolio menu D: dollar amounts invested in each stock.
# ---------------------------------------------------------------------------

PORTFOLIOS = {
    "conservative": np.array([0.0, 3.0, 0.0, 4.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0]),
    "defensive":    np.array([5.4, 5.4, 0.0, 5.4, 0.0, 0.0, 5.4, 0.0, 5.4, 0.0]),
    "growth":       np.array([8.0, 0.0, 8.0, 0.0, 8.0, 0.0, 8.0, 0.0, 0.0, 0.0]),
    "aggressive":   np.array([0.0, 12.0, 0.0, 0.0, 0.0, 12.0, 0.0, 12.0, 0.0, 0.0]),
    "balanced":     np.array([9.0, 0.0, 9.0, 0.0, 9.0, 0.0, 0.0, 9.0, 0.0, 9.0]),
}

MENU_NAMES = list(PORTFOLIOS.keys())
MENU = np.vstack([PORTFOLIOS[k] for k in MENU_NAMES])
MENU_BUDGET = MENU.sum(axis=1)


# ---------------------------------------------------------------------------
# 4. Projection onto the finite grid
# ---------------------------------------------------------------------------

def project(y):
    """Map raw wealth y to a state index."""
    if y < L:
        return IDX_LOW
    if y >= H:
        return IDX_HIGH
    below = GRID[GRID <= y]
    g = below[-1]
    return int(np.searchsorted(GRID, g))


def feasible_actions(x):
    """Indices of menus a with budget b(a) <= current wealth x."""
    return [j for j in range(len(MENU_NAMES)) if MENU_BUDGET[j] <= x + 1e-9]


def utility(y):
    """CARA utility U_alpha(y) = 1 - exp(-alpha y)."""
    return 1.0 - np.exp(-ALPHA * y)


# ---------------------------------------------------------------------------
# 5. Enumerate the 2^d weekly return outcomes and their probabilities
# ---------------------------------------------------------------------------

def _outcome_table():
    d = N_STOCKS
    patterns = np.array(list(itertools.product([0, 1], repeat=d)), dtype=float)
    probs = np.ones(patterns.shape[0])
    rets = np.zeros((d, patterns.shape[0]))
    for i in range(d):
        up = patterns[:, i] == 1
        rets[i, up] = R_UP[i]
        rets[i, ~up] = R_DOWN[i]
        probs[up] *= P_UP[i]
        probs[~up] *= (1.0 - P_UP[i])
    return rets, probs


_RET, _PROB = _outcome_table()


def expected_backup(x, action_idx, v):
    """Bellman backup for one state x and one action under the known law."""
    a = MENU[action_idx]
    pnl = a @ _RET
    y = x + pnl
    reward = utility(y)
    next_state = np.array([project(yy) for yy in y])
    cont = np.array([v[s] if s < len(GRID) else 0.0 for s in next_state])
    return float(_PROB @ (reward + GAMMA * cont))


def portfolio_moments(action_idx):
    """Mean and variance of the weekly portfolio P&L a . Z."""
    a = MENU[action_idx]
    mean_z = P_UP * R_UP + (1 - P_UP) * R_DOWN
    var_z = P_UP * (1 - P_UP) * (R_UP - R_DOWN) ** 2
    mean_pnl = float(a @ mean_z)
    var_pnl = float((a ** 2) @ var_z)
    return mean_pnl, var_pnl


if __name__ == "__main__":
    print(f"d = {N_STOCKS} stocks, grid = {len(GRID)} states, menu = {len(MENU_NAMES)}")
    print(f"L={L}, x0={X0}, H={H}, alpha={ALPHA}, gamma={GAMMA}")
    for j, name in enumerate(MENU_NAMES):
        m_, v_ = portfolio_moments(j)
        print(f"  {name:11s} budget={MENU_BUDGET[j]:5.1f}  E[a.Z]={m_:+.4f}  Var(a.Z)={v_:.5f}")
    print("Feasible at x0:", [MENU_NAMES[j] for j in feasible_actions(X0)])
