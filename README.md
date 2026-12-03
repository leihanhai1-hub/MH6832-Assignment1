# MH6832 Assignment 1 — Portfolio optimization in a binomial market

Reinforcement-learning solution to the portfolio MDP in the MH6832 Assignment 1
brief: a `d = 10`-stock weekly binomial market, a finite wealth grid with two
absorbing terminal states (Low / High), a five-menu portfolio choice set, and a
CARA objective discounted weekly. Three planning / control methods are compared:

| Task | Method | File | Output |
|------|--------|------|--------|
| 1 | Value iteration (Bellman optimal backup) | `task1_value_iteration.py` | `figures/value_iteration.pdf`, `results/task1_summary.json` |
| 2 | Policy iteration (evaluation + greedy improvement) | `task2_policy_iteration.py` | `figures/policy_iteration.pdf`, `results/task2_summary.json`, Table 1 |
| 3 | First-visit Monte Carlo control (exploring starts + two ε-greedy) | `task3_monte_carlo.py` | `figures/exploration_sensitivity.pdf`, `results/task3_summary.json`, Table 2 |

`market.py` holds the shared market, wealth grid, portfolio menu, projection onto
the grid, the known-law Bellman backup and portfolio mean/variance moments used by
all three tasks.

## Environment

- Python 3.10+
- `numpy`, `matplotlib`
- A LaTeX distribution (`pdflatex`) only if you recompile the report PDF.

Install Python dependencies:

```bash
pip install numpy matplotlib
```

## Reproducing the results

Run the scripts in this order from the repository root. Task 3 reads the
`v*` benchmark written by Task 2, so Task 2 must run first.

```bash
# (optional) print market parameters, menu moments and feasible menus at x0
python3 market.py

# Task 1: value iteration -> Figure 1, results/task1_summary.json
python3 task1_value_iteration.py

# Task 2: policy iteration -> Figure 2, Table 1, results/task2_summary.json
python3 task2_policy_iteration.py

# Task 3: first-visit MC control -> Figure 3, Table 2, results/task3_summary.json
python3 task3_monte_carlo.py
```

All randomness in Task 3 is seeded (`SEED = 20261207`), so the figures and JSON
summaries are reproducible bit-for-bit on the same dependency versions.

## Configuration (in `market.py`)

- Stocks `d = 10`; pairwise-distinct weekly up probabilities; up / down returns as
  listed in the report.
- Wealth grid `G = {30, 35, ..., 65}` inside `[L, H) = [30, 70)`; initial wealth
  `x0 = 50`; absorbing states `Low` (`Yτ < L`) and `High` (`Yτ ≥ H`).
- CARA utility `Uα(y) = 1 − exp(−α y)`, `α = 0.02`; weekly discount `γ = 0.85`.
- Five menus: `conservative`, `defensive`, `growth`, `aggressive`, `balanced`;
  a menu is feasible at wealth `x` when its budget `Σᵢ aᵢ ≤ x`.

Task-specific constants are at the top of each script: Task 1 stopping tolerance
`η = 1e-6`; Task 2 evaluation tolerance `1e-9`; Task 3 `12000` training episodes,
checkpoints `[1, 100, 500, 2000, 6000, 12000]`, `ε = 0.10 / 0.25`, 1000 evaluation
episodes per checkpoint, 2000 test episodes per final policy, `3` consecutive
all-down weeks (every stock falls) forcing exit to Low, `400`-step safety cap.

## Report

The two-page report is `report.pdf` (source `report.tex`). Recompile with:

```bash
pdflatex report.tex && pdflatex report.tex
```

Figures are read from `figures/`; numerical tables are filled from `results/*.json`.
