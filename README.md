# The Curious CartPole: Mastering Balance with DQN

Computational Cognitive Science, Fall 2026 (Sphinx University), Dr. Alaa Abdel-Hakim.

A Deep Q-Network (DQN) agent that learns to balance the pole in `CartPole-v1` (Gymnasium),
with experience replay, a target network, epsilon-greedy exploration, a hyperparameter sweep
and an architecture comparison.

## Team
| # | Member | Part | File |
|---|--------|------|------|
| 1 | (اكتبوا الاسم) | Environment + random agent | `src/environment.py` |
| 2 | (اكتبوا الاسم) | Replay buffer | `src/replay_buffer.py` |
| 3 | (اكتبوا الاسم) | DQN network | `src/dqn.py` |
| 4 | (اكتبوا الاسم) | Training logic | `src/training.py` |
| 5 | (اكتبوا الاسم) | Full training + validation | `src/train_dqn.py` |
| 6 | (اكتبوا الاسم) | Visualization, save/load, GIF | `src/visualization.py` |
| 7 | (اكتبوا الاسم) | Experiments | `src/experiments.py` |

(Fill in each member's name next to their part.)

## Structure
```
src/       the 7 modules (all imports are flat, so run from inside src/)
tests/     unit + integration tests
results/   trained model (.pth), GIF, figures/, sweep/ (CSV + PNG of the experiments)
main_notebook.ipynb   runs everything, Stage 1 -> 5
```

## Setup
```bash
pip install -r requirements.txt
```

## Run
```bash
cd src
python environment.py          # Stage 1: random agent + histogram
python train_dqn.py            # Stage 2-3: train 500 episodes, writes ./results/
python visualization.py        # Stage 4: curves, policy heatmap, GIF (needs cartpole_dqn.pth in src/)
python experiments.py --quick  # Stage 5: fast check;  python experiments.py = full sweep
```
Or open `main_notebook.ipynb` (works on Google Colab).

## Tests
```bash
python -m pytest tests -q
```
(`tests/conftest.py` puts `src/` on the path.)

## Results (single seed 42, 500 episodes)
See `results/sweep/*.csv` and the report. No configuration met the strict convergence
criterion (100-episode average >= 475); results are indicative, not conclusive.
