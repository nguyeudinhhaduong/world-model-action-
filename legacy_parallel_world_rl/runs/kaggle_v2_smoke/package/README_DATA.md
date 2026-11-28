# Parallel RL Kaggle data

Primary benchmark

- Dataset: minigrid/BabyAI-KeyCorridorS3R3/optimal-v0
- Source: official Minari/Farama remote dataset
- Content: 1,000 expert episodes and 62,651 transitions
- Split: whole-episode SHA256 ordering, exactly 800/100/100
- Observation: 7 x 7 x 3 symbolic MiniGrid tiles, not RGB pixels
- Action space: Discrete(7)

Schema

Each NPZ stores concatenated episodes. obs_starts and transition_starts locate
episode boundaries. Every episode has T actions/rewards/flags and T+1
observations. terminated and truncated are separate because only termination
blocks value bootstrap.

Auxiliary simulator data

- MiniGrid Memory S11 uses distinct train/val/test seeds; S13Random and
  S17Random are extrapolation-only.
- CartPole uses disjoint gravity/pole-length context sets.
- These files are explicitly exploration or heuristic behavior data, not
  expert offline-RL benchmarks. Stored true physics context is oracle metadata
  and is excluded from predictor inputs.

Research scope

These demonstrations support offline behavior cloning and world-model
pretraining. Policy return must be measured online in the recovered simulator.
The package does not claim that expert-only actions provide reliable labels for
unobserved counterfactual actions.

Notebook usage

Prefer: !python parallel_world_rl.py kaggle-run --input-root README_DATA.md
If this source was pasted into a notebook cell, call main(["selftest"]) or
main(["kaggle-run", "--input-root", "README_DATA.md", "--out", "run", "--smoke"])
explicitly. Jupyter kernel-*.json arguments are ignored safely.

License warning

The downloaded Minari metadata does not declare a dataset-specific license.
The included license files cover the Minari and MiniGrid software. Confirm the
dataset redistribution terms with Farama before making a Kaggle Dataset public.
Local research use and this local ZIP are not a public upload.
