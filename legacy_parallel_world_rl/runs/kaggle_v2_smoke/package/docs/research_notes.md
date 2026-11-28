# Research and data notes

Checked on 2026-09-12.

## Verified APIs and dataset

- Minari dataset page:
  https://minari.farama.org/datasets/minigrid/BabyAI-KeyCorridorS3R3/optimal-v0/
  reports 1.000 episodes, 62.651 steps, Discrete(7), Minari 0.5.1 and the
  BabyAI expert bot.
- Minari basic usage:
  https://minari.farama.org/main/content/basic_usage/
  documents load_dataset, iterate_episodes and recover_environment.
- Minari dataset standard:
  https://minari.farama.org/main/content/dataset_standards/
  documents MINARI_DATASETS_PATH and metadata/storage layout.
- MiniGrid Memory:
  https://minigrid.farama.org/environments/minigrid/MemoryEnv/
  documents the symbolic tile encoding and registered S11/S13/S17Random tasks.

Installed and exercised: Python 3.12.9, torch 2.7.1, numpy 2.2.6,
Minari 0.5.3, MiniGrid 3.1.0, Gymnasium 1.2.3 and h5py 3.15.1. The downloaded
dataset metadata says it was created by Minari 0.5.1.

The local source HDF5 matched 1.000/62.651 exactly. Normalized data uses the
official episodes directly; reward is never reconstructed.

## License boundary

The upstream metadata JSON has no license field. Minari repository material is
MIT/Apache-2.0 and MiniGrid is Apache-2.0, but software licenses do not
automatically establish a dataset license. The local ZIP therefore includes a
prominent notice. Confirm permission with Farama before public redistribution.

## Simulator-generated auxiliary data

MiniGrid Memory uses a declared biased-random navigation policy and is labeled
simulator_exploration, never expert. S11 has distinct train/val/test seeds;
S13Random and S17Random are extrapolation-only splits.

CartPole uses an epsilon=.2 angle/angular-velocity heuristic and disjoint
gravity/pole-length contexts. True contexts are stored for oracle analysis but
the manifest explicitly forbids them as predictor inputs.

Paired RGB style intervention is deferred because the downloaded 7 x 7 x 3
values are semantic tile codes; color jitter on them would corrupt task
semantics. The evaluator now supports matched five-seed studies and validation
threshold selection, but the full-budget runs have not been claimed as complete.
CARL, reliability/calibration curves and the full related-work audit remain
future work.
