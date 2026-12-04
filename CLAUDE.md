# CLAUDE.md — CAR-RL (*Counterfactual Action Ranking in Offline RL*)

Canonical workflow & scientific guidelines for Claude Code working in **CAR-RL**.

## 1. Repository Layout

- `src/`: Flat core scripts (`talp_c11_kaggle.py`, `oracle_probe_v6.py`, `ranking_metrics.py`, `matched_random.py`, `calibration_pilot.py`, `plot_paired_returns.py`, `make_minari10_zip.py`, `run_cpu.py`).
- `tests/`: Unit & regression tests (`conftest.py`, `test_car_rl_diagnostics.py`, `test_talp_c11_kaggle.py`).
- `kaggle/`: Notebook entrypoints (`run_oracle_probe_v6.py`, `run_talp_c11.py`, `README.md`).
- `docs/`: Distilled core docs (`RESEARCH_SYNTHESIS.md`, `EXPERIMENT_LEDGER.md`, `PROTOCOL_AND_RUNBOOK.md`), `prereg/`, `figures/`.
- `experiments/`: Clean configs for new runs (`configs/`).
- `data/`, `outputs/`: Local corpus and outputs (gitignored).
- `archive/`: Organized baseline (`c11_v6_baseline/`), `legacy_talp10/`, `historical_docs/`, `historical_logs/`, `parallel_world_rl/`, `manifests/`.

## 2. Non-Negotiable Scientific Invariants

1. **Gate 0 First**: Read [docs/EXPERIMENT_LEDGER.md](docs/EXPERIMENT_LEDGER.md) and [docs/RESEARCH_SYNTHESIS.md](docs/RESEARCH_SYNTHESIS.md) before proposing methods or experiments. Do not revive `REJECTED` mechanisms under a new name.
2. **Never Train on Oracle Labels**: Simulator branch rollouts (`src/oracle_probe_v6.py`) are strictly post-hoc diagnostics.
3. **Panel Registry Discipline**: Never touch the reserved confirmation test panel (`2_810_000+`). Register new development reset blocks in `docs/EXPERIMENT_LEDGER.md` and preregister in `docs/prereg/` before viewing results.
4. **Train-Only Preprocessing & Training-Seed Bootstrap**: Normalize and compute stats strictly on train split grouped by connected episodes; compute CIs across training-seed means (`501–508`).
5. **Frozen Snapshot Immutability**: Keep `src/talp_c11_kaggle.py` byte-identical (SHA-256 `4FD3A54145427235E32F9D7714CBD346243BFFFF2702CE72EA7273D70EB2601E`) and never edit frozen outputs in `archive/c11_v6_baseline/` or `archive/historical_docs/audits/c11_*`.

## 3. Claude Code Skills (`.claude/skills/`)

- **`rl-research`** (`.claude/skills/rl-research/SKILL.md`): 8-gate RL research workflow, checklist, and prereg/report/ledger templates.
- **`git-pr-workflow`** (`.claude/skills/git-pr-workflow/SKILL.md`): Branching (`develop` integration, `feat/*`, `fix/*`, `refactor/*`), PR checklist, and `main` protection.
- **`codebase-cleanup-refactor-clean`** (`.claude/skills/codebase-cleanup-refactor-clean/SKILL.md`): Code quality and clean refactoring patterns.

## 4. Verification Commands

```powershell
# Pure-NumPy diagnostic unit tests
python -m unittest discover -s tests -p "test_car_rl_*.py" -v

# Dry-run v6 oracle probe protocol
python -X utf8 src/oracle_probe_v6.py --dry-run-plan

# Recompute v6 Kaggle statistics (byte-stable)
python -X utf8 archive/c11_v6_baseline/kaggle_run_c11_20261103/analyze_raw.py

# Full pytest suite (requires torch, gymnasium, mujoco, h5py)
python -m pytest tests -q
```
