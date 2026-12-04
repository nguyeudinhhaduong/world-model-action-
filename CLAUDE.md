# CLAUDE.md

See **[AGENTS.md](AGENTS.md)** as the canonical project instruction manual for **CAR-RL** (*Counterfactual Action Ranking in Offline RL*).

## Claude Code Skills (`.claude/skills/`)

- **`rl-research`** (`.claude/skills/rl-research/SKILL.md`): 8-gate RL research lifecycle, evaluation checklist, preregistration/report/ledger templates, and project context (`references/project_context.md`, `references/evaluation_checklist.md`). Always complete **Gate 0** (`docs/research/EXPERIMENT_LEDGER.md`) before proposing experiments or method changes.
- **`git-pr-workflow`** (`.claude/skills/git-pr-workflow/SKILL.md`): Branching (`develop` integration, `feat/*`, `fix/*`, `refactor/*`), PR checklist, merge methods, and `main` protection rules.

## Quick Verification

```powershell
# Re-verify saved v6 Kaggle statistics (NumPy only)
python -X utf8 experiments/runs/kaggle_run_c11_20261103/analyze_raw.py

# Run lightweight CAR-RL diagnostic unit tests (NumPy + stdlib)
python -m unittest discover -s tests -p "test_car_rl_*.py" -v

# Run full pytest regression suite (requires torch, gymnasium, mujoco, h5py)
python -m pytest tests -q
```
