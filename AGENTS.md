# AGENTS.md — CAR-RL (*Counterfactual Action Ranking in Offline RL*)

This file defines the canonical engineering and scientific workflow rules for AI agents and contributors working in this repository (**CAR-RL**, formerly `talp_mujoco`).

## 1. Project Overview & Active Research Question

**CAR-RL** investigates **when and why a world model + critic selector misranks counterfactual action edits** relative to a frozen reference behavior-cloning (BC) policy (`head0`) in offline continuous control (Minari / MuJoCo: `Hopper`, `Walker2d`, `HalfCheetah`, `Ant`).

At any MuJoCo snapshot $s$ with remaining horizon $\tau$ and locked candidate bank $\{a_0, a_1, \dots, a_{C-1}\}$ (where $a_0 = \pi_0(s)$ is the frozen reference BC action), every paired prediction $\Delta Q = Q(s, a) - Q(s, a_0)$ decomposes exactly into:

$$\Delta Q_{\text{model}} - \Delta Q_{\text{oracle}} = \underbrace{(\Delta Q_{\text{model}} - \Delta Q_{\text{realTail}})}_{\text{1-step world model error}} + \underbrace{(\Delta Q_{\text{realTail}} - \Delta Q_{\text{oracle}})}_{\text{tail critic error}}$$

- **Primary focus**: Quantify whether selector regret and sign errors are dominated by 1-step world prediction error or tail critic ranking error (including duration vs. centered-return error covariance $\mu \varepsilon_L + \varepsilon_U$), and test selectors against **matched-coverage / matched-norm random** and **direct-Q / proposal** controls on the same candidate bank.
- **Current claim status**: **Exploratory**. On Kaggle GPU v6 (24,000 development rollouts), `proposal_p10` improves over `BC head0` on `hopper-medium` (`+315.7` raw return, 8/8 seeds), while `guard_p10` does not improve over `proposal_p10` (`-12.1`) and degrades `hopper-expert` (`-256.7`) and `walker2d-medium` (`-37.1`). Factual-TD calibration pilot (2,240 rollouts) returned **NO-GO** for full evaluation. See [docs/research-report.md](docs/research-report.md).

## 2. Repository Layout

| Path | Role |
|---|---|
| `src/car_rl/` | Core C11 standalone runner (`talp_c11_kaggle.py`), calibration pilot, probes, diagnostics, and `legacy_talp10/` |
| `tests/` | Unit & regression test suite (`conftest.py`, `test_car_rl_*.py`, `test_talp*.py`) |
| `kaggle/` | Kaggle Notebook entrypoints and step-by-step instructions (`run_talp_c11.py`, `README.md`) |
| `docs/` | Consolidated research report (`research-report.md`), history (`TALP_HISTORY.md`), figures (`figures/`), and `research/` (ledger, preregistrations, reports) |
| `experiments/` | Run outputs (`runs/`), audit artifacts (`audits/`), and selected experiment logs (`logs/`) |
| `archive/` | Historical `legacy_parallel_world_rl/` (BabyAI KeyCorridor) and `talp_mujoco_archives/` |
| `.agents/` & `.claude/` | Project-local agent skills (`rl-research`, `rl-paper-research`, `git-pr-workflow`) |

## 3. Non-Negotiable Scientific Invariants

1. **Gate 0 — Read the Ledger First**: Always read [docs/research/EXPERIMENT_LEDGER.md](docs/research/EXPERIMENT_LEDGER.md) and [docs/research-report.md](docs/research-report.md) before proposing any method, selector, or experiment. Never revive a `REJECTED` mechanism (≥ 9 test-time selection variants have failed) under a new name without stating a distinct, falsifiable difference.
2. **Never Train on Oracle Labels**: Simulator branch rollouts (`probe_*.py`, `oracle_probe_*.py`) are strictly for post-hoc scientific diagnostics. Never feed oracle returns, simulator branch labels, or test-panel feedback into offline training or hyperparameter tuning. If a method ever uses simulator rollouts for training, declare it explicitly as *simulator-assisted*.
3. **Panel Registry Discipline**: Never touch the reserved confirmation test panel (`2_810_000+`) during development or exploratory analysis. Reserve and log every new development reset block in the Panel Registry inside `docs/research/EXPERIMENT_LEDGER.md` and create a preregistration in `docs/research/prereg/` before viewing results.
4. **Train-Only Preprocessing & Group Splits**: Observation/reward/RTG normalization, `reward_mean`, and termination `pos_weight` must be fit strictly on the `train` split. Splits must group by connected episodes / shared resets (different quality tiers of the same MuJoCo environment share initial resets).
5. **Statistical Unit = Training Seed**: Compute confidence intervals via paired bootstrap over **training-seed means** (`501–508`), conditional on the paired reset panel. Never treat episodes within one trained model as independent training runs.
6. **Frozen Snapshot Immutability**:
   - Keep `src/car_rl/talp_c11_kaggle.py` byte-compatible with v6 checkpoints if resume/verification relies on `code_fingerprint()`.
   - **Never** modify files inside `experiments/runs/*/user_outputs/`, `experiments/audits/c11_*`, or `experiments/logs/*/sources/`.
7. **Strict Claim Taxonomy**: Tag claims explicitly as `audited`, `derived`, `tested`, `exploratory`, `confirmed`, or `unsupported`. Never call ensemble `std` a confidence interval, never call `mean - kappa * std` a safety guarantee, and never compare `p10` modes without reporting **actual** edit coverage and perturbation magnitudes.

## 4. Skills Directory

- **`.agents/skills/rl-research/SKILL.md`**: 8-gate RL research workflow (positioning → hypothesis/prior art → preregistration → implementation → smoke → pilot → GO/KILL → confirmation → report/ledger). References in `references/` (`project_context.md`, `evaluation_checklist.md`) and templates in `templates/` (`PREREG.md`, `REPORT.md`, `LEDGER_ENTRY.md`).
- **`.agents/skills/rl-paper-research/SKILL.md`**: Paper readiness & novelty audit workflow, RL math verification, and experiment design (`references/novelty.md`, `references/experiments.md`, `references/talp-context.md`).
- **`.agents/skills/git-pr-workflow/SKILL.md`**: Git branching, PR preparation, merge strategy, and protected `main` rules.

## 5. Git & Pull Request Workflow

- **`main`**: Protected release branch. Never push directly to `main`; merge only via reviewed PRs upon explicit user approval.
- **`develop`**: Integration branch. All active work branches off `develop` using short-lived branches (`feat/<name>`, `fix/<name>`, `refactor/<name>`).
- **PR conventions**: Keep commits clean, check `git status` and diff before PR, run all relevant tests/verification checks, and avoid committing datasets (`*.hdf5`, `*.h5`), model weights (`*.pt`, `*.pth`, `*.ckpt`), or `*.zip` archives (see `.gitignore`).
- **Windows TLS note**: If Git for Windows `schannel` encounters a local proxy root error (`SEC_E_UNTRUSTED_ROOT`), use the sandbox-provided `GIT_SSL_CAINFO` with `git -c http.sslBackend=openssl ...` rather than disabling TLS verification.

## 6. Verification Commands

Run from repository root:

```powershell
# 1. Recompute v6 Kaggle raw return statistics (must match committed JSON byte-stably)
python -X utf8 experiments/runs/kaggle_run_c11_20261103/analyze_raw.py

# 2. Pure-NumPy diagnostic & matched-random unit tests (runs without PyTorch/MuJoCo)
python -m unittest discover -s tests -p "test_car_rl_*.py" -v

# 3. Full test suite (requires PyTorch, Gymnasium, MuJoCo, h5py, pytest)
python -m pytest tests -q

# 4. Syntax check across all Python sources
python -m compileall -q src tests kaggle docs/figures

# 5. Kaggle quickstart (GPU / Minari required; see kaggle/README.md)
python kaggle/run_talp_c11.py --profile smoke --device cpu
```
