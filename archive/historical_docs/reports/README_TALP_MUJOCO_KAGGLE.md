# TALP-MuJoCo Kaggle bundle

The current research bundle is `talp_mujoco_research_v2_2.zip`. It contains
the script, Minari dataset, log interpretation guide, and offline audit tools.

The PowerShell commands below use the reorganized local `talp_mujoco/` tree:
scripts are in `code/` and outputs in `logs/`. Inside the extracted Kaggle
bundle the scripts remain at the bundle root, so omit `code/` there and choose
an output directory under `/kaggle/working/`.

For the precision audit of the supplied 10,000-step run and the next novelty
experiment, see [TALP_PRECISION_NOVELTY_NEXT.md](TALP_PRECISION_NOVELTY_NEXT.md).
For the expanded training/evaluation logs and a symptom-to-metric guide, see
[TALP_LOG_DIAGNOSTICS.md](TALP_LOG_DIAGNOSTICS.md).
The matched 10,000-step results for legacy, transport, and closure are in
[TALP_FULL_COMPARISON_20260924.md](TALP_FULL_COMPARISON_20260924.md), including
an evaluation-only replication on 100 new environment seeds.

## Experimental closure study

The optional `closure` method uses one paired critic/model-backup score to
train proposals and select executed action prefixes. It is a **research
hypothesis**, not a verified novel algorithm or a safety certificate. Read
[TALP_CLOSURE_RESEARCH.md](TALP_CLOSURE_RESEARCH.md) before using it. Its
800-step pilot failed on one seed, while its 10,000-step three-seed study beat
the task branch within each checkpoint. The separate contribution of latent
perturbation was small, and longer factual model rollouts were unstable. In the
matched full study closure did **not** beat transport, so it remains opt-in.

The following scripts use only the logged Minari data after loading a checkpoint:

```powershell
python code/talp_support_audit.py --checkpoint logs/runs_talp_closure_full_20260924/closure_seed17.pt --out logs/runs_talp_closure_full_20260924/support_seed17.json
python code/talp_rollout_audit.py --checkpoint logs/runs_talp_closure_full_20260924/closure_seed17.pt --out logs/runs_talp_closure_full_20260924/rollout_seed17.json
python code/talp_mode_offline_audit.py --checkpoint logs/runs_talp_closure_full_20260924/closure_seed17.pt --out logs/runs_talp_closure_full_20260924/mode_audit_seed17.json
```

Their support and value scores are diagnostics, not off-policy return estimates.
The matched `legacy`, `transport`, and `closure` training scripts and study
summarizer are included for controlled comparisons. Keep MuJoCo evaluation
separate from training and parameter choice.

## Experimental v2: TALP-Transport

Research, limitations, and actual pilot results: [TALP_TRANSPORT_RESEARCH.md](TALP_TRANSPORT_RESEARCH.md).
The new variant proposes actions using latent perturbations, then checks paired
critic improvements at unperturbed online/EMA states along a discrete action path.
This is **not a safety guarantee**. In the 3-seed, 800-step pilot it did not beat
task-only; it remains opt-in. The default method is still `legacy`.

After pasting the updated Python file, explicitly select the experiment:

```python
run_kaggle_notebook(full=True, method="transport", steps=10000, log_every=100)
```

Then compare the checkpoint with its own task-only and gate ablations:

```python
main([
    "--data-root", str(DEFAULT_KAGGLE_BUNDLE_ROOT / "data_minari"),
    "compare",
    "--checkpoint", "/kaggle/working/talp_mujoco/model_transport_full.pt",
    "--episodes", "100",
    "--out", "/kaggle/working/talp_mujoco/transport_comparison.json",
])
```

`compare` runs task/mixed/fixed/endpoint/no_talp on matched environment seeds,
stores all returns, and reports paired bootstrap intervals. Those intervals are
conditional on one checkpoint, not uncertainty across training seeds. For old
legacy checkpoints use `--modes mixed fixed no_talp`; `endpoint` requires a
transport or closure checkpoint.
Task-only is a same-backbone ablation, not an independently trained BC baseline.

CLI training: `train --method transport --path-steps 4 --path-margin 0.001 --action-radius 0.5`.
The notebook helper uses method-specific filenames to preserve earlier runs:
`model_transport_full.pt` / `model_legacy_full.pt` (and `_smoke.pt`).
Closure uses `model_closure_full.pt` / `model_closure_smoke.pt`.
Old schema-2 checkpoints without a method field load as legacy.

Local reproducible pilot (use a new output directory each time):

```powershell
python code/talp_transport_experiment.py --steps 800 --episodes 20 --seeds 7 17 27 --out logs/runs_talp_transport_pilot_repeat
```

`delta_batch` in validation logs is only the difference from the preceding
stochastic training batch, not a controlled generalization gap. In transport,
the compatibility metric key `talp_sign` contains factual-gap consistency loss;
`factual_consistency_loss` provides an explicit label. Full diagnostics stay in JSONL.

This bundle contains the standalone TALP pilot and the official Minari dataset
`mujoco/invertedpendulum/medium-v0` (1,040 episodes, 99,075 transitions).

It is an executable architecture pilot, not a finished RCA-v4 or a SOTA claim.
The continuous worldview evaluates a finite candidate set because an uncountable
continuous action space cannot literally enumerate every action. The included
10-step smoke mode checks the pipeline only; its return is not an experiment.

## Paste-first research workflow

If you edit the architecture frequently, paste the complete contents of
`nghien_cuu_talp_mujoco.py` directly into a Kaggle code cell (do not add
`%%writefile`). The file detects a pasted notebook cell and loads its definitions
without trying to parse `kernel.json`. Then run in the next cell:

```python
run_kaggle_notebook(full=False)  # 10 steps, component gradients every step
```

For the actual run:

```python
run_kaggle_notebook(
    full=True,
    steps=10000,
    log_every=100,
    validation_fraction=0.1,
    validation_batches=8,
)
```

The helper defaults to
`/kaggle/input/datasets/duong125/mujico/talp_mujoco_kaggle/data_minari`.
Every logged event is printed and persisted in `model_<method>_smoke.jsonl` or
`model_<method>_full.jsonl`. JSONL separates losses, policy/mixer, decision geometry,
critic, representation, EMA, runtime, and per-module gradients.

By default, 10% of episodes are held out before training. No episode contributes
transitions to both partitions, normalization statistics are fitted on training
transitions only, and deterministic validation metrics are printed as `VAL` at
every log point. Eight validation batches keep the overhead small; set
`validation_batches=0` to evaluate the complete holdout each time. Regardless of
that setting, the final training step always evaluates the complete holdout.

## Kaggle notebook

Turn Internet on for the dependency-install cell. Kaggle extracts an uploaded
Dataset ZIP, so locate the bundle without depending on your chosen dataset slug:

```python
from pathlib import Path

SCRIPT = next(Path("/kaggle/input").rglob("talp_mujoco_kaggle/nghien_cuu_talp_mujoco.py"))
BUNDLE = SCRIPT.parent
print(BUNDLE)
```

```python
!python -m pip install -q -r "{BUNDLE / 'requirements-kaggle.txt'}"
```

If only evaluation dependencies are missing, install the exact runtime declared
by the bundled Minari metadata:

```python
%pip install -q "gymnasium==1.2.3" "mujoco==3.2.3"
```

First run a cheap integrity and training check:

```python
!python "{SCRIPT}" --data-root "{BUNDLE / 'data_minari'}" doctor
!python "{SCRIPT}" --data-root "{BUNDLE / 'data_minari'}" selftest
!python "{SCRIPT}" --data-root "{BUNDLE / 'data_minari'}" train --smoke \
    --out /kaggle/working/talp_mujoco/smoke.pt
```

Then run the actual offline training job:

```python
!python "{SCRIPT}" --data-root "{BUNDLE / 'data_minari'}" train \
    --steps 10000 --batch-size 256 --device cuda \
    --validation-fraction 0.1 --validation-batches 8 \
    --out /kaggle/working/talp_mujoco/model.pt
```

Evaluate in the recovered MuJoCo simulator:

```python
!python "{SCRIPT}" --data-root "{BUNDLE / 'data_minari'}" evaluate \
    --checkpoint /kaggle/working/talp_mujoco/model.pt \
    --episodes 20 --device cuda
```

All outputs must go under `/kaggle/working`; `/kaggle/input` is read-only.

## Reproducibility and scope

- The bundle pins the exact MuJoCo version declared by the Minari metadata.
- The script validates dimensions, finite values and action bounds before training.
- Policy/TALP gradients are stopped at the shared representation boundary.
- EMA targets, gradient clipping, atomic checkpoints and NaN guards are enabled.
- `MANIFEST_SHA256.json` detects an incomplete or changed package.

For a paper claim, add offline-RL baselines, no-TALP/no-EMA/fixed-beta ablations,
at least 3-5 paired seeds, confidence intervals, a held-out environment and an
explicit comparison against RCA-v4. Do not interpret smoke-test return as evidence.
