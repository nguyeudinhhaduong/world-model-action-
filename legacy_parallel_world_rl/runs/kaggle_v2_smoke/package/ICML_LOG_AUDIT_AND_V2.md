# Log audit and evidence-transport v2

Date: 2026-09-13

## Status

This document records what the supplied seed-0 log supports, what it does not
support, and the code changes made after the audit. The working method remains
an empirical pilot. It is not labeled SOTA, certified, or guaranteed to be
accepted at ICML.

The exact pre-change pipeline is preserved at
`backups/parallel_world_rl_sdo_pilot_20260913.py`. Its SHA-256 is
`DAD2DCFC14E5A3E0C1842561660202D66CB59C6F5D6859D4D8154BE721B7842B`.

## What the supplied log says

All three runs used seed 0, 500 offline updates, 20,000 online environment
transitions, batch size 8, learning rate 3e-4, and BC replay weight 0.5.

| Method | Eval return | Eval success | Eval IQM | Online updates | Demo transitions |
|---|---:|---:|---:|---:|---:|
| policy_only | 0.4810 | 0.65 | 0.5637 | 159 | 79,778 |
| ours_full | 0.5202 | 0.65 | 0.6223 | 145 | 72,952 |
| sdo_pilot | 0.6427 | 0.80 | 0.7970 | 154 | 77,385 |

The SDO point estimate is better by 0.1617 return versus `policy_only` and
0.1225 versus `ours_full`. The evaluation uses only 20 paired environment
seeds and one training seed. A paired episode bootstrap computed during the
audit gives intervals of approximately [-0.020, 0.344] and [-0.071, 0.319],
respectively. Both include zero. Episodes from one trained model are not
independent training replications.

The most important negative diagnostic is uncertainty quality. SDO factual
uncertainty/error correlation is -0.043 on test and -0.051 on validation,
whereas `ours_full` is approximately 0.444 and 0.449. SDO also has worse
factual latent MSE (0.141 versus 0.087) and reward RMSE (0.0486 versus 0.0377).
The result is therefore a promising policy outcome, not evidence that the old
ensemble interval identifies trustworthy counterfactual action order.

The old evaluator marked budgets unmatched because it compared derived counts
such as completed episodes, optimizer updates, and replayed transitions as if
they were configured budgets. Environment access was matched, but the
policy-dependent update schedule remains a real confound and must be reported.

## Changes implemented after the audit

1. The ensemble now receives independent Poisson bootstrap weights at whole
   episode level. Padding cannot split an episode across members. This creates
   actual resampling diversity instead of training every head on exactly the
   same empirical batch.
2. Probability transport now solves the stated single-budget linear program.
   For every source action it finds the destination with the largest empirical
   lower gap, ranks sources by that gap, and spends the mass budget greedily.
   The previous proportional allocation could waste mass on weaker edges.
3. Training logs now expose `sdo_lower_bound_surrogate_gain` in addition to
   moved mass, source eligibility, and the best lower gap. These quantities can
   falsify the mechanism: a return improvement with zero useful transport is
   not evidence for the proposed explanation.
4. SDO checkpoints now include a schema version and the frozen reference model
   state. This makes the teacher used during training recoverable for later
   diagnostics and resumption work.
5. Evaluation distinguishes configured resource budgets from policy-dependent
   realized update counts. A comparison can have matched environment access
   while still declaring unequal update schedules.
6. A separate `pairwise_sdo` method now clones the current simulator state,
   forces an alternative and the actor action in two branches, and continues
   both with the same frozen deterministic reference policy. Their truncated
   discounted returns include a reference-value tail bootstrap. A direct Huber
   gap loss trains each world member, with independent bootstrap weights over
   queries. Actor interaction steps, branch steps, and query count are logged
   separately.
7. `pairwise_query_control` performs the same paired branch queries and pays
   the same simulator cost while disabling the paired-gap loss. It is the
   direct access-matched control for testing whether the labels help.

The updated pipeline compiles, passes 19 self-tests, validates all primary and
auxiliary data, and completes an end-to-end CPU smoke study on the real
processed KeyCorridor data. In that study, `pairwise_query_control` and
`pairwise_sdo` each used 32 actor steps, 4 paired queries, and 32 branch steps.
The smoke run is a wiring test and has no scientific performance meaning.

## Defensible research claim

A narrow claim worth testing is:

> Episode-bootstrap uncertainty over paired action gaps, combined with a
> bounded lower-gap transport update, improves sample efficiency over absolute
> value alignment and reference-policy regularization at matched simulator and
> optimization budgets.

This claim is adjacent to value-equivalent and policy-aware model learning, and
to safe policy improvement with baseline bootstrapping. The potentially useful
distinction is the learned object and its use: uncertainty is estimated on the
same-member difference between two action scores, and the policy consumes it
through a bounded mass-transport problem. Transport terminology alone is not a
novel contribution.

Relevant prior work that must be treated explicitly:

- Value Equivalence: https://arxiv.org/abs/2011.03506
- Policy-Aware Model Learning: https://arxiv.org/abs/2003.00030
- SPIBB: https://arxiv.org/abs/1712.06924
- Soft-SPIBB: https://arxiv.org/abs/1907.05079
- CQL: https://arxiv.org/abs/2006.04779
- IQL: https://arxiv.org/abs/2110.06169
- MOPO: https://arxiv.org/abs/2005.13239

## Work still required before an ICML-strength claim

The current expert dataset observes only factual actions. `pairwise_sdo` now
creates counterfactual labels through cloned simulator branches, but they are
empirical truncated-return targets rather than calibrated confidence bounds.
Branch transitions are reported separately and must be charged to the resource
ledger in every paper comparison. The next central work is calibration on an
independent set of paired queries and a matched allocation protocol for methods
that do not consume branch queries.

The decisive experiment should include:

- paired-gap supervision versus factual-only SDO;
- paired-gap intervals versus separate absolute-Q intervals;
- a reference-KL-only control to isolate protection against forgetting;
- `rho=0`, random/shuffled gaps, no-bootstrap, no-uncertainty, and oracle-gap
  ablations;
- fixed rollout/update scheduling and a fixed number of demonstration tokens
  per update;
- 5-10 independent training seeds and about 200 paired evaluation episodes per
  checkpoint;
- calibration coverage, selective risk, accepted-edge precision, transport
  mass, distillation error, sample efficiency, return, success, and IQM;
- at least one partial-observation extrapolation task and one dynamics-shift
  task if those axes appear in the paper claim.

If paired-gap supervision does not improve accepted-edge precision or if the
gain vanishes against reference-KL-only, the proposed mechanism is not
supported even if one seed obtains a higher return.

## Reproduction commands

Run the built-in checks:

```bash
python parallel_world_rl.py selftest
```

Run a wiring smoke test:

```bash
python parallel_world_rl.py train --method sdo_pilot --smoke --device cpu \
  --processed-root data/processed --out runs/icml_v2_smoke
```

Exercise the paired simulator path with a cheap diagnostic horizon:

```bash
python parallel_world_rl.py train --method pairwise_sdo --smoke --device cpu \
  --processed-root data/processed --out runs/pairwise_sdo_smoke \
  --gap-query-rate 0.25 --gap-rollout-horizon 4
```

Run the access-matched pairwise comparison:

```bash
python parallel_world_rl.py study --smoke --device cpu \
  --methods pairwise_query_control pairwise_sdo \
  --processed-root data/processed --out runs/query_matched_smoke \
  --gap-query-rate 0.1 --gap-rollout-horizon 4
```

The next full study must rerun every baseline on this code revision. Historical
seed-0 checkpoints are not valid controls for the revised ensemble and
transport solver.
