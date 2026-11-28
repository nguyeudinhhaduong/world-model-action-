# TALP: precision and novelty after the seed-7 full run

Date: 2026-09-24. Status: research plan, not a performance or originality claim.

## What the supplied logs establish

The 10,000-step legacy checkpoint was evaluated on 100 matched simulator seeds:

| Policy | Mean return | Episode SD | Mean beta |
|---|---:|---:|---:|
| Task-only | 119.61 | 16.71 | 0 |
| No-TALP | 120.39 | 12.67 | 0.0384 |
| Mixed | 121.28 | 13.21 | 0.0387 |

The paired mixed minus task difference is +1.67 (83 wins, 6 ties, 11 losses). A
50,000-resample episode bootstrap gives a 95% interval of about [+0.32, +2.89].
Its worst observed episode difference is -32, and its worst-decile mean paired
difference is -13.1. Mixed minus no-TALP is +0.89
(74 wins, 26 ties, zero losses), with an episode bootstrap interval of about
[+0.75, +1.04]. These intervals condition on **one trained checkpoint**.

The existing 800-step, three-training-seed pilot is a warning against generalizing
the full-run result: legacy mixed averaged 106.13 versus task-only 124.85;
transport mixed averaged 114.67 versus task-only 125.12. The runs differ in
training length, so they do not estimate full-run performance across seeds. They
do show that the present intervention can fail badly during training.

`gap_sign_agreement=1` is agreement among correlated learned estimators. The
legacy code does not evaluate a real transition for the candidate action at that
point, and its `selected_factual_gap` is zero by construction. Neither is a
counterfactual accuracy measure. The current dynamics/reward/done heads are
trained on factual transitions, but the action selector does not actually query
those heads when proposing or accepting an action. This weakens a claim that the
world model itself improves decisions.

## Candidate contribution: intervention-level falsification

Test a *falsification-first* controller on top of the existing task action `a0`:

1. Produce a bounded candidate `a1`. Independently trained dynamics models
   predict the next latent state, reward, and termination for the path actions
   `a(beta) = a0 + beta(a1-a0)`.
2. Evaluate each candidate with a critic difference and a one-step model/value
   consistency check. Compare its state-action location with the behavior data;
   reject actions outside a predeclared support radius.
3. Use **episode-cross-fitted factual residuals** to scale the model error veto.
   For each fold, residuals come from models that did not train on that fold.
   The veto can identify unreliable regions; these residuals do **not** bound
   counterfactual Q error outside behavior support.
4. Select the longest path prefix that passes all checks. Otherwise return
   exactly `a0`. Freeze thresholds on an episode-level calibration split before
   final simulator evaluation.

This is a hypothesis about *when* model proposals help. It is more specific than
two branches, an ensemble, or a generic uncertainty penalty. The testable claim
is that independently checked factual model errors reduce intervention regret at
matched intervention coverage, including where all critics agree. Do not call it
safe policy improvement or SOTA without the required evidence.

## Exact experiment to run next

1. Lock one offline train/calibration split by episode. Train task-only, legacy,
   transport, and the new controller with the same data and compute budget.
2. Use at least five training seeds. Keep simulator rollouts out of hyperparameter
   choice for the pure-offline experiment. Freeze candidate checkpoints and gate
   thresholds before evaluating on at least 100 matched simulator seeds per run.
3. Report raw return, paired difference against task-only and no-TALP, lower-tail
   mean of paired differences, intervention fraction, beta distribution, and
   return versus intervention coverage. Use training seed as the independent unit
   for the headline uncertainty interval; show episode intervals only as
   conditional diagnostics.
4. Ablate the factual-error veto, support veto, critic check, and cross-fitting.
   At equal coverage, the new gate must reduce loss fraction and lower-tail harm;
   higher average return alone can hide rare large failures.
5. Evaluate the same locked protocol on multiple offline control datasets and
   independently trained BC, IQL, TD3+BC, and ReBRAC baselines before making a
   competitive-performance claim.

The current comparison code now records intervention fraction, beta quantiles,
paired loss fraction, and worst-decile paired difference. A `mixed_versus_no_talp`
entry makes the TALP component comparison explicit. `accepted_critic_gap_mean`
is named for its actual source and is not a measured simulator advantage.

## Closest prior work to distinguish

- [SPIBB](https://proceedings.mlr.press/v97/laroche19a.html): baseline fallback
  for batch policy improvement.
- [MOBILE](https://proceedings.mlr.press/v202/sun23q.html): model-Bellman
  inconsistency in offline RL.
- [Decision-Point Guided Safe Policy Improvement](https://proceedings.mlr.press/v258/sharma25a.html):
  selective decision points for policy improvement.
- [Learning to Trust Bellman Updates](https://proceedings.mlr.press/v267/luo25p.html):
  state-adaptive selectivity in offline RL.
- [Conformal Off-Policy Prediction](https://proceedings.mlr.press/v206/zhang23c.html):
  off-policy uncertainty; its assumptions do not transfer automatically to a
  deterministic candidate-action gate.

Originality requires a fuller literature review and positive ablation results.
