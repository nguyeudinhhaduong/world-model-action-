# Evaluation protocol

## Question and pre-registered comparison

Primary question: under the same model capacity, optimizer, offline update count,
online environment-transition budget, training seeds, and evaluation seeds, does
`ours_full` improve online KeyCorridor return over `policy_only` and
`two_heads_uncoupled`?

Secondary comparisons are `ours_full` versus `two_heads_naive_KL` (support and
confidence handling) and versus `ours_no_gate` (gate ablation). A paper should
state these comparisons before selecting checkpoints or inspecting test returns.

## Data and tuning boundary

- Train uses only `data/train/keycorridor_expert.npz` for offline updates.
- Validation is used to set the `ours_full` uncertainty threshold at the 80th
  percentile of factual prediction uncertainty.
- Test is never used to train or calibrate the model.
- Online evaluation uses deterministic policies and the same ordered environment
  seed list for every checkpoint.
- Checkpoint selection by test or online evaluation is not implemented and must
  not be performed manually.

## Budgets and replication

The default paper command runs five methods with five training seeds, 2,000
offline gradient updates and exactly 100,000 online environment transitions per
checkpoint. The last rollout is budget-truncated if necessary, and its final
state is bootstrapped. At least 100 fresh online episodes are evaluated for each
checkpoint. Wall-clock time and GPU type should also be recorded in a paper.

## Reported outcomes

The primary outcome is mean online return. Secondary outcomes are success rate,
return interquartile mean, behavior-cloning negative log likelihood and top-1
accuracy, value RMSE, factual latent/reward/done prediction errors, uncertainty
versus factual latent-error correlation, gate acceptance, action-support
violations, and actor/world decision agreement on supported actions.

Each checkpoint gets an episode-bootstrap 95% interval. Method summaries treat
training seeds as the replication unit. Comparisons against `ours_full` use
paired differences for matching training seeds and refuse a directional verdict
when budgets differ, fewer than three paired seeds exist, or the paired bootstrap
interval crosses zero. Full paper claims should still use at least five seeds and
report all runs, including failures.

## Interpretation limits

Expert demonstrations reveal only the action actually taken. Therefore the code
does not report counterfactual action accuracy. Actor/world agreement is a
diagnostic, not proof that either branch ranks actions correctly. Strong done
accuracy is interpreted together with done prevalence and Brier/BCE because
terminal transitions are rare.

This suite evaluates only the core KeyCorridor decision-coupling hypothesis. The
auxiliary Memory and CartPole files are packaged, but observation-shift and
physics-shift adapters are not yet trained by this implementation. Those two
hypotheses remain unevaluated and cannot support paper claims from this code.

## Commands

Smoke-test all paths:

    python parallel_world_rl.py study --smoke --device cpu --out runs/eval_smoke

Matched-budget study:

    python parallel_world_rl.py study \
      --methods policy_only two_heads_uncoupled two_heads_naive_KL ours_full ours_no_gate \
      --seeds 0 1 2 3 4 --offline-steps 2000 --online-steps 100000 \
      --eval-episodes 100 --out runs/paper_study

Re-evaluate existing checkpoints without retraining:

    python parallel_world_rl.py evaluate-suite \
      --checkpoint-dir runs/paper_study/checkpoints \
      --processed-root data/processed --episodes 100 \
      --out runs/paper_study/evaluation
