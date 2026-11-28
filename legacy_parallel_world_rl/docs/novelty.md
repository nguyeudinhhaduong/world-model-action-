# Novelty and falsification notes

Working name: Parallel Decision-Equivalent World–Policy Learning.

No novelty or SOTA claim is made by this code release. World models, value
equivalence, latent dynamics, context-adaptive dynamics, augmentation-robust RL
and policy/world consistency all have substantial prior art. A submission must
compare the exact training graph and objective against DreamerV3, Value
Equivalence, lambda-models, CaDM and appropriate robust-RL/world-model baselines
before narrowing any contribution claim.

## Falsifiable conditions

The working hypothesis is weakened or rejected if, under matched encoder,
optimizer, environment-step budget and seeds:

- ours_full does not improve test return or sample efficiency over
  two_heads_uncoupled and policy_only;
- gating does not beat ours_no_gate on held-out conditions;
- world one-step accuracy improves without action ranking or return improving;
- actor agreement rises only because both branches converge to a wrong action;
- gains disappear with a stronger recurrent policy baseline.

Negative results must be reported. Offline BC, online fine-tuning and total
environment steps must be shown separately.
