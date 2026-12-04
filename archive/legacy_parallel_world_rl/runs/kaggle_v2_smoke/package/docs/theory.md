# Theory scope

Let the POMDP history be H_t and let the observation encoder plus GRU produce
belief-like state h_t. The actor outputs pi(a | h_t). In a separate forward
branch the world head receives explicit queries a and predicts h-prime, reward,
termination and an uncertainty proxy.

The training-only estimate is

    Q_W(h,a) = r_hat(h,a) + gamma (1 - d_hat(h,a)) V_target(h-prime_a).

The actor does not call the world head at inference. Real environment rewards
supervise online A2C and are never replaced by model rewards.

## Basic performance bound

Suppose, on the target support, Q_W uniformly approximates the relevant Q star
within epsilon and the actor is delta-greedy with respect to Q_W. Under the
usual discounted-return and coverage assumptions, a standard approximate-greedy
argument gives a value/regret scale no larger than

    (2 epsilon + delta) / (1 - gamma).

This is not presented as a new theorem. It does not hold automatically under
distribution shift, poor action coverage, miscalibrated gating or an invalid
belief-state approximation.

The proposed empirical decomposition

    epsilon approximately epsilon_obs + epsilon_dyn + epsilon_model

is a hypothesis to test, not a proved identity. This first package validates the
model/data plumbing only; observation-style and physics-context terms are not
yet experimentally identified.
