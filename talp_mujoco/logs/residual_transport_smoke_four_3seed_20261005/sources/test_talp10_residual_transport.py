"""Checks for scenario pairing, calibration isolation and simulator restoration."""
import copy

import gymnasium as gym
import numpy as np
import pytest
import torch

import talp10_pro as pro
from talp10_residual_transport import ResidualTransport, restore, select_positive, snapshot
from test_talp10_pro import small_data


def build():
    data, cfg = small_data()
    data.split = {"split_seed": cfg["split_seed"]}
    model = pro.TALPPro(data, cfg)
    model.requires_grad_(False)
    return data, cfg, model


def test_nominal_paired_gate_matches_unchanged_pro_and_scenario_min_is_lower():
    data, cfg, model = build()
    method = ResidualTransport(model, data, size=6, neighbors=3)
    obs = data.obs[:3][None].expand(model.S, -1, -1)
    tau = data.tau[:3][None].expand(model.S, -1)
    scores = method.scores(obs, tau)
    cand = scores["candidates"]
    S, N, C, _ = cand.shape
    j = model.score_members(obs[:, :, None].expand(S, N, C, model.d).reshape(S, N*C, model.d),
                            cand.reshape(S, N*C, model.a), tau[:, :, None].expand(S, N, C).reshape(S, N*C))
    old_choice, old_gain = pro.paired_gate(j.view(S, model.E, N, C), cfg["kappa"], cfg["gate_margin"])
    choice, gain = select_positive(scores["old_proxy"] - cfg["gate_margin"])
    torch.testing.assert_close(choice, old_choice)
    torch.testing.assert_close(gain, old_gain, atol=1e-5, rtol=1e-5)
    assert torch.all(scores["transport_min"] <= scores["joint_min"] + 1e-6)
    for key in ("old_proxy", "joint_min", "transport_min", "transport_mean", "direct_q"):
        assert torch.isfinite(scores[key]).all()
        torch.testing.assert_close(scores[key][..., 0], torch.zeros_like(scores[key][..., 0]))


def test_bank_uses_only_declared_offline_calibration_and_not_test_labels():
    data, cfg, model = build()
    first = ResidualTransport(model, data, 6, 3)
    changed = copy.deepcopy(data)
    for field in ("obs", "nxt", "act", "rew", "rtg", "done"):
        getattr(changed, field)[data.indices["test"]] = 1e6
    second = ResidualTransport(model, changed, 6, 3)
    np.testing.assert_array_equal(first.indices, second.indices)
    assert set(first.indices) <= set(data.indices["validation"])
    torch.testing.assert_close(first.errors, second.errors, rtol=0, atol=0)
    altered_calibration = copy.deepcopy(data)
    altered_calibration.nxt[data.indices["validation"]] += .5
    third = ResidualTransport(model, altered_calibration, 6, 3)
    torch.testing.assert_close(third.errors, first.errors+.5)


def test_identical_candidate_pairs_cancel_even_with_nonzero_errors():
    data, cfg, model = build()
    method = ResidualTransport(model, data, 6, 3)
    model.candidates = lambda obs, base, tau: base[:, :, None].expand(-1, -1, cfg["candidates"], -1)
    scores = method.scores(data.obs[:3][None].expand(model.S, -1, -1), data.tau[:3][None].expand(model.S, -1))
    for key in ("old_proxy", "joint_min", "transport_min", "transport_mean", "direct_q"):
        torch.testing.assert_close(scores[key], torch.zeros_like(scores[key]), atol=1e-6, rtol=0)


def test_last_step_scenario_cannot_introduce_continuation_value():
    data, cfg, model = build()
    method = ResidualTransport(model, data, 6, 3)
    obs = data.obs[:3][None].expand(model.S, -1, -1)
    scores = method.scores(obs, torch.ones(model.S, 3))
    torch.testing.assert_close(scores["continuation_delta"], torch.zeros_like(scores["continuation_delta"]))
    torch.testing.assert_close(scores["transport_min"], scores["joint_min"])


def test_shared_error_can_flip_nonlinear_value_difference():
    # V(x) = x^2: candidate 1 versus baseline 0 has +1 nominal gain,
    # but a common additive error -1 changes the gain to -1.
    candidate, baseline = torch.tensor(1.), torch.tensor(0.)
    nominal = candidate.square()-baseline.square()
    shifted = (candidate-1).square()-(baseline-1).square()
    assert nominal > 0 and shifted < 0
    chosen, gain = select_positive(torch.tensor([[0., min(nominal, shifted)]]))
    assert chosen.item() == 0 and gain.item() == 0


@pytest.mark.parametrize("env_id", ["Hopper-v5", "Walker2d-v5", "HalfCheetah-v5", "Ant-v5"])
def test_full_physics_snapshot_replays_branch_and_time_limit(env_id):
    env = gym.make(env_id, max_episode_steps=8)
    try:
        env.reset(seed=4810000)
        action = np.linspace(-.1, .1, env.action_space.shape[0], dtype=np.float32)
        env.step(action)
        saved = snapshot(env)
        before = env.step(action)
        restore(env, saved)
        again = env.step(action)
        np.testing.assert_allclose(before[0], again[0], rtol=0, atol=1e-10)
        assert before[1] == pytest.approx(again[1], rel=0, abs=1e-10)
        assert before[2:4] == again[2:4]
        assert env._elapsed_steps == 2
    finally:
        env.close()
