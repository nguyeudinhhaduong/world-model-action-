"""Bất biến khoa học: pairing, finite horizon, identity telescoping và label isolation."""
import copy

import torch

import talp10_pro as pro
from talp10_bellman_defect import PairedBellmanDefect, aggregate, choices
from test_talp10_pro import small_data


def build(depth=4):
    data, cfg = small_data()
    model = pro.TALPPro(data, cfg).requires_grad_(False)
    return data, cfg, model, PairedBellmanDefect(model, data, depth)


def inputs(data, model):
    return data.obs[:3][None].expand(model.S, -1, -1), data.tau[:3][None].expand(model.S, -1)


def test_depth_one_reproduces_original_world_critic_gate():
    data, cfg, model, method = build(1)
    obs, tau = inputs(data, model); scores = method.scores(obs, tau, trace=True)
    cand = scores["candidates"]; S, N, C, _ = cand.shape
    j = model.score_members(obs[:, :, None].expand(S, N, C, model.d).reshape(S, N*C, model.d),
                            cand.reshape(S, N*C, model.a), tau[:, :, None].expand(S, N, C).reshape(S, N*C))
    j = j.view(S, model.E, N, C)
    delta = j-j[..., :1]
    expected = delta.mean(1)-model.kappa*delta.std(1, unbiased=False)
    torch.testing.assert_close(scores["guard"], expected, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(scores["defect"], scores["one_min"], rtol=0, atol=0)


def test_expansion_difference_equals_survival_weighted_paired_residual_sum():
    data, _, model, method = build(4)
    obs, tau = inputs(data, model)
    scores = method.scores(obs, tau, trace=True)
    difference = scores["expansions"][-1]-scores["expansions"][0]
    torch.testing.assert_close(difference, scores["telescoping_terms"].sum(0), atol=1e-5, rtol=1e-5)
    # Phạt đối xứng luôn <= chỉ kiểm tra đồng thuận hai horizon.
    assert (scores["defect"] <= scores["horizon_min"]+1e-6).all()
    assert (scores["horizon_min"] <= scores["one_min"]+1e-6).all()
    assert (scores["horizon_min"] <= scores["deep_min"]+1e-6).all()


def test_identical_candidates_cancel_and_last_step_has_no_tail_defect():
    data, _, model, method = build()
    obs, tau = inputs(data, model)
    base = model.heads(obs).mean(1)
    same = base[:, :, None].expand(-1, -1, 16, -1)
    scores = method.scores(obs, tau, same)
    for key in ("guard", "one_min", "deep_min", "horizon_min", "defect", "abs_defect"):
        torch.testing.assert_close(scores[key], torch.zeros_like(scores[key]), rtol=0, atol=0)
    for horizon in (0, 1):
        scores = method.scores(obs, torch.full_like(tau, horizon))
        torch.testing.assert_close(scores["abs_defect"], torch.zeros_like(scores["abs_defect"]), rtol=0, atol=0)
        torch.testing.assert_close(scores["one_min"], scores["defect"], rtol=0, atol=0)
        if horizon == 0:
            torch.testing.assert_close(scores["defect"], torch.zeros_like(scores["defect"]), rtol=0, atol=0)


def test_positive_rollout_drift_is_penalized_even_when_both_horizons_agree():
    one = torch.tensor([0., 2.]).view(1, 1, 1, 2, 1).expand(1, 2, 1, 2, 2)
    deep = one*3
    scores = aggregate(one, deep, .5)
    assert choices(scores, "horizon_min_p10")[0].item() == 1
    assert choices(scores, "defect_p10")[0].item() == 0
    # Là stress penalty, không chứng minh true advantage của action đó âm.


def test_method_ignores_holdout_labels_and_leaves_model_parameters_unchanged():
    data, _, model, method = build()
    obs, tau = inputs(data, model); before = method.scores(obs, tau)
    state = copy.deepcopy(model.state_dict())
    changed = copy.deepcopy(data)
    for field in ("rew", "rtg", "done", "nxt", "act"):
        getattr(changed, field)[changed.indices["validation"]] = 1e8
        getattr(changed, field)[changed.indices["test"]] = -1e8
    after = PairedBellmanDefect(model, changed, 4).scores(obs, tau)
    for key in before:
        torch.testing.assert_close(before[key], after[key], rtol=0, atol=0)
    for key in state:
        torch.testing.assert_close(state[key], model.state_dict()[key], rtol=0, atol=0)


def test_perfect_model_internal_consistency_does_not_certify_true_action_ranking():
    # MDP một state, baseline reward=0. Learned models cùng gán reward(action1)=+1,
    # true world reward(action1)=-1. Q của baseline=0 ở mọi horizon nên expansion
    # một edit rồi baseline có D_1=D_4=+1 trong learned model, dù true gain=-1.
    one = torch.tensor([0., 1.]).view(1, 1, 1, 2, 1).expand(1, 4, 1, 2, 2)
    scores = aggregate(one, one.clone(), .5)
    selected, predicted_gain = choices(scores, "defect_p10")
    true_advantage = torch.tensor([0., -1.])[selected]
    assert selected.item() == 1 and predicted_gain.item() == 1
    assert scores["abs_defect"].count_nonzero() == 0 and true_advantage.item() == -1
