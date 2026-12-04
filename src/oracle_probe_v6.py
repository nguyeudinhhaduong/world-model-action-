# -*- coding: utf-8 -*-
"""Locked-bank oracle counterfactual ranking diagnostic & matched-random control for TALP-C11 v6.

Scientific invariant: simulator branch rollouts are strictly for post-hoc diagnostics.
Oracle returns and simulator branch labels are NEVER fed into training or tuning.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import matched_random as mr  # noqa: E402
import ranking_metrics as rm  # noqa: E402

DEFAULT_DATASETS = ("hopper-medium", "hopper-expert", "walker2d-medium")
DEFAULT_RESET_SEED0 = 16_810_000
DEFAULT_STAGES = (20, 150, 350)
PROPOSAL_BANK_INDEX = 4  # Index of beta=1.0 proposal in C11Model.candidates(): [base, b=0.25, 0.5, 0.75, 1.0, ...]


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def stage_label(step_t: int) -> str:
    if step_t < 100:
        return "early"
    if step_t < 300:
        return "mid"
    return "late"


def resolve_source_snapshot(checkpoint_dir: Path, explicit_source: Path | None) -> Path:
    if explicit_source is not None:
        return explicit_source.resolve()
    snap = checkpoint_dir / "talp_c11_source.py"
    if snap.is_file():
        return snap.resolve()
    return (HERE / "talp_c11_kaggle.py").resolve()


def build_protocol_dict(args: argparse.Namespace, source_path: Path) -> dict[str, Any]:
    resets = list(range(args.reset_seed0, args.reset_seed0 + args.num_resets))
    return {
        "protocol_name": "car_rl_v6_locked_bank_oracle_diagnostic",
        "prereg_doc": "docs/prereg/PREREG_CAR_RL_V6_ORACLE_DIAGNOSTIC_20261204.md",
        "claim_status": "exploratory; diagnostic on development panel (not confirmation)",
        "oracle_labels_used_for_training": False,
        "test_panel_untouched": "2_810_000+",
        "datasets": list(args.datasets),
        "checkpoint_dir": str(args.checkpoint_dir),
        "data_root": None if args.data_root is None else str(args.data_root),
        "out_dir": str(args.out_dir),
        "source_snapshot": str(source_path),
        "source_sha256": file_sha256(source_path) if source_path.is_file() else None,
        "probe_sha256": file_sha256(Path(__file__)),
        "reset_seed0": int(args.reset_seed0),
        "num_resets": int(args.num_resets),
        "reset_seeds": resets,
        "stages": [int(t) for t in args.stages],
        "stage_labels": {str(t): stage_label(int(t)) for t in args.stages},
        "selectors": [
            "direct_q",
            "proposal",
            "model_mean",
            "guard",
            "world_critic_joint",
            "random_bank_expected",
            "random_bank_draw",
            "oracle_best",
        ],
        "run_closed_loop_matched_random": bool(args.run_closed_loop_matched_random),
        "closed_loop_modes": (
            [
                "task",
                "bc_ensemble",
                "proposal_p10",
                "guard_p10",
                "random_matched_uniform_p10",
                "random_matched_norm_p10",
            ]
            if args.run_closed_loop_matched_random
            else []
        ),
    }


def _load_c11_module(source_path: Path, device_arg: str):
    """Lazily import frozen C11 source module alongside PyTorch/Gymnasium/MuJoCo."""
    os.environ["TALP_C11_AUTORUN"] = "0"
    if not os.environ.get("TALP_C11_CFG"):
        os.environ["TALP_C11_CFG"] = json.dumps(
            {"windows_no_wmi": sys.platform == "win32", "auto_install": False}
        )
    spec = importlib.util.spec_from_file_location("car_rl_frozen_c11", source_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load C11 source from {source_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    mod.torch.set_num_threads(2)
    if device_arg == "cuda":
        if not mod.torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        dev = mod.torch.device("cuda")
    elif device_arg == "cpu":
        dev = mod.torch.device("cpu")
    else:
        dev = mod.torch.device("cuda" if mod.torch.cuda.is_available() else "cpu")
    return mod, dev


def snapshot_env(env) -> dict[str, Any]:
    """Capture native MuJoCo MjData, wrapper step counters, and numpy RNG state."""
    u = env.unwrapped
    wrappers = []
    w = env
    while w is not u:
        wrappers.append(
            {
                key: copy.deepcopy(value)
                for key, value in vars(w).items()
                if key in ("_elapsed_steps", "_has_reset", "_checked_reset", "_checked_step")
            }
        )
        w = w.env
    return {
        "data": copy.copy(u.data),
        "wrappers": wrappers,
        "rng": copy.deepcopy(u.np_random.bit_generator.state),
    }


def restore_env(env, state: dict[str, Any]) -> None:
    """Restore native MuJoCo MjData, wrapper counters, and numpy RNG state."""
    u = env.unwrapped
    u.data = copy.copy(state["data"])
    u.np_random.bit_generator.state = copy.deepcopy(state["rng"])
    w = env
    for values in state["wrappers"]:
        for key, value in values.items():
            setattr(w, key, copy.deepcopy(value))
        w = w.env


def _probe_single_dataset(
    c,
    dev,
    name: str,
    checkpoint_dir: Path,
    data_root: Path,
    reset_seeds: list[int],
    stages: list[int],
    run_closed_loop: bool,
) -> dict[str, Any]:
    np_mod, torch, gym = c.np, c.torch, c.gym
    cp_path = checkpoint_dir / f"{name}.pt"
    if not cp_path.is_file():
        raise FileNotFoundError(f"Missing v6 checkpoint: {cp_path}")
    cp = torch.load(cp_path, map_location=dev, weights_only=False)
    if cp.get("phase") != "complete":
        raise ValueError(f"Checkpoint incomplete for {name}: phase={cp.get('phase')}")

    cfg = copy.deepcopy(cp["cfg"])
    if cfg.get("anchor") != "head0":
        raise ValueError(f"Expected anchor='head0' matching FQE target, got {cfg.get('anchor')}")
    # Ensure data loader reads from discovered root without altering split/model config
    D = c.load_data(name, cfg, data_root, dev)
    if D.provenance != cp.get("data_provenance"):
        raise ValueError(f"Data provenance mismatch for {name}")

    m = c.C11Model(D, cfg).to(dev)
    m.load_state_dict(cp["model"], strict=True)
    m.requires_grad_(False).eval()

    sorted_stages = sorted(int(t) for t in stages)
    max_stage = max(sorted_stages)
    C = int(cfg["candidates"])
    S = int(m.S)
    mu_raw = float(m.reward_mean.detach().cpu().item())

    def make_env():
        return gym.make(D.spec["id"], max_episode_steps=D.t_max, **D.spec.get("kwargs", {}))

    def normal_obs(obs_arr: np.ndarray):
        t_obs = torch.as_tensor(np.asarray(obs_arr, dtype=np.float32), device=dev)
        mean = torch.as_tensor(D.obs_mean, device=dev)
        std = torch.as_tensor(D.obs_std, device=dev)
        return ((t_obs - mean) / std).clamp(-20, 20)

    def physical_act(act_t):
        act_np = act_t.detach().double().cpu().numpy()
        return (D.low + 0.5 * (act_np + 1.0) * (D.high - D.low)).astype(np.float32)

    refs = [make_env() for _ in range(S)]
    branches = [make_env() for _ in range(S * C)]
    rows: list[dict[str, Any]] = []
    bitwise_checks = 0

    try:
        with torch.no_grad():
            for reset_seed in reset_seeds:
                obs = np.stack([e.reset(seed=int(reset_seed))[0] for e in refs]).astype(np.float32)
                active = np.ones(S, dtype=bool)
                stage_set = set(sorted_stages)

                for step_t in range(max_stage + 1):
                    if not active.any():
                        break
                    if step_t in stage_set:
                        states = [snapshot_env(e) if active[s] else None for s, e in enumerate(refs)]
                        o = normal_obs(obs).view(S, 1, -1)
                        tau = torch.full((S, 1), float(D.t_max - step_t), device=dev)
                        # Freeze candidate bank BEFORE inspecting any oracle rollouts.
                        bank = m.candidates(o, m.base(o), tau)[:, 0]  # [S, C, a]
                        bank_np = bank.detach().cpu().numpy()
                        base_np = bank_np[:, 0, :]

                        for s in np.flatnonzero(active):
                            for k in range(C):
                                branches[s * C + k].reset(seed=int(reset_seed))
                                restore_env(branches[s * C + k], states[s])
                            a0_phys = physical_act(bank[s : s + 1, 0])[0]
                            out_a = branches[s * C].step(a0_phys)
                            restore_env(branches[s * C], states[s])
                            out_b = branches[s * C].step(a0_phys)
                            np.testing.assert_array_equal(out_a[0], out_b[0])
                            if out_a[1:4] != out_b[1:4]:
                                raise AssertionError(f"Non-deterministic restoration on {name} seed_idx={s} t={step_t}")
                            restore_env(branches[s * C], states[s])
                            bitwise_checks += 1

                        b_obs = np.repeat(obs[:, None, :], C, axis=1)
                        b_alive = np.repeat(active[:, None], C, axis=1)
                        returns = np.zeros((S, C), dtype=np.float64)
                        lengths = np.zeros((S, C), dtype=np.int64)
                        true_L = np.zeros((S, C), dtype=np.float64)
                        true_U = np.zeros((S, C), dtype=np.float64)
                        first_reward = np.zeros((S, C), dtype=np.float32)
                        first_done = np.zeros((S, C), dtype=np.float32)
                        first_next = np.zeros((S, C, m.d), dtype=np.float32)

                        for roll_t in range(step_t, D.t_max):
                            if not b_alive.any():
                                break
                            if roll_t == step_t:
                                act_t = bank
                            else:
                                act_t = m.base(normal_obs(b_obs))
                            phys = physical_act(act_t)
                            disc = float(m.gamma ** (roll_t - step_t))
                            for s, k in zip(*np.nonzero(b_alive)):
                                ob, rew, te, tr, _ = branches[s * C + k].step(phys[s, k])
                                b_obs[s, k] = ob
                                returns[s, k] += disc * float(rew)
                                lengths[s, k] += 1
                                true_L[s, k] += disc
                                true_U[s, k] += disc * (float(rew) - mu_raw) / D.vs
                                if roll_t == step_t:
                                    first_reward[s, k] = float(rew)
                                    first_done[s, k] = float(int(te))
                                    first_next[s, k] = normal_obs(ob).detach().cpu().numpy()
                                if te or tr:
                                    b_alive[s, k] = False

                        oc = o.expand(S, C, m.d)
                        tc = tau.expand(S, C)
                        qm_raw = m.q_members(oc, bank, tc) * D.vs
                        direct_delta = (qm_raw.mean(1) - qm_raw.mean(1)[:, :1]).detach().cpu().numpy()

                        score_w = m.score_members(oc, bank, tc)  # [S, E, C] raw units
                        delta_w = score_w - score_w[:, :, :1]
                        model_mean_delta = delta_w.mean(1).detach().cpu().numpy()
                        guard_delta = (
                            delta_w.mean(1) - cfg["kappa"] * delta_w.std(1, unbiased=False)
                        ).detach().cpu().numpy()

                        nx, r_norm, lg = m.world_out(oc, bank)  # [S, E, C, d], [S, E, C], [S, E, C]
                        tn = (tc - 1).clamp(min=0).unsqueeze(1).expand(S, m.E, C)
                        nx_flat = nx.reshape(S, m.E * C, m.d)
                        tn_flat = tn.reshape(S, m.E * C)
                        an_flat = m.base(nx_flat)
                        v_members = m.q_members(nx_flat, an_flat, tn_flat).view(S, 2, m.E, C)
                        p_alive_w = (1.0 - torch.sigmoid(lg)).unsqueeze(1)
                        score_wc = (
                            r_norm.unsqueeze(1) * m.rs + m.gamma * p_alive_w * v_members * D.vs
                        ).reshape(S, 2 * m.E, C)
                        delta_wc = score_wc - score_wc[:, :, :1]
                        joint_delta = (
                            delta_wc.mean(1) - cfg["kappa"] * delta_wc.std(1, unbiased=False)
                        ).detach().cpu().numpy()

                        next_t = torch.as_tensor(first_next, device=dev)
                        rew_t = torch.as_tensor(first_reward, device=dev)
                        done_t = torch.as_tensor(first_done, device=dev)
                        tn_real = (tc - 1).clamp(min=0)
                        real_q = rew_t + m.gamma * (1.0 - done_t) * m.value(next_t, tn_real) * D.vs
                        real_delta = (real_q - real_q[:, :1]).detach().cpu().numpy()

                        dur_data = None
                        if m.variant == "duration":
                            ln_m, un_m = m.components(nx_flat, an_flat, tn_flat)
                            p_alive_e = 1.0 - torch.sigmoid(lg)
                            pred_L_m = (1.0 + m.gamma * p_alive_e * ln_m.mean(1).view(S, m.E, C)).mean(1)
                            pred_U_m = (
                                (r_norm * m.rs - m.reward_mean) / D.vs
                                + m.gamma * p_alive_e * un_m.mean(1).view(S, m.E, C)
                            ).mean(1)
                            ln_r, un_r = m.components(next_t, m.base(next_t), tn_real)
                            real_L = 1.0 + m.gamma * (1.0 - done_t) * ln_r.mean(1)
                            real_U = (rew_t - m.reward_mean) / D.vs + m.gamma * (1.0 - done_t) * un_r.mean(1)
                            dur_data = (
                                pred_L_m.detach().cpu().numpy(),
                                pred_U_m.detach().cpu().numpy(),
                                real_L.detach().cpu().numpy(),
                                real_U.detach().cpu().numpy(),
                            )

                        true_delta = returns - returns[:, :1]
                        for s in np.flatnonzero(active):
                            scores_map = {
                                "direct_q": direct_delta[s],
                                "model_mean": model_mean_delta[s],
                                "guard": guard_delta[s],
                                "world_critic_joint": joint_delta[s],
                            }
                            sel_eval = rm.evaluate_bank_selectors(
                                true_delta[s],
                                scores_map,
                                proposal_index=PROPOSAL_BANK_INDEX,
                                rng_seed=int(reset_seed) * 1000 + int(cfg["seeds"][s]) + step_t,
                            )
                            err_decomp = rm.decompose_paired_errors(
                                model_mean_delta[s],
                                real_delta[s],
                                true_delta[s],
                                skip_baseline=True,
                            )
                            dur_tail_decomp = None
                            dur_total_decomp = None
                            if dur_data is not None:
                                pLm, pUm, rL, rU = dur_data
                                true_Ld = true_L[s] - true_L[s, 0]
                                true_Ud = true_U[s] - true_U[s, 0]
                                rLd = rL[s] - rL[s, 0]
                                rUd = rU[s] - rU[s, 0]
                                mLd = pLm[s] - pLm[s, 0]
                                mUd = pUm[s] - pUm[s, 0]
                                dur_tail_decomp = rm.decompose_duration_errors(
                                    rLd, rUd, true_Ld, true_Ud, mu_raw, D.vs, skip_baseline=True
                                )
                                dur_total_decomp = rm.decompose_duration_errors(
                                    mLd, mUd, true_Ld, true_Ud, mu_raw, D.vs, skip_baseline=True
                                )

                            norms_s = np.linalg.norm(bank_np[s] - base_np[s : s + 1], axis=-1)
                            rows.append(
                                {
                                    "dataset": name,
                                    "training_seed": int(cfg["seeds"][s]),
                                    "reset_seed": int(reset_seed),
                                    "t": int(step_t),
                                    "stage": stage_label(step_t),
                                    "tau": int(D.t_max - step_t),
                                    "bank_headroom": sel_eval["bank_headroom"],
                                    "positive_candidate_fraction": sel_eval["positive_candidate_fraction"],
                                    "selectors": sel_eval["selectors"],
                                    "error_decomposition": err_decomp,
                                    "duration_decomposition": dur_tail_decomp,
                                    "duration_model_vs_oracle": dur_total_decomp,
                                    "candidate_l2_norms_normalized": norms_s.tolist(),
                                    "actual_returns": returns[s].tolist(),
                                    "true_advantages": true_delta[s].tolist(),
                                    "model_advantages": model_mean_delta[s].tolist(),
                                    "real_tail_advantages": real_delta[s].tolist(),
                                    "guard_scores": guard_delta[s].tolist(),
                                    "world_critic_joint_scores": joint_delta[s].tolist(),
                                    "direct_q_scores": direct_delta[s].tolist(),
                                }
                            )

                    if step_t < max_stage:
                        # Advance reference policy head0 one step forward on active envs
                        ref_o = normal_obs(obs).view(S, 1, -1)
                        ref_a = physical_act(m.base(ref_o)[:, 0])
                        for s in np.flatnonzero(active):
                            ob, _, te, tr, _ = refs[s].step(ref_a[s])
                            obs[s] = ob
                            active[s] = not (te or tr)
    finally:
        for e in refs + branches:
            e.close()

    closed_loop = None
    if run_closed_loop:
        closed_loop = _run_closed_loop_matched_random(
            c, dev, m, D, cfg, reset_seeds
        )

    return {
        "dataset": name,
        "checkpoint_sha256": file_sha256(cp_path),
        "data_provenance": D.provenance,
        "critic_variant": m.variant,
        "anchor": m.anchor,
        "reward_mean_raw": mu_raw,
        "return_scale": float(D.vs),
        "bitwise_restoration_checks": bitwise_checks,
        "rows": rows,
        "closed_loop": closed_loop,
    }


def _run_closed_loop_matched_random(c, dev, m, D, cfg: dict[str, Any], reset_seeds: list[int]) -> dict[str, Any]:
    """Run closed-loop paired controls including matched-coverage & matched-norm random."""
    np_mod, torch, gym = c.np, c.torch, c.gym
    S = int(m.S)
    N = len(reset_seeds)
    edit_budget = float(cfg["edit_budget"])
    p_edit = float(cfg["p_edit"])
    sched = np.stack([np.random.default_rng(int(sd) + 500_000).random(D.t_max) < p_edit for sd in reset_seeds])
    rchoice = np.stack(
        [np.random.default_rng(int(sd) + 700_000).integers(1, cfg["candidates"], D.t_max) for sd in reset_seeds]
    )
    mean_t = torch.as_tensor(D.obs_mean, device=dev)
    std_t = torch.as_tensor(D.obs_std, device=dev)

    base_modes = ("task", "bc_ensemble", "proposal_p10", "guard_p10")
    results: dict[str, dict[str, Any]] = {}
    ref_norms_by_seed: list[list[float]] = [[] for _ in range(S)]
    ref_stage_counts = [
        {"early": [0, 0], "mid": [0, 0], "late": [0, 0]} for _ in range(S)
    ]

    envs = [gym.make(D.spec["id"], max_episode_steps=D.t_max, **D.spec.get("kwargs", {})) for _ in range(S * N)]
    try:
        with torch.no_grad():
            for mode in base_modes:
                ret = np.zeros((S, N), dtype=float)
                lengths = np.zeros((S, N), dtype=int)
                edits = np.zeros((S, N), dtype=int)
                terminated = np.zeros((S, N), dtype=int)
                truncated = np.zeros((S, N), dtype=int)
                mode_norms: list[list[float]] = [[] for _ in range(S)]

                obs = np.stack(
                    [envs[s * N + j].reset(seed=int(reset_seeds[j]))[0] for s in range(S) for j in range(N)]
                ).astype(np.float32)
                alive = np.ones((S, N), dtype=bool)
                edit_t = torch.zeros((S, N), device=dev, dtype=torch.long)

                for t in range(D.t_max):
                    if not alive.any():
                        break
                    o = ((torch.as_tensor(obs, device=dev) - mean_t) / std_t).clamp(-20, 20).view(S, N, -1)
                    base = m.base(o)
                    a, change = c.select_action(
                        m,
                        mode,
                        o,
                        t,
                        torch.as_tensor(sched[:, t], device=dev),
                        torch.as_tensor(rchoice[:, t], device=dev),
                        edit_t,
                        cfg,
                    )
                    ed = change.cpu().numpy() & alive
                    edit_t += torch.as_tensor(ed, device=dev)
                    norms = (a - base).norm(dim=-1).cpu().numpy()
                    phys = (D.low + 0.5 * (a.double().cpu().numpy() + 1.0) * (D.high - D.low)).astype(np.float32)
                    stage = "early" if t < 100 else ("mid" if t < 300 else "late")

                    for s, j in zip(*np.nonzero(alive)):
                        if mode == "guard_p10":
                            ref_stage_counts[s][stage][1] += 1
                        if ed[s, j]:
                            mode_norms[s].append(float(norms[s, j]))
                            if mode == "guard_p10":
                                ref_stage_counts[s][stage][0] += 1
                                ref_norms_by_seed[s].append(float(norms[s, j]))
                        ob, r, te, tr, _ = envs[s * N + j].step(phys[s, j])
                        obs[s * N + j] = ob
                        ret[s, j] += float(r)
                        lengths[s, j] += 1
                        edits[s, j] += int(ed[s, j])
                        if te or tr:
                            alive[s, j] = False
                            terminated[s, j] = int(te)
                            truncated[s, j] = int(tr)

                all_norms = [x for sub in mode_norms for x in sub]
                results[mode] = {
                    "returns": ret.tolist(),
                    "lengths": lengths.tolist(),
                    "edits": edits.tolist(),
                    "terminated": terminated.tolist(),
                    "truncated": truncated.tolist(),
                    "edit_rate": float(edits.sum() / lengths.sum()),
                    "mean_norm": float(np.mean(all_norms)) if all_norms else 0.0,
                    "median_norm": float(np.median(all_norms)) if all_norms else 0.0,
                }

            # Run matched-coverage random controls targeting guard_p10 empirical rate & norm distribution
            for ctrl_mode, rand_kind in (
                ("random_matched_uniform_p10", "uniform"),
                ("random_matched_norm_p10", "norm_matched"),
            ):
                ret = np.zeros((S, N), dtype=float)
                lengths = np.zeros((S, N), dtype=int)
                edits = np.zeros((S, N), dtype=int)
                terminated = np.zeros((S, N), dtype=int)
                truncated = np.zeros((S, N), dtype=int)

                trackers = []
                for s in range(S):
                    stage_rates = {
                        st: (cnt[0] / cnt[1] if cnt[1] > 0 else 0.0)
                        for st, cnt in ref_stage_counts[s].items()
                    }
                    total_ref_steps = sum(cnt[1] for cnt in ref_stage_counts[s].values())
                    total_ref_edits = sum(cnt[0] for cnt in ref_stage_counts[s].values())
                    trackers.append(
                        mr.MatchedCoverageTracker(
                            edit_budget=edit_budget,
                            target_edit_rate=(total_ref_edits / total_ref_steps) if total_ref_steps else 0.0,
                            stage_edit_rates=stage_rates,
                            target_norms=ref_norms_by_seed[s],
                            mode=rand_kind,
                            band_k=3,
                            schedule_p=p_edit,
                        )
                    )
                ep_rngs = [
                    [np.random.default_rng(int(reset_seeds[j]) * 100 + int(cfg["seeds"][s]) + (1 if rand_kind == "uniform" else 2))
                     for j in range(N)]
                    for s in range(S)
                ]

                obs = np.stack(
                    [envs[s * N + j].reset(seed=int(reset_seeds[j]))[0] for s in range(S) for j in range(N)]
                ).astype(np.float32)
                alive = np.ones((S, N), dtype=bool)
                ctrl_norms: list[float] = []

                for t in range(D.t_max):
                    if not alive.any():
                        break
                    o = ((torch.as_tensor(obs, device=dev) - mean_t) / std_t).clamp(-20, 20).view(S, N, -1)
                    tau = torch.full((S, N), float(D.t_max - t), device=dev)
                    base = m.base(o)
                    bank = m.candidates(o, base, tau).detach().cpu().numpy()  # [S, N, C, a]
                    base_np = base.detach().cpu().numpy()

                    chosen_norm_act = base_np.copy()
                    ed = np.zeros((S, N), dtype=bool)
                    for s, j in zip(*np.nonzero(alive)):
                        _, act_s, c_norm, did_edit = trackers[s].decide_and_select(
                            t,
                            int(edits[s, j]),
                            bank[s, j],
                            base_np[s, j],
                            ep_rngs[s][j],
                            sched_open=bool(sched[j, t]),
                        )
                        chosen_norm_act[s, j] = act_s
                        ed[s, j] = did_edit
                        if did_edit:
                            ctrl_norms.append(float(c_norm))

                    phys = (D.low + 0.5 * (chosen_norm_act.astype(np.float64) + 1.0) * (D.high - D.low)).astype(np.float32)
                    for s, j in zip(*np.nonzero(alive)):
                        ob, r, te, tr, _ = envs[s * N + j].step(phys[s, j])
                        obs[s * N + j] = ob
                        ret[s, j] += float(r)
                        lengths[s, j] += 1
                        edits[s, j] += int(ed[s, j])
                        if te or tr:
                            alive[s, j] = False
                            terminated[s, j] = int(te)
                            truncated[s, j] = int(tr)

                if np.any(edits > np.floor(edit_budget * lengths + 1e-9)):
                    raise AssertionError(f"Prefix edit budget violated in {ctrl_mode}")

                results[ctrl_mode] = {
                    "returns": ret.tolist(),
                    "lengths": lengths.tolist(),
                    "edits": edits.tolist(),
                    "terminated": terminated.tolist(),
                    "truncated": truncated.tolist(),
                    "edit_rate": float(edits.sum() / lengths.sum()),
                    "mean_norm": float(np.mean(ctrl_norms)) if ctrl_norms else 0.0,
                    "median_norm": float(np.median(ctrl_norms)) if ctrl_norms else 0.0,
                }
    finally:
        for e in envs:
            e.close()

    coverage_audit = {}
    ref_entry = results["guard_p10"]
    for ctrl_mode in ("random_matched_uniform_p10", "random_matched_norm_p10"):
        coverage_audit[ctrl_mode] = mr.summarize_coverage_match(
            {
                "edit_rate": ref_entry["edit_rate"],
                "edits_by_episode": np.asarray(ref_entry["edits"]),
                "mean_norm": ref_entry["mean_norm"],
                "median_norm": ref_entry["median_norm"],
            },
            {
                "edit_rate": results[ctrl_mode]["edit_rate"],
                "edits_by_episode": np.asarray(results[ctrl_mode]["edits"]),
                "mean_norm": results[ctrl_mode]["mean_norm"],
                "median_norm": results[ctrl_mode]["median_norm"],
            },
        )

    pairs = {}
    for left in ("proposal_p10", "guard_p10", "random_matched_uniform_p10", "random_matched_norm_p10"):
        for right in ("task", "bc_ensemble", "guard_p10", "proposal_p10"):
            if left == right:
                continue
            delta_seed = (np.asarray(results[left]["returns"]) - np.asarray(results[right]["returns"])).mean(axis=1)
            pairs[f"{left} vs {right}"] = rm.paired_seed_bootstrap_ci(delta_seed)

    return {
        "reset_seeds": list(reset_seeds),
        "modes": results,
        "coverage_audit_vs_guard": coverage_audit,
        "pairs_raw": pairs,
    }


def _format_summary_markdown(summary: dict[str, Any], protocol: dict[str, Any]) -> str:
    lines = [
        "# CAR-RL v6 Locked-Bank Oracle Diagnostic Summary",
        "",
        f"- Claim status: `{protocol['claim_status']}`",
        f"- Reset panel: `{protocol['reset_seed0']}..{protocol['reset_seed0'] + protocol['num_resets'] - 1}` (`stages={protocol['stages']}`)",
        "",
        "## Error Decomposition & Selector Advantage (stage = all, training-seed mean [95% CI])",
        "",
        "| Dataset | Bank headroom | World RMSE | Tail RMSE | Tail/World | Guard true adv | Proposal true adv | Joint true adv | Direct-Q true adv |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for ds, stages_map in summary.items():
        all_s = stages_map.get("all")
        if not all_s:
            continue
        hr = all_s["bank_headroom"]
        ed = all_s["error_decomposition"]
        sel = all_s["selectors"]
        ratio = ed.get("tail_to_world_rmse_ratio", {}).get("mean")
        ratio_txt = f"{ratio:.2f}x" if ratio is not None else "n/a"

        def fmt_adv(sname: str) -> str:
            block = sel.get(sname, {}).get("true_advantage")
            if not block:
                return "n/a"
            lo, hi = block["ci95_seed"]
            return f"{block['mean']:+.2f} [{lo:+.2f}, {hi:+.2f}]"

        lines.append(
            f"| {ds} | {hr['mean']:.2f} | {ed['world_rmse']['mean']:.2f} | {ed['tail_rmse']['mean']:.2f} | "
            f"{ratio_txt} | {fmt_adv('guard')} | {fmt_adv('proposal')} | "
            f"{fmt_adv('world_critic_joint')} | {fmt_adv('direct_q')} |"
        )
    lines.append("")
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=REPO / "archive" / "c11_v6_baseline" / "kaggle_run_c11_20261103" / "user_outputs" / "talp_c11_v6",
    )
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO / "outputs" / "car_rl_oracle_probe_v6",
    )
    parser.add_argument("--datasets", nargs="+", default=list(DEFAULT_DATASETS))
    parser.add_argument("--reset-seed0", type=int, default=DEFAULT_RESET_SEED0)
    parser.add_argument("--num-resets", type=int, default=5)
    parser.add_argument("--stages", nargs="+", type=int, default=list(DEFAULT_STAGES))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--source-snapshot", type=Path, default=None)
    parser.add_argument("--run-closed-loop-matched-random", action="store_true")
    parser.add_argument("--dry-run-plan", action="store_true")
    args = parser.parse_args(argv)
    if args.num_resets < 1:
        parser.error("--num-resets must be >= 1")
    if any(t < 0 for t in args.stages):
        parser.error("--stages values must be >= 0")
    # Guard against accidental use of reserved confirmation test panel 2_810_000+
    resets = set(range(args.reset_seed0, args.reset_seed0 + args.num_resets))
    reserved = set(range(2_810_000, 2_810_100))
    if resets & reserved:
        parser.error("Refusing to touch reserved confirmation test panel (2_810_000+)")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    source_path = resolve_source_snapshot(args.checkpoint_dir, args.source_snapshot)
    protocol = build_protocol_dict(args, source_path)

    if args.dry_run_plan:
        print(json.dumps(protocol, indent=2, ensure_ascii=False))
        return 0

    c, dev = _load_c11_module(source_path, args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(args.out_dir / "protocol.json", protocol)

    disc_cfg = c.settings(
        {
            "datasets": list(args.datasets),
            "data_root": None if args.data_root is None else str(args.data_root),
            "data_search": list(c.CFG["data_search"]) + [str(REPO / "data")],
        }
    )
    discovered_root = c.discover_data(disc_cfg, args.out_dir)

    reset_seeds = list(range(args.reset_seed0, args.reset_seed0 + args.num_resets))
    all_rows: list[dict[str, Any]] = []
    closed_loop_by_ds: dict[str, Any] = {}

    for name in args.datasets:
        t0 = time.monotonic()
        res = _probe_single_dataset(
            c,
            dev,
            name,
            args.checkpoint_dir,
            discovered_root,
            reset_seeds,
            args.stages,
            args.run_closed_loop_matched_random,
        )
        atomic_json(args.out_dir / f"{name}.json", res)
        all_rows.extend(res["rows"])
        if res["closed_loop"] is not None:
            closed_loop_by_ds[name] = res["closed_loop"]
        print(
            f"[oracle_probe_v6] {name}: rows={len(res['rows'])}, "
            f"bitwise_checks={res['bitwise_restoration_checks']}, elapsed={time.monotonic() - t0:.1f}s",
            flush=True,
        )

    summary = rm.aggregate_probe_rows(all_rows)
    full_summary = {
        "protocol": protocol,
        "oracle_summary": summary,
        "closed_loop_summary": closed_loop_by_ds,
    }
    atomic_json(args.out_dir / "summary.json", full_summary)
    (args.out_dir / "SUMMARY.md").write_text(
        _format_summary_markdown(summary, protocol), encoding="utf-8"
    )
    print(f"[oracle_probe_v6] Finished cleanly -> {args.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
