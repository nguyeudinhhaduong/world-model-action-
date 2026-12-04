"""Exploratory paired action repair under transported offline model errors.

Consumes an unchanged PRO checkpoint. Offline validation is explicitly used as
calibration data. Simulator branches are diagnostics only, never method inputs.
The finite scenario minimum is a stress test, not a confidence bound.
"""
from __future__ import annotations

if __name__ == "__main__":
    print("STARTUP residual-transport runner", flush=True)

import argparse
import copy
import csv
import json
import math
import os
from pathlib import Path
import time

# Bound native library thread creation before importing NumPy/SciPy. Setting
# torch threads in main is too late for their import-time thread pools.
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "4")
import torch
import gymnasium as gym
import mujoco
import numpy as np
from scipy.stats import spearmanr

if __name__ == "__main__":
    print("STARTUP numerical libraries loaded", flush=True)

import talp10_pro as pro
from talp10_protocol import file_hash, write_json

VERSION = "talp10-residual-transport-exploratory-v1"
MODES = ("bc1", "task", "planq_p10", "guard_p10", "joint_min_p10", "transport_mean_p10", "transport_p10", "random_matched")


def jsonl(path, item):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(item, allow_nan=False) + "\n")


def select_positive(score):
    score = score.clone()
    score[..., 0] = 0.
    gain, choice = score.max(-1)
    return torch.where(gain > 0, choice, torch.zeros_like(choice)), gain


@torch.no_grad()
def value_members(model, obs, tau):
    if model.value_mode != "task_fqe":
        raise ValueError("Transport currently requires a task-policy FQE checkpoint")
    return model.q_members(obs, model.heads(obs).mean(1), tau) * model.vs


class ResidualTransport:
    def __init__(self, model, data, size=64, neighbors=4):
        self.model, self.data = model, data
        rng = np.random.default_rng(data.split["split_seed"] + 441)
        indices = rng.choice(data.indices["validation"], min(size, len(data.indices["validation"])), replace=False)
        self.indices = indices
        self.neighbors = min(neighbors, len(indices))
        if self.neighbors < 1:
            raise ValueError("Empty calibration bank")
        with torch.no_grad():
            self.obs = data.obs[indices]
            self.act = data.act[indices]
            o = self.obs.unsqueeze(0).expand(model.S, -1, -1)
            a = self.act.unsqueeze(0).expand(model.S, -1, -1)
            predicted, _, _ = model.world_out(o, a)
            # Member-specific errors preserve each world's out-of-fit bias.
            self.errors = data.nxt[indices][None, None] - predicted
        self.provenance = {
            "source_split": "offline validation, used for method calibration; not an evaluation test",
            "selection": "fixed reward-independent random transition subset",
            "transition_indices": indices.tolist(),
            "indices_sha256": pro.stable_hash({"indices": indices.tolist()}),
            "bank_size": len(indices), "neighbors": self.neighbors,
            "model_parameters_updated": False,
            "assumption": "local logged-action residuals approximate common additive next-state errors for candidate pairs",
            "coverage_guarantee": None,
        }

    @torch.no_grad()
    def scores(self, obs, tau):
        m = self.model
        S, N, _ = obs.shape
        base = m.heads(obs).mean(1)
        candidates = m.candidates(obs, base, tau)
        C = candidates.shape[2]
        oc = obs[:, :, None].expand(S, N, C, m.d).reshape(S, N*C, m.d)
        ac = candidates.reshape(S, N*C, m.a)
        tc = tau[:, :, None].expand(S, N, C).reshape(S, N*C)
        nx, reward, logit = m.world_out(oc, ac)
        nx = nx.view(S, m.E, N, C, m.d)
        reward = reward.view(S, m.E, N, C) * m.rs
        survival = 1 - logit.view(S, m.E, N, C).sigmoid()
        # State + reference action distances in normalized coordinates.
        distance = (obs[:, :, None] - self.obs[None, None]).square().mean(-1)
        distance += (base[:, :, None] - self.act[None, None]).square().mean(-1)
        nearest = distance.topk(self.neighbors, largest=False).indices
        errors = self.errors[torch.arange(S, device=obs.device)[:, None, None, None],
                             torch.arange(m.E, device=obs.device)[None, :, None, None], nearest[:, None]]
        zero = torch.zeros(S, m.E, N, 1, m.d, device=obs.device)
        errors = torch.cat((zero, errors), dim=3)
        R = errors.shape[3]
        transported = (nx[:, :, :, None] + errors[:, :, :, :, None]).clamp(-20, 20)
        tn = (tau - 1).clamp(min=0)[:, None, :, None, None].expand(S, m.E, N, R, C)
        values = value_members(m, transported.reshape(S, -1, m.d), tn.reshape(S, -1))
        values = values.view(S, 2, m.E, N, R, C).permute(0, 2, 3, 4, 5, 1)
        scores = reward[:, :, :, None, :, None] + m.gamma * survival[:, :, :, None, :, None] * values
        delta = scores - scores[..., :1, :]
        nominal = delta[:, :, :, 0]  # [S,E,N,C,H]
        old_delta = nominal.mean(-1)
        old_proxy = old_delta.mean(1) - m.kappa * old_delta.std(1, unbiased=False)
        # Every selector uses exactly the same candidate set and checkpoint.
        joint_min = nominal.amin(dim=(1, 4))
        residual_min = delta.amin(dim=(1, 3, 5))
        residual_mean = delta.mean(dim=(1, 3, 5)) - m.kappa * delta.permute(0, 2, 4, 1, 3, 5).flatten(3).std(-1, unbiased=False)
        direct_q = m.q_ta(oc, ac, tc).view(S, N, C) * m.vs
        direct_q = direct_q - direct_q[..., :1]
        nominal_value = values[:, :, :, 0].mean(-1)
        continuation = m.gamma * survival * nominal_value
        return {
            "candidates": candidates, "base": base, "old_proxy": old_proxy,
            "joint_min": joint_min, "transport_min": residual_min,
            "transport_mean": residual_mean, "direct_q": direct_q,
            "nominal_mean": nominal.mean(dim=(1, 4)),
            "reward_delta": (reward - reward[..., :1]).mean(1),
            "continuation_delta": (continuation - continuation[..., :1]).mean(1),
            "world_delta_sd": old_delta.std(1, unbiased=False),
            "critic_delta_sd": nominal.mean(1).std(-1, unbiased=False),
            "scenario_sign_fraction": (delta > 0).float().mean(dim=(1, 3, 5)),
            "nearest_distance": distance.gather(-1, nearest).mean(-1),
            "residual_rms": errors[:, :, :, 1:].square().mean(dim=(1, 3, 4)).sqrt(),
            "clipped_scenario_fraction": ((nx[:, :, :, None] + errors[:, :, :, :, None]).abs() > 20).float().mean(dim=(1, 3, 4, 5)),
        }


def choice_for(mode, scores, margin):
    keys = {"guard_p10": "old_proxy", "joint_min_p10": "joint_min",
            "transport_mean_p10": "transport_mean", "transport_p10": "transport_min", "planq_p10": "direct_q"}
    return select_positive(scores[keys[mode]] - margin)


def env_for(data):
    return gym.make(data.spec["id"], max_episode_steps=data.t_max, **data.spec.get("kwargs", {}))


def normalized(data, obs, device):
    return ((torch.as_tensor(obs, device=device, dtype=torch.float32) - torch.as_tensor(data.obs_mean, device=device)) /
            torch.as_tensor(data.obs_std, device=device)).clamp(-20, 20)


def physical(data, action):
    return (data.low + .5 * (action.double().cpu().numpy() + 1) * (data.high - data.low)).astype(np.float32)


@torch.no_grad()
def evaluate(method, cfg, episodes, seed0, out, modes=MODES):
    m, D = method.model, method.data
    device = next(m.parameters()).device
    S = m.S
    envs = [env_for(D) for _ in range(S*episodes)]
    schedule = np.stack([np.random.default_rng(seed0+500000+j).random(D.t_max) < cfg["p_edit"] for j in range(episodes)])
    random = np.stack([np.random.default_rng(seed0+700000+j).integers(5, cfg["candidates"], D.t_max) for j in range(episodes)])
    transport_accept = np.zeros((S, episodes, D.t_max), bool)
    result, diagnostics = {}, {}
    try:
        for mode in modes:
            started = time.time()
            returns = np.zeros((S, episodes)); lengths = np.zeros((S, episodes), int)
            terminated = np.zeros((S, episodes), int); truncated = np.zeros_like(terminated)
            edits = torch.zeros(S, episodes, dtype=torch.long, device=device)
            obs = np.stack([envs[s*episodes+j].reset(seed=seed0+j)[0] for s in range(S) for j in range(episodes)])
            alive = np.ones((S, episodes), bool)
            opportunities = rejected = accepted = 0
            sums = {k: 0. for k in ("selected_gain", "nearest_distance", "residual_rms", "sign_fraction", "clipped_fraction")}
            counts = 0
            for t in range(D.t_max):
                if not alive.any():
                    break
                o = normalized(D, obs, device).view(S, episodes, -1)
                heads = m.heads(o); base = heads.mean(1); chosen = base
                changed = torch.zeros(S, episodes, dtype=torch.bool, device=device)
                if mode == "bc1":
                    chosen = heads[:, 0]
                elif mode == "random_matched":
                    mask = torch.as_tensor(transport_accept[:, :, t], device=device)
                    if mask.any():
                        tau = torch.full((S, episodes), m.t_max-t, device=device)
                        cand = m.candidates(o, base, tau)
                        k = torch.as_tensor(random[:, t], device=device)[None].expand(S, -1)
                        proposal = cand.gather(2, k[:, :, None, None].expand(S, episodes, 1, m.a)).squeeze(2)
                        chosen = torch.where(mask[..., None], proposal, base)
                        changed = mask & ((proposal-base).abs().amax(-1) > 1e-7)
                elif mode != "task" and schedule[:, t].any():
                    # Score scheduled slots only. Episode position is independent
                    # of the model seed and unchanged by this gather/scatter.
                    slots = np.flatnonzero(schedule[:, t])
                    tau = torch.full((S, len(slots)), m.t_max-t, device=device)
                    scores = method.scores(o[:, slots], tau)
                    k, gain = choice_for(mode, scores, cfg["gate_margin"])
                    # All gate variants receive the same prefix budget.
                    allowed = edits[:, slots] < math.floor(cfg["edit_budget"]*(t+1)+1e-9)
                    proposal = scores["candidates"].gather(2, k[:, :, None, None].expand(S, len(slots), 1, m.a)).squeeze(2)
                    edit = allowed & (k > 0) & ((proposal-base[:, slots]).abs().amax(-1) > 1e-7)
                    chosen = base.clone(); chosen[:, slots] = torch.where(edit[..., None], proposal, base[:, slots])
                    changed[:, slots] = edit
                    live = torch.as_tensor(alive[:, slots], device=device)
                    opportunities += int(live.sum()); accepted += int((edit & live).sum())
                    rejected += int(((k == 0) & live).sum())
                    n = int(live.sum()); counts += n
                    if n:
                        sums["selected_gain"] += float(gain[live].sum())
                        sums["nearest_distance"] += float(scores["nearest_distance"][live].sum())
                        sums["residual_rms"] += float(scores["residual_rms"][live].sum())
                        sums["clipped_fraction"] += float(scores["clipped_scenario_fraction"][live].sum())
                        signs = scores["scenario_sign_fraction"].gather(-1, k[..., None]).squeeze(-1)
                        sums["sign_fraction"] += float(signs[live].sum())
                edit_np = changed.cpu().numpy() & alive
                edits += torch.as_tensor(edit_np, device=device)
                if mode == "transport_p10":
                    transport_accept[:, :, t] = edit_np
                actions = physical(D, chosen)
                for s, j in zip(*np.nonzero(alive)):
                    nxt, reward, te, tr, _ = envs[s*episodes+j].step(actions[s, j])
                    obs[s*episodes+j] = nxt
                    returns[s, j] += reward; lengths[s, j] += 1
                    if te or tr:
                        alive[s, j] = False; terminated[s, j] = int(te); truncated[s, j] = int(tr)
                if (t+1) % 250 == 0:
                    jsonl(out / "progress.jsonl", {"event": "rollout", "dataset": D.name, "mode": mode,
                                                  "step": t+1, "alive": int(alive.sum()), "edits": int(edits.sum())})
            result[mode] = {"returns": returns.tolist(), "lengths": lengths.tolist(), "terminated": terminated.tolist(),
                            "truncated": truncated.tolist(), "edits": edits.cpu().tolist(), "seconds": time.time()-started}
            diagnostics[mode] = {"scheduled_live_opportunities": opportunities, "positive_gate_rejections": rejected,
                                 "accepted_edits": accepted, "means_over_live_opportunities":
                                 {k: v/counts if counts else None for k, v in sums.items()}}
            if mode == "random_matched":
                diagnostics[mode]["matching"] = "replays transport acceptance times; exact edit counts only while both trajectories survive"
                diagnostics[mode]["edit_count_difference_by_seed_episode"] = (np.asarray(result[mode]["edits"]) - np.asarray(result["transport_p10"]["edits"])).tolist()
            print(f"{D.name} smoke {mode}: return={returns.mean():.3f} edits={int(edits.sum())}/{int(lengths.sum())} seconds={time.time()-started:.1f}", flush=True)
            jsonl(out / "progress.jsonl", {"event": "mode_complete", "dataset": D.name, "mode": mode,
                                          "raw_mean": float(returns.mean()), "seconds": time.time()-started})
    finally:
        for env in envs:
            env.close()
    return {"phase": "exploratory_online_validation", "reset_seeds": list(range(seed0, seed0+episodes)),
            "modes": result, "summary": pro.summarize(result, D.ref), "diagnostics": diagnostics,
            "uncertainty_unit": "training seed, conditional on a small fixed reset panel; no confirmatory significance claim"}


def snapshot(env):
    flags = mujoco.mjtState.mjSTATE_INTEGRATION
    unwrapped = env.unwrapped
    state = np.empty(mujoco.mj_stateSize(unwrapped.model, flags))
    mujoco.mj_getState(unwrapped.model, unwrapped.data, state, flags)
    wrappers = []
    wrapper = env
    while wrapper is not unwrapped:
        wrappers.append({key: copy.deepcopy(value) for key, value in vars(wrapper).items()
                         if key in ("_elapsed_steps", "_has_reset", "_checked_reset", "_checked_step")})
        wrapper = wrapper.env
    # mj_forward after restoring integration state changes Ant's cached body
    # position before step, hence its velocity-based reward. Preserve all
    # derived fields with MuJoCo's native MjData copy as well as physics state.
    return {"physics": state, "data": copy.copy(unwrapped.data), "wrappers": wrappers,
            "rng": copy.deepcopy(unwrapped.np_random.bit_generator.state)}


def restore(env, state):
    unwrapped = env.unwrapped
    unwrapped.data = copy.copy(state["data"])
    unwrapped.np_random.bit_generator.state = copy.deepcopy(state["rng"])
    wrapper = env
    for values in state["wrappers"]:
        for key, value in values.items():
            setattr(wrapper, key, copy.deepcopy(value))
        wrapper = wrapper.env


@torch.no_grad()
def oracle_branches(method, cfg, states, obs, active, t, branches):
    """One candidate edit, then the frozen reference policy to the actual limit."""
    m, D = method.model, method.data
    device = next(m.parameters()).device
    S, C = m.S, cfg["candidates"]
    o = normalized(D, obs, device).view(S, 1, -1)
    tau = torch.full((S, 1), m.t_max-t, device=device)
    scores = method.scores(o, tau)
    first = scores["candidates"][:, 0]
    observations = np.repeat(np.asarray(obs)[:, None], C, axis=1)
    alive = np.repeat(active[:, None], C, axis=1)
    returns = np.zeros((S, C)); lengths = np.zeros((S, C), int)
    terminal = np.zeros((S, C), int)
    first_reward = np.zeros((S, C)); first_next = np.zeros((S, C, m.d)); first_done = np.zeros((S, C))
    for s in range(S):
        for c in range(C):
            if active[s]:
                restore(branches[s*C+c], states[s])
    for step in range(t, D.t_max):
        if not alive.any():
            break
        action = first if step == t else m.heads(normalized(D, observations, device)).mean(1)
        actions = physical(D, action)
        for s, c in zip(*np.nonzero(alive)):
            nxt, reward, te, tr, _ = branches[s*C+c].step(actions[s, c])
            observations[s, c] = nxt
            returns[s, c] += (m.gamma ** (step-t)) * reward; lengths[s, c] += 1
            if step == t:
                first_reward[s, c] = reward
                first_next[s, c] = normalized(D, nxt, device).cpu().numpy()
                first_done[s, c] = int(te)
            if te or tr:
                alive[s, c] = False; terminal[s, c] = int(te)
    # A real transition with the learned tail isolates immediate world error
    # from the remaining FQE error, without training on oracle targets.
    actual_next = torch.as_tensor(first_next, device=device, dtype=torch.float32)
    tn = torch.full((S, C), max(0, m.t_max-t-1), device=device)
    actual_tail = value_members(m, actual_next, tn).mean(1).cpu().numpy()
    real_transition_proxy = first_reward + m.gamma * (1-first_done) * actual_tail
    real_transition_delta = real_transition_proxy - real_transition_proxy[:, :1]
    rows = []
    for s in range(S):
        if not active[s]:
            continue
        delta = returns[s] - returns[s, 0]
        raw = {key: scores[key][s, 0].cpu().tolist() for key in
               ("old_proxy", "joint_min", "transport_min", "transport_mean", "direct_q", "nominal_mean",
                "reward_delta", "continuation_delta", "world_delta_sd", "critic_delta_sd", "scenario_sign_fraction")}
        selectors = {}
        for name, key in (("guard_p10", "old_proxy"), ("joint_min_p10", "joint_min"),
                          ("transport_p10", "transport_min"), ("transport_mean_p10", "transport_mean"),
                          ("planq_p10", "direct_q")):
            choice = int(select_positive(scores[key] - cfg["gate_margin"])[0][s, 0])
            arr = np.asarray(raw[key])[1:]
            corr = float(spearmanr(arr, delta[1:]).statistic) if np.std(arr) > 0 and np.std(delta[1:]) > 0 else None
            selectors[name] = {"candidate": choice, "true_single_edit_advantage": float(delta[choice]),
                               "false_positive_edit": bool(choice > 0 and delta[choice] <= 0),
                               "spearman_candidates": corr if corr is not None and math.isfinite(corr) else None,
                               "regret_raw": float(delta.max()-delta[choice])}
        rows.append({"training_seed": cfg["seeds"][s], "t": t, "tau": int(m.t_max-t),
                     "returns_by_candidate": returns[s].tolist(), "true_advantage": delta.tolist(),
                     "lengths_by_candidate": lengths[s].tolist(), "terminated_by_candidate": terminal[s].tolist(),
                     "real_transition_learned_tail_delta": real_transition_delta[s].tolist(),
                     "world_advantage_rmse_vs_real_transition_tail": float(np.sqrt(np.mean((np.asarray(raw["nominal_mean"])[1:] - real_transition_delta[s, 1:])**2))),
                     "learned_tail_advantage_rmse_vs_full_continuation": float(np.sqrt(np.mean((real_transition_delta[s, 1:] - delta[1:])**2))),
                     "nearest_distance": float(scores["nearest_distance"][s, 0]),
                     "residual_rms": float(scores["residual_rms"][s, 0]),
                     "scores": raw, "selectors": selectors})
    return rows


@torch.no_grad()
def oracle(method, cfg, times, seed0, out):
    m, D = method.model, method.data
    device = next(m.parameters()).device
    envs = [env_for(D) for _ in range(m.S)]
    branches = [env_for(D) for _ in range(m.S*cfg["candidates"])]
    for env in branches:
        env.reset(seed=seed0)
    obs = np.stack([env.reset(seed=seed0)[0] for env in envs])
    alive = np.ones(m.S, bool)
    records = []
    replay_errors = []
    try:
        for t in range(min(D.t_max, max(times)+1)):
            if not alive.any():
                break
            if t in times:
                states = [snapshot(env) for env in envs]
                # Verify restoration by replaying the same reference action.
                o = normalized(D, obs, device).view(m.S, 1, -1)
                base = physical(D, m.heads(o).mean(1)[:, 0])
                for s in np.flatnonzero(alive):
                    restore(branches[s*cfg["candidates"]], states[s])
                    first = branches[s*cfg["candidates"]].step(base[s])
                    restore(branches[s*cfg["candidates"]], states[s])
                    again = branches[s*cfg["candidates"]].step(base[s])
                    restore(envs[s], states[s])
                    original = envs[s].step(base[s])
                    restore(envs[s], states[s])
                    err = max(float(np.max(np.abs(first[0]-again[0]))), abs(first[1]-again[1]),
                              float(np.max(np.abs(first[0]-original[0]))), abs(first[1]-original[1]))
                    if first[2:4] != original[2:4] or err > 1e-8:
                        raise AssertionError(f"Physics restoration changed a branch: {err}")
                    replay_errors.append(err)
                started = time.time()
                rows = oracle_branches(method, cfg, states, obs, alive, t, branches)
                for row in rows:
                    row.update(dataset=D.name, diagnostic_reset_seed=seed0, labels_used_for_training=False)
                    jsonl(out / "oracle.jsonl", row)
                records.extend(rows)
                print(f"{D.name} oracle t={t}: {len(rows)} seed states x {cfg['candidates']} candidates, {time.time()-started:.1f}s", flush=True)
            action = physical(D, m.heads(normalized(D, obs, device).view(m.S, 1, -1)).mean(1)[:, 0])
            for s in np.flatnonzero(alive):
                nxt, _, te, tr, _ = envs[s].step(action[s]); obs[s] = nxt
                if te or tr:
                    alive[s] = False
    finally:
        for env in envs+branches:
            env.close()
    summary = {}
    for name in ("guard_p10", "joint_min_p10", "transport_mean_p10", "transport_p10", "planq_p10"):
        selected = [r["selectors"][name] for r in records]
        edited = [r for r in selected if r["candidate"] > 0]
        correlation = [r["spearman_candidates"] for r in selected if r["spearman_candidates"] is not None]
        summary[name] = {"states": len(selected), "edits": len(edited),
                         "false_positive_edits": sum(r["false_positive_edit"] for r in edited),
                         "false_positive_fraction_among_edits": float(np.mean([r["false_positive_edit"] for r in edited])) if edited else None,
                         "mean_true_advantage_all_states": float(np.mean([r["true_single_edit_advantage"] for r in selected])) if selected else None,
                         "mean_regret_raw": float(np.mean([r["regret_raw"] for r in selected])) if selected else None,
                         "mean_spearman": float(np.mean(correlation)) if correlation else None}
    return {"summary": summary, "states": len(records), "diagnostic_reset_seed": seed0,
            "restoration_max_error": max(replay_errors, default=0.),
            "world_advantage_rmse_mean": float(np.mean([r["world_advantage_rmse_vs_real_transition_tail"] for r in records])) if records else None,
            "tail_advantage_rmse_mean": float(np.mean([r["learned_tail_advantage_rmse_vs_full_continuation"] for r in records])) if records else None,
            "selection": "predeclared times on one reference-policy reset per dataset, surviving training-seed states only",
            "horizon": "full remaining finite horizon; one edit then unchanged task policy",
            "labels_used_for_training": False}


def save_tables(out, results):
    rows = []
    for name, result in results.items():
        ev = result["evaluation"]
        for mode, summary in ev["summary"].items():
            rows.append({"dataset": name, "mode": mode,
                         "return_raw": float(np.asarray(ev["modes"][mode]["returns"]).mean()),
                         "delta_norm_vs_task": summary.get("paired_delta_norm", 0.),
                         "delta_ci_low": (summary.get("paired_delta_ci_seed") or [None, None])[0],
                         "delta_ci_high": (summary.get("paired_delta_ci_seed") or [None, None])[1],
                         "edit_rate": summary["edit_rate"], "terminal_rate": summary["terminal_rate"]})
    if rows:
        with (out / "smoke_summary.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, default=pro.HERE.parents[2] / "experiments/logs/pro_pilot_four_3seed_20261005")
    parser.add_argument("--datasets", nargs="+", default=["hopper-medium", "walker2d-medium", "halfcheetah-medium", "ant-medium"])
    parser.add_argument("--data-root", type=Path, default=pro.HERE.parents[2] / "data_minari")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=6)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--bank-size", type=int, default=64)
    parser.add_argument("--neighbors", type=int, default=4)
    parser.add_argument("--oracle-times", nargs="+", type=int, default=[20, 100, 250])
    parser.add_argument("--skip-oracle", action="store_true")
    parser.add_argument("--validation-seed0", type=int, default=3810000)
    parser.add_argument("--oracle-seed0", type=int, default=4810000)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    print(f"STARTUP arguments parsed; out={args.out.resolve()}", flush=True)
    if min(args.episodes, args.bank_size, args.neighbors, args.threads) < 1 or min(args.oracle_times) < 0:
        raise ValueError("Sizes must be positive and diagnostic times nonnegative")
    if not set(args.datasets) <= set(pro.core.DATASETS):
        raise ValueError("Unknown datasets")
    if "task" not in args.modes or len(args.modes) != len(set(args.modes)):
        raise ValueError("Require task baseline and distinct modes")
    if "random_matched" in args.modes and ("transport_p10" not in args.modes or args.modes.index("random_matched") < args.modes.index("transport_p10")):
        raise ValueError("random_matched must follow transport_p10")
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(f"Use a fresh or empty output directory: {args.out}")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    device = torch.device("cpu")
    protocol = {"version": VERSION, "exploratory": True, "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                "primary_method": "transport_p10", "modes": args.modes,
                "source_sha256": {p.name: file_hash(p) for p in (Path(__file__), pro.HERE / "talp10_pro.py", pro.HERE / "talp10_core.py", pro.HERE / "talp10_protocol.py")},
                "checkpoint_sha256": {name: file_hash(args.checkpoint_dir / f"{name}.pt") for name in args.datasets},
                "oracle_use": "diagnostics only; computed after selectors and rollout; never model inputs or fitting targets",
                "calibration_use": "offline validation labels define the residual scenario bank; no test labels used",
                "not_a_guarantee": "minimum over a finite residual bank is not a confidence interval or proof of policy improvement"}
    protocol["signature"] = pro.stable_hash(protocol)
    write_json(args.out / "protocol.json", protocol)
    results = {}
    for name in args.datasets:
        print(f"{name} loading verified checkpoint and offline calibration", flush=True)
        checkpoint = torch.load(args.checkpoint_dir / f"{name}.pt", map_location="cpu", weights_only=False)
        cfg = checkpoint["config"]
        if checkpoint["dataset"] != name or checkpoint.get("smoke"):
            raise ValueError("Use trained pilot checkpoints, not four-update technical smoke")
        if checkpoint["signature"] != pro.stable_hash(pro.provenance(cfg, args.data_root)):
            raise ValueError("Original checkpoint source/config/data provenance differs")
        panels = [set(range(args.validation_seed0, args.validation_seed0+args.episodes)), {args.oracle_seed0},
                  set(range(cfg["test_seed0"], cfg["test_seed0"]+cfg["eval_episodes"])),
                  set(range(cfg["validation_seed0"], cfg["validation_seed0"]+cfg["eval_episodes"]))]
        if any(panels[i] & panels[j] for i in range(len(panels)) for j in range(i)):
            raise ValueError("Exploratory, diagnostic, historical validation or final test panels overlap")
        D = pro.load_data(name, cfg, args.data_root, device)
        if checkpoint["data"] != D.provenance:
            raise ValueError("Checkpoint preprocessing split/data changed")
        if any(r["seed"] in panels[0] | panels[1] for r in D.records):
            raise ValueError("New panels overlap offline collection seeds")
        m = pro.TALPPro(D, cfg).to(device); m.load_state_dict(checkpoint["model"]); m.requires_grad_(False); m.eval()
        method = ResidualTransport(m, D, args.bank_size, args.neighbors)
        write_json(args.out / f"{name}_calibration.json", method.provenance)
        result = {"version": VERSION, "exploratory": True, "signature": protocol["signature"],
                  "dataset": name, "config": cfg, "data": D.provenance, "calibration": method.provenance,
                  "original_train_validation": json.loads((args.checkpoint_dir / f"{name}_validation.json").read_text(encoding="utf-8"))["train"]["validation"]}
        result["evaluation"] = evaluate(method, cfg, args.episodes, args.validation_seed0, args.out, args.modes)
        write_json(args.out / f"{name}_validation.json", result)
        if not args.skip_oracle:
            result["oracle"] = oracle(method, cfg, args.oracle_times, args.oracle_seed0, args.out)
            write_json(args.out / f"{name}_validation.json", result)
        results[name] = result
        save_tables(args.out, results)
        del method, m, D
    write_json(args.out / "verification.json", {"datasets_completed": list(results), "finite_returns":
               all(np.isfinite(v["returns"]).all() for r in results.values() for v in r["evaluation"]["modes"].values()),
               "original_checkpoints_unchanged": all(file_hash(args.checkpoint_dir / f"{name}.pt") == digest for name, digest in protocol["checkpoint_sha256"].items()),
               "source_unchanged_during_run": all(file_hash(pro.HERE / name) == digest for name, digest in protocol["source_sha256"].items()),
               "online_test_used": False, "oracle_labels_used_for_training": False,
               "offline_validation_used_for_calibration": True})


if __name__ == "__main__":
    main()
