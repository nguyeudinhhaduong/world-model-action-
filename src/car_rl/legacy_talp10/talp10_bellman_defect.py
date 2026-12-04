"""Ứng viên gate dùng paired Bellman defect; chưa có bảo đảm cải thiện policy."""
from __future__ import annotations

import argparse
from importlib.metadata import version as package_version
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from scipy.stats import spearmanr

import talp10_pro as pro
from talp10_protocol import file_hash, write_json
from talp10_residual_transport import env_for, jsonl, normalized, physical, restore, select_positive, snapshot

VERSION = "talp10-paired-bellman-defect-candidate-v1"
KEYS = {"guard_p10": "guard", "one_min_p10": "one_min", "deep_min_p10": "deep_min",
        "horizon_min_p10": "horizon_min", "defect_p10": "defect"}
MODES = ("bc1", "task", *KEYS, "random_replay")


def aggregate(one, deep, kappa):
    """Input [seed,world,batch,candidate,critic], score cùng đơn vị raw return."""
    drift = deep-one
    per_world = one.mean(-1)
    return {"guard": per_world.mean(1)-kappa*per_world.std(1, unbiased=False),
            "one_min": one.amin((1, 4)), "deep_min": deep.amin((1, 4)),
            "horizon_min": torch.minimum(one, deep).amin((1, 4)),
            "defect": (one-drift.abs()).amin((1, 4)),
            "one_mean": one.mean((1, 4)), "deep_mean": deep.mean((1, 4)),
            "abs_defect": drift.abs().mean((1, 4)),
            "sign_flip": ((one > 0) != (deep > 0)).float().mean((1, 4))}


class PairedBellmanDefect:
    def __init__(self, model, data, depth=4):
        if not isinstance(depth, int) or depth < 1 or model.value_mode != "task_fqe":
            raise ValueError("Require positive integer depth and task-policy FQE")
        self.model, self.data, self.depth = model, data, depth

    def reference(self, obs):
        S, E, N, C, d = obs.shape
        return self.model.heads(obs.reshape(S, E*N*C, d)).mean(1).reshape(S, E, N, C, -1)

    def transition(self, obs, actions):
        m = self.model
        S, E, N, C, _ = obs.shape
        # Mỗi path giữ nguyên world member qua mọi depth, không trộn ensemble.
        out = m.world(torch.cat((obs, actions), -1).reshape(S*E, N*C, -1))
        out = out.reshape(S, E, N, C, m.d+2)
        raw_next = obs+out[..., :m.d]
        return raw_next.clamp(-20, 20), out[..., m.d]*m.rs, (out[..., m.d+1]-m.termination_weight.log()).sigmoid(), raw_next

    def tail(self, obs, tau):
        m = self.model
        S, E, N, C, d = obs.shape
        q = m.q_members(obs.reshape(S, E*N*C, d), self.reference(obs).reshape(S, E*N*C, m.a),
                        tau[:, None, :, None].expand(S, E, N, C).reshape(S, E*N*C)) * m.vs
        return q.reshape(S, 2, E, N, C).permute(0, 2, 3, 4, 1)

    @torch.no_grad()
    def scores(self, obs, tau, candidates=None, trace=False):
        m = self.model
        S, N, _ = obs.shape
        base = m.heads(obs).mean(1)
        candidates = m.candidates(obs, base, tau) if candidates is None else candidates
        C = candidates.shape[2]
        state = obs[:, None, :, None].expand(S, m.E, N, C, m.d)
        action = candidates[:, None].expand(S, m.E, N, C, m.a)
        weight = torch.ones(S, m.E, N, C, device=obs.device, dtype=obs.dtype)
        total = torch.zeros_like(weight)
        expansions, defects = [], []
        clipped = torch.zeros(S, N, device=obs.device)
        previous_tail = None
        for j in range(self.depth):
            if j:
                action = self.reference(state)
                previous_tail = self.tail(state, (tau-j).clamp(min=0))
            nxt, reward, probability, raw = self.transition(state, action)
            live = (tau > j)[:, None, :, None]
            weighted = weight*live
            total = total+(m.gamma**j)*weighted*reward
            next_weight = weighted*(1-probability)
            tail = self.tail(nxt, (tau-j-1).clamp(min=0))
            value = total[..., None]+(m.gamma**(j+1))*next_weight[..., None]*tail
            paired = value-value[..., :1, :]
            expansions.append(paired)
            if j:
                b = reward[..., None]+m.gamma*(1-probability[..., None])*tail-previous_tail
                wb = (m.gamma**j)*weighted[..., None]*b
                defects.append(wb-wb[..., :1, :])
            clipped += (raw.abs() > 20).float().mean((1, 3, 4))/self.depth
            state, weight = nxt, next_weight
        result = aggregate(expansions[0], expansions[-1], m.kappa)
        result.update(candidates=candidates, base=base, clipped_fraction=clipped)
        if trace:
            result.update(expansions=torch.stack(expansions), telescoping_terms=torch.stack(defects) if defects else
                          expansions[0].new_zeros((0, *expansions[0].shape)))
        return result


def choices(scores, mode, margin=0.):
    return select_positive(scores[KEYS[mode]]-margin)


@torch.no_grad()
def evaluate(method, cfg, episodes, seed0, out):
    m, D = method.model, method.data
    device = next(m.parameters()).device
    S = m.S
    envs = [env_for(D) for _ in range(S*episodes)]
    schedule = np.stack([np.random.default_rng(seed0+500000+j).random(D.t_max) < cfg["p_edit"] for j in range(episodes)])
    noise = np.stack([np.random.default_rng(seed0+700000+j).integers(5, cfg["candidates"], D.t_max) for j in range(episodes)])
    acceptance = np.zeros((S, episodes, D.t_max), bool)
    result, diagnostics = {}, {}
    try:
        for mode in MODES:
            started = time.time()
            returns = np.zeros((S, episodes)); lengths = np.zeros((S, episodes), int)
            terminal = np.zeros((S, episodes), int); truncation = np.zeros_like(terminal)
            edits = torch.zeros(S, episodes, dtype=torch.long, device=device)
            obs = np.stack([envs[s*episodes+j].reset(seed=seed0+j)[0] for s in range(S) for j in range(episodes)])
            alive = np.ones((S, episodes), bool)
            sums = dict(abs_defect=0., sign_flip=0., clipped_fraction=0., selected_gain=0.)
            count = calls = 0
            for t in range(D.t_max):
                if not alive.any():
                    break
                o = normalized(D, obs, device).view(S, episodes, -1)
                h = m.heads(o); base = h.mean(1); chosen = h[:, 0] if mode == "bc1" else base
                changed = torch.zeros(S, episodes, dtype=torch.bool, device=device)
                if mode == "random_replay":
                    mask = torch.as_tensor(acceptance[:, :, t], device=device)
                    if mask.any():
                        tau = torch.full((S, episodes), m.t_max-t, device=device)
                        cand = m.candidates(o, base, tau)
                        k = torch.as_tensor(noise[:, t], device=device)[None].expand(S, -1)
                        proposal = cand.gather(2, k[:, :, None, None].expand(S, episodes, 1, m.a)).squeeze(2)
                        chosen = torch.where(mask[..., None], proposal, base)
                        changed = mask & ((proposal-base).abs().amax(-1) > 1e-7)
                elif mode in KEYS and schedule[:, t].any():
                    slots = np.flatnonzero(schedule[:, t])
                    tau = torch.full((S, len(slots)), m.t_max-t, device=device)
                    scores = method.scores(o[:, slots], tau); calls += 1
                    k, gain = choices(scores, mode, cfg["gate_margin"])
                    allowed = edits[:, slots] < math.floor(cfg["edit_budget"]*(t+1)+1e-9)
                    proposal = scores["candidates"].gather(2, k[:, :, None, None].expand(S, len(slots), 1, m.a)).squeeze(2)
                    edit = allowed & (k > 0) & ((proposal-base[:, slots]).abs().amax(-1) > 1e-7)
                    chosen = base.clone(); chosen[:, slots] = torch.where(edit[..., None], proposal, base[:, slots])
                    changed[:, slots] = edit
                    live = torch.as_tensor(alive[:, slots], device=device); count += int(live.sum())
                    for key in ("abs_defect", "sign_flip"):
                        selected = scores[key].gather(-1, k[..., None]).squeeze(-1)
                        sums[key] += float(selected[live].sum())
                    sums["selected_gain"] += float(gain[live].sum())
                    sums["clipped_fraction"] += float(scores["clipped_fraction"][live].sum())
                edit_np = changed.cpu().numpy() & alive
                edits += torch.as_tensor(edit_np, device=device)
                if mode in KEYS and (edits > math.floor(cfg["edit_budget"]*(t+1)+1e-9)).any():
                    raise AssertionError("Prefix edit budget exceeded")
                if mode == "defect_p10":
                    acceptance[:, :, t] = edit_np
                actions = physical(D, chosen)
                for s, j in zip(*np.nonzero(alive)):
                    nxt, r, te, tr, _ = envs[s*episodes+j].step(actions[s, j]); obs[s*episodes+j] = nxt
                    returns[s, j] += r; lengths[s, j] += 1
                    if te or tr:
                        alive[s, j] = False; terminal[s, j] = int(te); truncation[s, j] = int(tr)
                if (t+1) % 250 == 0:
                    jsonl(out/"progress.jsonl", dict(event="rollout", dataset=D.name, mode=mode, step=t+1,
                                                  alive=int(alive.sum()), edits=int(edits.sum())))
            result[mode] = dict(returns=returns.tolist(), lengths=lengths.tolist(), terminated=terminal.tolist(),
                                truncated=truncation.tolist(), edits=edits.cpu().tolist(), seconds=time.time()-started)
            diagnostics[mode] = dict(scoring_calls=calls, scored_live_opportunities=count,
                                     means={k: v/count if count else None for k, v in sums.items()})
            if mode == "random_replay":
                difference = np.asarray(result[mode]["edits"])-np.asarray(result["defect_p10"]["edits"])
                diagnostics[mode].update(edit_count_difference=difference.tolist(), actual_counts_matched=bool((difference == 0).all()))
            print(f"{D.name} {mode}: raw={returns.mean():.3f} edits={int(edits.sum())}/{int(lengths.sum())} seconds={time.time()-started:.1f}", flush=True)
            jsonl(out/"progress.jsonl", dict(event="mode_complete", dataset=D.name, mode=mode, raw_mean=float(returns.mean())))
    finally:
        for env in envs:
            env.close()
    return dict(phase="exploratory_online_validation", reset_seeds=list(range(seed0, seed0+episodes)),
                modes=result, summary=pro.summarize(result, D.ref), diagnostics=diagnostics,
                uncertainty_unit="training seed conditional on fixed paired reset panel; no significance claim")


@torch.no_grad()
def oracle(method, cfg, seed0, t, out):
    """Label simulator chỉ xuất ra log sau chọn action; không đưa vào gate."""
    m, D = method.model, method.data
    device = next(m.parameters()).device
    S, C = m.S, cfg["candidates"]
    refs = [env_for(D) for _ in range(S)]; branches = [env_for(D) for _ in range(S*C)]
    replay_error = 0.
    try:
        for env in branches:
            env.reset(seed=seed0)
        obs = np.stack([env.reset(seed=seed0)[0] for env in refs]); active = np.ones(S, bool)
        for _ in range(t):
            actions = physical(D, m.heads(normalized(D, obs, device).view(S, 1, -1)).mean(1)[:, 0])
            for s in np.flatnonzero(active):
                nxt, _, te, tr, _ = refs[s].step(actions[s]); obs[s] = nxt
                if te or tr:
                    active[s] = False
        states = [snapshot(env) for env in refs]
        scores = method.scores(normalized(D, obs, device).view(S, 1, -1), torch.full((S, 1), m.t_max-t, device=device))
        selected = {mode: choices(scores, mode, cfg["gate_margin"])[0][:, 0].cpu().tolist() for mode in KEYS}
        first = scores["candidates"][:, 0]
        # Clone cache và wrapper phải replay đúng step của env gốc.
        for s in np.flatnonzero(active):
            ref_action = physical(D, first)[s, 0]
            restore(branches[s*C], states[s]); a = branches[s*C].step(ref_action)
            b = refs[s].step(ref_action); restore(refs[s], states[s])
            error = max(float(np.max(np.abs(a[0]-b[0]))), abs(a[1]-b[1]))
            if error > 1e-8 or a[2:4] != b[2:4]:
                raise AssertionError(f"Clone replay failed: {error}")
            replay_error = max(replay_error, error)
        observations = np.repeat(obs[:, None], C, axis=1); alive = np.repeat(active[:, None], C, axis=1)
        returns = np.zeros((S, C))
        for s in np.flatnonzero(active):
            for c in range(C):
                restore(branches[s*C+c], states[s])
        for step in range(t, D.t_max):
            if not alive.any():
                break
            actions = physical(D, first if step == t else m.heads(normalized(D, observations, device)).mean(1))
            for s, c in zip(*np.nonzero(alive)):
                nxt, r, te, tr, _ = branches[s*C+c].step(actions[s, c]); observations[s, c] = nxt
                returns[s, c] += m.gamma**(step-t)*r
                if te or tr:
                    alive[s, c] = False
        rows = []
        for s in np.flatnonzero(active):
            delta = returns[s]-returns[s, 0]
            selectors = {}
            for mode, key in KEYS.items():
                k = selected[mode][s]; estimate = scores[key][s, 0].cpu().numpy()[1:]
                rho = float(spearmanr(estimate, delta[1:]).statistic) if np.std(estimate) > 0 and np.std(delta[1:]) > 0 else None
                selectors[mode] = dict(candidate=k, true_advantage=float(delta[k]), false_positive=bool(k and delta[k] <= 0),
                                       random_expected_advantage_same_acceptance=float(delta[5:].mean()) if k else 0.,
                                       spearman=rho if rho is None or math.isfinite(rho) else None)
            row = dict(dataset=D.name, training_seed=cfg["seeds"][s], reset_seed=seed0, time=t,
                       true_returns=returns[s].tolist(), true_advantages=delta.tolist(), selectors=selectors,
                       estimates={key: scores[key][s, 0].cpu().tolist() for key in (*KEYS.values(), "abs_defect", "sign_flip")},
                       labels_used_for_training=False)
            rows.append(row); jsonl(out/"oracle.jsonl", row)
        print(f"{D.name} oracle: {len(rows)} states x {C} candidates; replay error={replay_error}", flush=True)
        return dict(states=len(rows), reset_seed=seed0, time=t, restoration_max_error=replay_error,
                    labels_used_for_training=False, selection="one predeclared time on BC trajectory; surviving training seeds only")
    finally:
        for env in refs+branches:
            env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, default=pro.HERE.parents[2]/"experiments/logs/pro_pilot_four_3seed_20261005")
    parser.add_argument("--data-root", type=Path, default=pro.HERE.parents[2]/"data_minari")
    parser.add_argument("--datasets", nargs="+", default=["hopper-medium", "walker2d-medium", "halfcheetah-medium", "ant-medium"])
    parser.add_argument("--episodes", type=int, default=6)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--validation-seed0", type=int, default=6810000)
    parser.add_argument("--oracle-seed0", type=int, default=7810000)
    parser.add_argument("--oracle-time", type=int, default=20)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if min(args.episodes, args.depth, args.threads) < 1 or args.oracle_time < 0:
        raise ValueError("Invalid sizes")
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError("Require new output directory")
    if not set(args.datasets) <= set(pro.core.DATASETS) or len(args.datasets) != len(set(args.datasets)):
        raise ValueError("Unknown or duplicate datasets")
    args.out.mkdir(parents=True, exist_ok=True); torch.set_num_threads(args.threads)
    paths = [Path(__file__), pro.HERE.parent/"run_talp_cpu.py", pro.HERE/"talp10_residual_transport.py",
             pro.HERE/"talp10_pro.py", pro.HERE/"talp10_core.py", pro.HERE/"talp10_protocol.py"]
    source = {p.name: file_hash(p) for p in paths}
    import shutil
    (args.out/"sources").mkdir()
    for p in paths:
        shutil.copyfile(p, args.out/"sources"/p.name)
    protocol = dict(version=VERSION, exploratory=True, primary="defect_p10", modes=MODES,
                    arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                    source_sha256=source, packages={n: package_version(n) for n in ("torch", "numpy", "h5py", "gymnasium", "mujoco", "scipy")},
                    checkpoint_sha256={n: file_hash(args.checkpoint_dir/f"{n}.pt") for n in args.datasets},
                    prereg_sha256=file_hash(pro.HERE.parents[2]/"docs/research/prereg/PREREG_PAIRED_BELLMAN_DEFECT_20261005.md"),
                    oracle_use="diagnostic only, after choices; no fitting", offline_holdout_use="no labels used in new method",
                    claim_status="candidate mechanism, no safe improvement or novelty verification")
    protocol["signature"] = pro.stable_hash(protocol); write_json(args.out/"protocol.json", protocol)
    completed = []
    for name in args.datasets:
        print(f"{name}: verifying source/checkpoint/data", flush=True)
        ck = torch.load(args.checkpoint_dir/f"{name}.pt", map_location="cpu", weights_only=False); cfg = ck["config"]
        if ck["dataset"] != name or ck.get("smoke") or ck["signature"] != pro.stable_hash(pro.provenance(cfg, args.data_root)):
            raise ValueError("Original checkpoint provenance mismatch")
        panels = [set(range(args.validation_seed0, args.validation_seed0+args.episodes)), {args.oracle_seed0},
                  set(range(cfg["validation_seed0"], cfg["validation_seed0"]+cfg["eval_episodes"])),
                  set(range(cfg["test_seed0"], cfg["test_seed0"]+cfg["eval_episodes"])),
                  set(range(5810000, 5810050)), set(range(3810000, 3810006)), {4810000}]
        if any(panels[i] & panels[j] for i in range(len(panels)) for j in range(i)):
            raise ValueError("Panels overlap")
        D = pro.load_data(name, cfg, args.data_root, torch.device("cpu"))
        if D.provenance != ck["data"] or args.oracle_time >= D.t_max or any(r["seed"] in panels[0] | panels[1] for r in D.records):
            raise ValueError("Data mismatch or invalid diagnostic panel")
        m = pro.TALPPro(D, cfg); m.load_state_dict(ck["model"]); m.requires_grad_(False); m.eval()
        method = PairedBellmanDefect(m, D, args.depth)
        result = dict(version=VERSION, exploratory=True, dataset=name, signature=protocol["signature"], config=cfg,
                      data=D.provenance, depth=args.depth)
        result["evaluation"] = evaluate(method, cfg, args.episodes, args.validation_seed0, args.out)
        write_json(args.out/f"{name}_validation.json", result)
        result["oracle"] = oracle(method, cfg, args.oracle_seed0, args.oracle_time, args.out)
        write_json(args.out/f"{name}_validation.json", result); completed.append(name)
        del method, m, D
    write_json(args.out/"verification.json", dict(datasets_completed=completed, online_test_used=False,
               oracle_labels_used_for_training=False, checkpoint_unchanged=all(file_hash(args.checkpoint_dir/f"{n}.pt") == h
               for n, h in protocol["checkpoint_sha256"].items()), source_unchanged=all(file_hash(pro.HERE/n) == h for n, h in source.items())))


if __name__ == "__main__":
    main()
