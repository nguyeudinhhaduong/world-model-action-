"""Pure-NumPy counterfactual ranking diagnostics and paired error decomposition for CAR-RL."""
from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np


def spearman_ranks(values: np.ndarray) -> np.ndarray:
    """Compute tie-averaged ranks matching probe_talp_c11.ranks."""
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D array, got shape {arr.shape}")
    order = np.argsort(arr, kind="stable")
    rank = np.empty(len(arr), dtype=float)
    i = 0
    while i < len(arr):
        j = i + 1
        while j < len(arr) and arr[order[j]] == arr[order[i]]:
            j += 1
        rank[order[i:j]] = 0.5 * (i + j - 1)
        i = j
    return rank


def spearman_rho(x: np.ndarray, y: np.ndarray) -> float | None:
    """Tie-aware Spearman rank correlation; returns None if either input is constant."""
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    if xa.shape != ya.shape or xa.ndim != 1 or len(xa) < 2:
        return None
    rx = spearman_ranks(xa)
    ry = spearman_ranks(ya)
    if np.std(rx) == 0.0 or np.std(ry) == 0.0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def _validate_same_1d(*arrays: np.ndarray) -> tuple[np.ndarray, ...]:
    parsed = tuple(np.asarray(a, dtype=float) for a in arrays)
    shapes = {a.shape for a in parsed}
    if len(shapes) != 1 or parsed[0].ndim != 1 or parsed[0].size == 0:
        raise ValueError(f"Expected non-empty matching 1D arrays, got shapes {[a.shape for a in parsed]}")
    if any(not np.isfinite(a).all() for a in parsed):
        raise ValueError("Non-finite values in paired error inputs")
    return parsed


def decompose_paired_errors(
    model_delta: np.ndarray,
    real_tail_delta: np.ndarray,
    oracle_delta: np.ndarray,
    *,
    skip_baseline: bool = False,
) -> dict[str, float | None]:
    """Decompose total paired advantage error into 1-step world error and tail critic error.

    Identity: (model_delta - oracle_delta) == (model_delta - real_tail_delta) + (real_tail_delta - oracle_delta).
    """
    m, r, o = _validate_same_1d(model_delta, real_tail_delta, oracle_delta)
    if skip_baseline:
        m, r, o = m[1:], r[1:], o[1:]
        if m.size == 0:
            raise ValueError("No non-baseline candidates remaining after skipping baseline")

    world_err = m - r
    tail_err = r - o
    total_err = m - o
    identity_max_abs_diff = float(np.max(np.abs(total_err - (world_err + tail_err))))

    world_rmse = float(np.sqrt(np.mean(world_err ** 2)))
    tail_rmse = float(np.sqrt(np.mean(tail_err ** 2)))
    total_rmse = float(np.sqrt(np.mean(total_err ** 2)))
    cov = float(np.mean((world_err - np.mean(world_err)) * (tail_err - np.mean(tail_err))))

    std_w = float(np.std(world_err))
    std_t = float(np.std(tail_err))
    pearson_r = float(cov / (std_w * std_t)) if std_w > 1e-12 and std_t > 1e-12 else None
    ratio = float(tail_rmse / world_rmse) if world_rmse > 1e-12 else None

    return {
        "n_candidates": int(m.size),
        "world_signed_mean": float(np.mean(world_err)),
        "tail_signed_mean": float(np.mean(tail_err)),
        "total_signed_mean": float(np.mean(total_err)),
        "world_mae": float(np.mean(np.abs(world_err))),
        "tail_mae": float(np.mean(np.abs(tail_err))),
        "total_mae": float(np.mean(np.abs(total_err))),
        "world_rmse": world_rmse,
        "tail_rmse": tail_rmse,
        "total_rmse": total_rmse,
        "error_covariance": cov,
        "error_pearson_r": pearson_r,
        "tail_to_world_rmse_ratio": ratio,
        "identity_max_abs_diff": identity_max_abs_diff,
    }


def decompose_duration_errors(
    pred_L_delta: np.ndarray,
    pred_U_delta: np.ndarray,
    true_L_delta: np.ndarray,
    true_U_delta: np.ndarray,
    mu_raw: float,
    vs: float,
    *,
    skip_baseline: bool = False,
) -> dict[str, float | None]:
    """Decompose raw advantage error into duration (mu * eps_L) and centered-return (vs * eps_U).

    Unit convention matching C11Model.components:
    - L is discounted alive duration in steps, so mu_raw * L is in raw return units.
    - U is discounted centered return normalized by vs (train return std), so vs * U is in raw return units.
    """
    pl, pu, tl, tu = _validate_same_1d(pred_L_delta, pred_U_delta, true_L_delta, true_U_delta)
    if skip_baseline:
        pl, pu, tl, tu = pl[1:], pu[1:], tl[1:], tu[1:]
        if pl.size == 0:
            raise ValueError("No non-baseline candidates remaining after skipping baseline")

    mu = float(mu_raw)
    scale = float(vs)
    eps_L_raw = mu * (pl - tl)
    eps_U_raw = scale * (pu - tu)
    eps_A_raw = eps_L_raw + eps_U_raw
    pred_A_raw = mu * pl + scale * pu
    true_A_raw = mu * tl + scale * tu
    identity_max_abs_diff = float(np.max(np.abs((pred_A_raw - true_A_raw) - eps_A_raw)))

    cov = float(np.mean((eps_L_raw - np.mean(eps_L_raw)) * (eps_U_raw - np.mean(eps_U_raw))))
    std_l = float(np.std(eps_L_raw))
    std_u = float(np.std(eps_U_raw))
    pearson_r = float(cov / (std_l * std_u)) if std_l > 1e-12 and std_u > 1e-12 else None

    return {
        "n_candidates": int(pl.size),
        "eps_L_mean_raw": float(np.mean(eps_L_raw)),
        "eps_U_mean_raw": float(np.mean(eps_U_raw)),
        "eps_A_mean_raw": float(np.mean(eps_A_raw)),
        "eps_L_rmse_raw": float(np.sqrt(np.mean(eps_L_raw ** 2))),
        "eps_U_rmse_raw": float(np.sqrt(np.mean(eps_U_raw ** 2))),
        "eps_A_rmse_raw": float(np.sqrt(np.mean(eps_A_raw ** 2))),
        "eps_LU_covariance_raw": cov,
        "eps_LU_pearson_r": pearson_r,
        "identity_max_abs_diff": identity_max_abs_diff,
    }


def evaluate_bank_selectors(
    true_delta: np.ndarray,
    scores_by_selector: dict[str, np.ndarray],
    proposal_index: int = 4,
    rng_seed: int = 20261204,
) -> dict[str, Any]:
    """Evaluate selectors and bank headroom on a single locked candidate bank."""
    td = np.asarray(true_delta, dtype=float)
    if td.ndim != 1 or td.size < 2 or not np.isfinite(td).all():
        raise ValueError(f"Expected finite 1D true_delta with C>=2, got {td.shape}")
    if not np.isclose(td[0], 0.0, atol=1e-7):
        raise ValueError(f"Baseline candidate index 0 must have true_delta==0, got {td[0]}")
    if not (1 <= proposal_index < td.size):
        raise ValueError(f"proposal_index {proposal_index} out of range for C={td.size}")

    headroom = float(max(0.0, np.max(td)))
    pos_frac = float(np.mean(td[1:] > 0.0))
    selectors: dict[str, dict[str, Any]] = {}

    for name, raw_scores in scores_by_selector.items():
        scores = np.asarray(raw_scores, dtype=float)
        if scores.shape != td.shape or not np.isfinite(scores).all():
            raise ValueError(f"Selector '{name}' scores shape {scores.shape} != {td.shape}")
        k = int(np.argmax(scores))
        if k == 0 or scores[k] <= 0.0:
            k = 0
        adv = float(td[k])
        selectors[name] = {
            "candidate": k,
            "edited": bool(k > 0),
            "true_advantage": adv,
            "regret": float(headroom - adv),
            "false_positive": bool(k > 0 and adv <= 0.0),
            "sign_error_rate": float(np.mean((scores[1:] > 0.0) != (td[1:] > 0.0))),
            "spearman_rho": spearman_rho(scores[1:], td[1:]),
        }

    prop_adv = float(td[proposal_index])
    selectors["proposal"] = {
        "candidate": int(proposal_index),
        "edited": True,
        "true_advantage": prop_adv,
        "regret": float(headroom - prop_adv),
        "false_positive": bool(prop_adv <= 0.0),
        "sign_error_rate": None,
        "spearman_rho": None,
    }

    rand_exp_adv = float(np.mean(td[1:]))
    selectors["random_bank_expected"] = {
        "candidate": None,
        "edited": True,
        "true_advantage": rand_exp_adv,
        "regret": float(headroom - rand_exp_adv),
        "false_positive": float(np.mean(td[1:] <= 0.0)),
        "sign_error_rate": None,
        "spearman_rho": None,
    }

    rng = np.random.default_rng(rng_seed)
    rk = int(rng.integers(1, td.size))
    rand_draw_adv = float(td[rk])
    selectors["random_bank_draw"] = {
        "candidate": rk,
        "edited": True,
        "true_advantage": rand_draw_adv,
        "regret": float(headroom - rand_draw_adv),
        "false_positive": bool(rand_draw_adv <= 0.0),
        "sign_error_rate": None,
        "spearman_rho": None,
    }

    ok = int(np.argmax(td))
    if td[ok] <= 0.0:
        ok = 0
    selectors["oracle_best"] = {
        "candidate": ok,
        "edited": bool(ok > 0),
        "true_advantage": float(td[ok]),
        "regret": 0.0,
        "false_positive": False,
        "sign_error_rate": None,
        "spearman_rho": None,
    }

    return {
        "bank_headroom": headroom,
        "positive_candidate_fraction": pos_frac,
        "selectors": selectors,
    }


def paired_seed_bootstrap_ci(
    seed_values: np.ndarray | list[float],
    n_boot: int = 20000,
    seed: int = 20261204,
) -> dict[str, Any]:
    """Compute mean and 95% bootstrap CI with training seeds as the independent unit."""
    arr = np.asarray(seed_values, dtype=float)
    if arr.ndim != 1 or arr.size == 0 or not np.isfinite(arr).all():
        raise ValueError(f"Expected non-empty finite 1D seed_values, got shape {arr.shape}")
    mean_val = float(arr.mean())
    if arr.size == 1:
        ci95 = [mean_val, mean_val]
        std_seed = 0.0
    else:
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
        boot = arr[idx].mean(axis=1)
        ci95 = np.quantile(boot, [0.025, 0.975]).tolist()
        std_seed = float(arr.std(ddof=1))
    return {
        "mean": mean_val,
        "std_seed": std_seed,
        "ci95_seed": [float(ci95[0]), float(ci95[1])],
        "n_seeds": int(arr.size),
        "seeds_positive": int(np.sum(arr > 0.0)),
        "by_seed": arr.tolist(),
    }


def _aggregate_group(group_rows: list[dict[str, Any]], n_boot: int, seed: int) -> dict[str, Any]:
    by_seed: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in group_rows:
        by_seed[int(row["training_seed"])].append(row)
    seeds = sorted(by_seed)

    def seed_means(extractor) -> list[float] | None:
        vals = []
        for sd in seeds:
            items = [extractor(r) for r in by_seed[sd]]
            items = [float(v) for v in items if v is not None]
            if not items:
                return None
            vals.append(float(np.mean(items)))
        return vals

    summary: dict[str, Any] = {
        "n_rows": len(group_rows),
        "n_seeds": len(seeds),
        "training_seeds": seeds,
        "bank_headroom": paired_seed_bootstrap_ci(seed_means(lambda r: r["bank_headroom"]), n_boot, seed),
        "positive_candidate_fraction": paired_seed_bootstrap_ci(
            seed_means(lambda r: r["positive_candidate_fraction"]), n_boot, seed
        ),
        "selectors": {},
        "error_decomposition": {},
    }

    selector_names = sorted(group_rows[0]["selectors"])
    for sname in selector_names:
        sel_block: dict[str, Any] = {}
        for field, out_name in (
            ("true_advantage", "true_advantage"),
            ("regret", "regret"),
            ("false_positive", "false_positive_rate"),
            ("edited", "edit_rate"),
            ("sign_error_rate", "sign_error_rate"),
            ("spearman_rho", "spearman_rho"),
        ):
            vals = seed_means(lambda r, sn=sname, fk=field: r["selectors"][sn].get(fk))
            if vals is not None:
                sel_block[out_name] = paired_seed_bootstrap_ci(vals, n_boot, seed)
        summary["selectors"][sname] = sel_block

    for metric in (
        "world_rmse",
        "tail_rmse",
        "total_rmse",
        "world_signed_mean",
        "tail_signed_mean",
        "error_covariance",
        "tail_to_world_rmse_ratio",
    ):
        vals = seed_means(lambda r, m=metric: r.get("error_decomposition", {}).get(m))
        if vals is not None:
            summary["error_decomposition"][metric] = paired_seed_bootstrap_ci(vals, n_boot, seed)

    if any("duration_decomposition" in r and r["duration_decomposition"] is not None for r in group_rows):
        dur_block: dict[str, Any] = {}
        for metric in (
            "eps_L_mean_raw",
            "eps_U_mean_raw",
            "eps_L_rmse_raw",
            "eps_U_rmse_raw",
            "eps_A_rmse_raw",
            "eps_LU_covariance_raw",
        ):
            vals = seed_means(lambda r, m=metric: (r.get("duration_decomposition") or {}).get(m))
            if vals is not None:
                dur_block[metric] = paired_seed_bootstrap_ci(vals, n_boot, seed)
        summary["duration_decomposition"] = dur_block

    return summary


def aggregate_probe_rows(
    rows: list[dict[str, Any]],
    n_boot: int = 20000,
    seed: int = 20261204,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Aggregate probe rows per (dataset, stage) and (dataset, 'all') using seed-level bootstrap."""
    if not rows:
        return {}
    by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_dataset[str(row["dataset"])].append(row)

    out: dict[str, dict[str, dict[str, Any]]] = {}
    for dataset, drows in by_dataset.items():
        ds_summary: dict[str, dict[str, Any]] = {}
        by_stage: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in drows:
            by_stage[str(row["stage"])].append(row)
        for stage, srows in sorted(by_stage.items()):
            ds_summary[stage] = _aggregate_group(srows, n_boot, seed)
        ds_summary["all"] = _aggregate_group(drows, n_boot, seed)
        out[dataset] = ds_summary
    return out
