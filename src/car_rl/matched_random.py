"""Matched-coverage and matched-perturbation-norm random controls for CAR-RL."""
from __future__ import annotations

import math
from typing import Any

import numpy as np


def prefix_budget_allows(edits_so_far: int, step_t: int, edit_budget: float = 0.1) -> bool:
    """Enforce C11 prefix edit budget: edits < floor(edit_budget * (t + 1) + 1e-9)."""
    if step_t < 0 or edits_so_far < 0:
        raise ValueError(f"Negative step_t={step_t} or edits_so_far={edits_so_far}")
    limit = math.floor(float(edit_budget) * (int(step_t) + 1) + 1e-9)
    return int(edits_so_far) < limit


def select_matched_random_candidate(
    bank_actions: np.ndarray,
    base_action: np.ndarray,
    rng: np.random.Generator,
    mode: str = "uniform",
    target_norm: float | None = None,
    band_k: int = 3,
    exclude_index: int | None = None,
) -> tuple[int, np.ndarray, float]:
    """Sample a non-baseline candidate from the locked bank uniformly or matched in L2 norm."""
    bank = np.asarray(bank_actions, dtype=float)
    base = np.asarray(base_action, dtype=float)
    if bank.ndim != 2 or base.ndim != 1 or bank.shape[1] != base.shape[0] or bank.shape[0] < 2:
        raise ValueError(f"Invalid shapes bank={bank.shape}, base={base.shape}")
    if mode not in ("uniform", "norm_matched"):
        raise ValueError(f"Unknown matched random mode: {mode}")

    C = bank.shape[0]
    pool = [i for i in range(1, C) if exclude_index is None or i != exclude_index]
    if not pool:
        pool = list(range(1, C))

    norms = np.linalg.norm(bank - base[None, :], axis=-1)
    if mode == "uniform":
        idx = int(rng.choice(pool))
        return idx, bank[idx].copy(), float(norms[idx])

    goal = float(np.median(norms[pool])) if target_norm is None else float(target_norm)
    ranked = sorted(pool, key=lambda i: (abs(float(norms[i]) - goal), i))
    band = ranked[: max(1, min(int(band_k), len(ranked)))]
    idx = int(rng.choice(band))
    return idx, bank[idx].copy(), float(norms[idx])


class MatchedCoverageTracker:
    """Closed-loop controller matching a reference selector's actual edit rate & perturbation scale."""

    def __init__(
        self,
        *,
        edit_budget: float = 0.1,
        target_edit_rate: float | None = None,
        stage_edit_rates: dict[str, float] | None = None,
        target_norms: np.ndarray | list[float] | None = None,
        mode: str = "uniform",
        band_k: int = 3,
        schedule_p: float = 1.0,
        early_end: int = 100,
        mid_end: int = 300,
        deficit_gain: float = 0.25,
    ) -> None:
        if mode not in ("uniform", "norm_matched"):
            raise ValueError(f"Invalid mode: {mode}")
        if not (0.0 < float(schedule_p) <= 1.0):
            raise ValueError(f"schedule_p must be in (0, 1], got {schedule_p}")
        self.edit_budget = float(edit_budget)
        self.target_edit_rate = None if target_edit_rate is None else float(target_edit_rate)
        self.stage_edit_rates = dict(stage_edit_rates) if stage_edit_rates else None
        self.target_norms = None if target_norms is None or len(target_norms) == 0 else np.asarray(target_norms, dtype=float)
        self.mode = mode
        self.band_k = int(band_k)
        self.schedule_p = float(schedule_p)
        self.early_end = int(early_end)
        self.mid_end = int(mid_end)
        self.deficit_gain = float(deficit_gain)

        self.total_steps = 0
        self.total_edits = 0
        self.recorded_norms: list[float] = []

    def stage_for_step(self, step_t: int) -> str:
        if step_t < self.early_end:
            return "early"
        if step_t < self.mid_end:
            return "mid"
        return "late"

    def desired_rate(self, step_t: int) -> float:
        stage = self.stage_for_step(step_t)
        if self.stage_edit_rates and stage in self.stage_edit_rates:
            return float(self.stage_edit_rates[stage])
        if self.target_edit_rate is not None:
            return self.target_edit_rate
        return self.edit_budget

    def step_accept_probability(self, step_t: int) -> float:
        rate = max(0.0, min(self.edit_budget, self.desired_rate(step_t)))
        if self.total_steps > 0:
            current_rate = self.total_edits / self.total_steps
            rate = max(0.0, min(1.0, rate + self.deficit_gain * (rate - current_rate)))
        return max(0.0, min(1.0, rate / self.schedule_p))

    def decide_and_select(
        self,
        step_t: int,
        edits_so_far: int,
        bank_actions: np.ndarray,
        base_action: np.ndarray,
        rng: np.random.Generator,
        sched_open: bool = True,
        exclude_index: int | None = None,
    ) -> tuple[int, np.ndarray, float, bool]:
        """Decide whether to edit at step_t under prefix budget and return chosen candidate."""
        base = np.asarray(base_action, dtype=float)
        self.total_steps += 1
        if not sched_open or not prefix_budget_allows(edits_so_far, step_t, self.edit_budget):
            return 0, base.copy(), 0.0, False

        p_accept = self.step_accept_probability(step_t)
        if float(rng.random()) >= p_accept:
            return 0, base.copy(), 0.0, False

        target_norm = None
        if self.mode == "norm_matched" and self.target_norms is not None and self.target_norms.size > 0:
            target_norm = float(self.target_norms[int(rng.integers(0, self.target_norms.size))])

        idx, chosen, chosen_norm = select_matched_random_candidate(
            bank_actions,
            base,
            rng,
            mode=self.mode,
            target_norm=target_norm,
            band_k=self.band_k,
            exclude_index=exclude_index,
        )
        edited = bool(idx > 0 and float(np.max(np.abs(chosen - base))) > 1e-7)
        if edited:
            self.total_edits += 1
            self.recorded_norms.append(chosen_norm)
            return idx, chosen, chosen_norm, True
        return 0, base.copy(), 0.0, False

    def stats(self) -> dict[str, Any]:
        norms = np.asarray(self.recorded_norms, dtype=float)
        return {
            "steps": int(self.total_steps),
            "edits": int(self.total_edits),
            "edit_rate": float(self.total_edits / self.total_steps) if self.total_steps else 0.0,
            "mean_norm": float(norms.mean()) if norms.size else 0.0,
            "median_norm": float(np.median(norms)) if norms.size else 0.0,
        }


def summarize_coverage_match(
    ref_stats: dict[str, Any],
    ctrl_stats: dict[str, Any],
    rate_tol: float = 0.005,
    norm_rel_tol: float = 0.15,
) -> dict[str, Any]:
    """Audit how closely a control matches reference edit coverage and perturbation scale."""
    ref_rate = float(ref_stats["edit_rate"])
    ctrl_rate = float(ctrl_stats["edit_rate"])
    rate_abs_diff = abs(ctrl_rate - ref_rate)
    rate_rel_diff = (rate_abs_diff / ref_rate) if ref_rate > 1e-9 else (0.0 if rate_abs_diff <= 1e-9 else None)

    out: dict[str, Any] = {
        "ref_edit_rate": ref_rate,
        "ctrl_edit_rate": ctrl_rate,
        "edit_rate_abs_diff": float(rate_abs_diff),
        "edit_rate_rel_diff": None if rate_rel_diff is None else float(rate_rel_diff),
        "coverage_matched": bool(rate_abs_diff <= float(rate_tol)),
    }

    if "edits_by_episode" in ref_stats and "edits_by_episode" in ctrl_stats:
        ref_ep = np.asarray(ref_stats["edits_by_episode"], dtype=int)
        ctrl_ep = np.asarray(ctrl_stats["edits_by_episode"], dtype=int)
        if ref_ep.shape == ctrl_ep.shape and ref_ep.size > 0:
            out["episode_exact_edit_match_frac"] = float(np.mean(ref_ep == ctrl_ep))
            out["episode_mean_abs_edit_diff"] = float(np.mean(np.abs(ref_ep - ctrl_ep)))

    ref_mean_norm = ref_stats.get("mean_norm")
    ctrl_mean_norm = ctrl_stats.get("mean_norm")
    if ref_mean_norm is not None and ctrl_mean_norm is not None and float(ref_mean_norm) > 1e-9:
        mean_ratio = float(ctrl_mean_norm) / float(ref_mean_norm)
        out["mean_norm_ratio"] = mean_ratio
        out["norm_matched"] = bool(abs(mean_ratio - 1.0) <= float(norm_rel_tol))
    else:
        out["mean_norm_ratio"] = None
        out["norm_matched"] = None

    ref_med = ref_stats.get("median_norm")
    ctrl_med = ctrl_stats.get("median_norm")
    if ref_med is not None and ctrl_med is not None and float(ref_med) > 1e-9:
        out["median_norm_ratio"] = float(ctrl_med) / float(ref_med)
    else:
        out["median_norm_ratio"] = None

    return out
