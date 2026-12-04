"""Pure-NumPy unit tests for CAR-RL ranking diagnostics, matched random controls, and v6 probe CLI."""
from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

REPO = Path(__file__).resolve().parents[1]
SRC_CAR_RL = REPO / "src" / "car_rl"
if str(SRC_CAR_RL) not in sys.path:
    sys.path.insert(0, str(SRC_CAR_RL))

import matched_random as mr  # noqa: E402
import oracle_probe_v6 as op  # noqa: E402
import ranking_metrics as rm  # noqa: E402


class TestCarRlDiagnostics(unittest.TestCase):
    def test_error_decomposition_identity_exact(self) -> None:
        rng = np.random.default_rng(101)
        oracle = rng.normal(0.0, 20.0, size=15)
        world_err_true = rng.normal(1.5, 3.0, size=15)
        tail_err_true = 2.0 * world_err_true + rng.normal(-4.0, 8.0, size=15)
        real_tail = oracle + tail_err_true
        model = real_tail + world_err_true

        pos_cov = rm.decompose_paired_errors(model, real_tail, oracle)
        self.assertLess(pos_cov["identity_max_abs_diff"], 1e-10)
        self.assertGreater(pos_cov["error_covariance"], 0.0)
        self.assertIsNotNone(pos_cov["error_pearson_r"])
        self.assertGreater(pos_cov["error_pearson_r"], 0.0)
        self.assertAlmostEqual(
            pos_cov["tail_to_world_rmse_ratio"],
            pos_cov["tail_rmse"] / pos_cov["world_rmse"],
            places=10,
        )

        # Negative error correlation (cancellation): world_err opposes tail_err
        canceling_model = real_tail - 1.8 * tail_err_true
        neg_cov = rm.decompose_paired_errors(canceling_model, real_tail, oracle)
        self.assertLess(neg_cov["identity_max_abs_diff"], 1e-10)
        self.assertLess(neg_cov["error_covariance"], 0.0)
        self.assertLess(neg_cov["total_rmse"], neg_cov["world_rmse"] + neg_cov["tail_rmse"])

    def test_duration_error_decomposition_identity(self) -> None:
        rng = np.random.default_rng(202)
        mu_raw = 3.25
        vs = 450.0
        true_L = rng.uniform(-50.0, 80.0, size=15)
        true_U = rng.normal(0.0, 0.2, size=15)
        pred_L = true_L + rng.normal(2.0, 12.0, size=15)
        pred_U = true_U + rng.normal(-0.01, 0.05, size=15)

        res = rm.decompose_duration_errors(pred_L, pred_U, true_L, true_U, mu_raw, vs)
        self.assertLess(res["identity_max_abs_diff"], 1e-9)
        expected_eps_L = mu_raw * (pred_L - true_L)
        expected_eps_U = vs * (pred_U - true_U)
        self.assertAlmostEqual(res["eps_L_mean_raw"], float(np.mean(expected_eps_L)), places=10)
        self.assertAlmostEqual(res["eps_U_mean_raw"], float(np.mean(expected_eps_U)), places=10)
        self.assertAlmostEqual(
            res["eps_A_mean_raw"],
            float(np.mean(expected_eps_L + expected_eps_U)),
            places=10,
        )

    def test_selector_evaluation_invariants(self) -> None:
        true_delta = np.array([0.0, -5.0, 3.0, 10.0, 6.0, -2.0], dtype=float)
        # direct_q picks index 1 (-5.0 -> false positive)
        # guard has all non-positive scores -> must abstain to 0
        # oracle-aligned scores pick index 3 (+10.0 -> 0 regret)
        scores = {
            "direct_q": np.array([0.0, 4.0, 1.0, -1.0, 0.5, -3.0]),
            "guard": np.array([0.0, -0.5, -1.0, -0.2, -0.1, -2.0]),
            "aligned": np.array([0.0, -2.0, 2.0, 8.0, 5.0, -1.0]),
        }
        out = rm.evaluate_bank_selectors(true_delta, scores, proposal_index=4, rng_seed=77)
        self.assertAlmostEqual(out["bank_headroom"], 10.0, places=10)
        self.assertAlmostEqual(out["positive_candidate_fraction"], 3.0 / 5.0, places=10)

        sel = out["selectors"]
        self.assertEqual(sel["oracle_best"]["candidate"], 3)
        self.assertAlmostEqual(sel["oracle_best"]["regret"], 0.0, places=10)
        self.assertFalse(sel["oracle_best"]["false_positive"])

        self.assertEqual(sel["proposal"]["candidate"], 4)
        self.assertAlmostEqual(sel["proposal"]["true_advantage"], 6.0, places=10)
        self.assertAlmostEqual(sel["proposal"]["regret"], 4.0, places=10)

        self.assertEqual(sel["direct_q"]["candidate"], 1)
        self.assertTrue(sel["direct_q"]["false_positive"])
        self.assertGreaterEqual(sel["direct_q"]["regret"], 0.0)

        self.assertEqual(sel["guard"]["candidate"], 0)
        self.assertFalse(sel["guard"]["edited"])
        self.assertAlmostEqual(sel["guard"]["true_advantage"], 0.0, places=10)
        self.assertFalse(sel["guard"]["false_positive"])

        self.assertAlmostEqual(
            sel["random_bank_expected"]["true_advantage"],
            float(np.mean(true_delta[1:])),
            places=10,
        )
        self.assertAlmostEqual(
            sel["random_bank_expected"]["false_positive"],
            2.0 / 5.0,
            places=10,
        )

        # Spearman tie & constant input handling
        self.assertIsNone(rm.spearman_rho(np.ones(5), np.arange(5, dtype=float)))
        rho_ties = rm.spearman_rho(np.array([1.0, 1.0, 2.0, 3.0]), np.array([10.0, 10.0, 20.0, 30.0]))
        self.assertAlmostEqual(rho_ties, 1.0, places=10)

    def test_seed_level_aggregation_and_bootstrap_determinism(self) -> None:
        def make_row(seed: int, adv_guard: float, world_rmse: float, tail_rmse: float) -> dict:
            true_delta = np.array([0.0, adv_guard, 10.0, -2.0, 4.0], dtype=float)
            guard_scores = np.array([0.0, 2.0, -1.0, -1.0, -1.0], dtype=float)
            sel = rm.evaluate_bank_selectors(true_delta, {"guard": guard_scores}, proposal_index=4)
            return {
                "dataset": "hopper-medium",
                "training_seed": seed,
                "reset_seed": 16810000,
                "t": 20,
                "stage": "early",
                "bank_headroom": sel["bank_headroom"],
                "positive_candidate_fraction": sel["positive_candidate_fraction"],
                "selectors": sel["selectors"],
                "error_decomposition": {
                    "world_rmse": world_rmse,
                    "tail_rmse": tail_rmse,
                    "total_rmse": world_rmse + tail_rmse,
                    "world_signed_mean": 0.0,
                    "tail_signed_mean": 0.0,
                    "error_covariance": 0.0,
                    "tail_to_world_rmse_ratio": tail_rmse / world_rmse,
                },
            }

        rows_small = [
            make_row(501, 2.0, 1.0, 5.0),
            make_row(502, 4.0, 1.0, 7.0),
            make_row(503, 6.0, 1.0, 9.0),
        ]
        # Repeat seed 501 rows 10 times with identical values: seed-level mean & CI MUST be unchanged!
        rows_repeated = [make_row(501, 2.0, 1.0, 5.0) for _ in range(10)] + rows_small[1:]

        agg_a = rm.aggregate_probe_rows(rows_small, n_boot=2000, seed=1234)["hopper-medium"]["early"]
        agg_b = rm.aggregate_probe_rows(rows_repeated, n_boot=2000, seed=1234)["hopper-medium"]["early"]

        self.assertEqual(agg_a["n_seeds"], 3)
        self.assertEqual(agg_b["n_seeds"], 3)
        self.assertAlmostEqual(
            agg_a["selectors"]["guard"]["true_advantage"]["mean"],
            agg_b["selectors"]["guard"]["true_advantage"]["mean"],
            places=10,
        )
        self.assertEqual(
            agg_a["selectors"]["guard"]["true_advantage"]["ci95_seed"],
            agg_b["selectors"]["guard"]["true_advantage"]["ci95_seed"],
        )

    def test_matched_random_prefix_budget_never_exceeded(self) -> None:
        rng = np.random.default_rng(404)
        bank = rng.normal(0.0, 0.25, size=(16, 3))
        base = np.zeros(3)
        bank[0] = base

        for target_rate in (0.02, 0.0826, 0.10, 0.25, 0.50):
            tracker = mr.MatchedCoverageTracker(
                edit_budget=0.10,
                target_edit_rate=target_rate,
                mode="uniform",
                schedule_p=1.0,
            )
            edits = 0
            for t in range(1000):
                _, _, _, did_edit = tracker.decide_and_select(t, edits, bank, base, rng, sched_open=True)
                edits += int(did_edit)
                self.assertLessEqual(edits, math.floor(0.10 * (t + 1) + 1e-9))

        # Specifically test convergence close to an achievable rate under prefix budget (0.0826)
        rng_rate = np.random.default_rng(505)
        tracker_mid = mr.MatchedCoverageTracker(
            edit_budget=0.10,
            target_edit_rate=0.0826,
            mode="uniform",
            schedule_p=1.0,
        )
        edits = 0
        for t in range(1000):
            _, _, _, did_edit = tracker_mid.decide_and_select(t, edits, bank, base, rng_rate, sched_open=True)
            edits += int(did_edit)
        self.assertLess(abs(tracker_mid.stats()["edit_rate"] - 0.0826), 0.015)

    def test_matched_random_norm_control_beats_uniform_norm_error(self) -> None:
        rng = np.random.default_rng(606)
        base = np.zeros(6)
        # Construct bank with wide spread of perturbation L2 norms from 0.05 to 1.00
        norms = np.linspace(0.05, 1.00, 15)
        bank = np.zeros((16, 6))
        for idx, radius in enumerate(norms, start=1):
            vec = rng.normal(size=6)
            bank[idx] = vec / np.linalg.norm(vec) * radius

        target_norm = 0.20
        uniform_errs = []
        matched_errs = []
        for _ in range(300):
            _, _, unorm = mr.select_matched_random_candidate(bank, base, rng, mode="uniform")
            _, _, mnorm = mr.select_matched_random_candidate(
                bank, base, rng, mode="norm_matched", target_norm=target_norm, band_k=3
            )
            uniform_errs.append(abs(unorm - target_norm))
            matched_errs.append(abs(mnorm - target_norm))

        self.assertLess(float(np.mean(matched_errs)), 0.35 * float(np.mean(uniform_errs)))

        matched_audit = mr.summarize_coverage_match(
            {"edit_rate": 0.0826, "mean_norm": 0.20, "median_norm": 0.20},
            {"edit_rate": 0.0819, "mean_norm": 0.21, "median_norm": 0.205},
        )
        self.assertTrue(matched_audit["coverage_matched"])
        self.assertTrue(matched_audit["norm_matched"])

        mismatched_audit = mr.summarize_coverage_match(
            {"edit_rate": 0.0826, "mean_norm": 0.20},
            {"edit_rate": 0.0459, "mean_norm": 0.55},
        )
        self.assertFalse(mismatched_audit["coverage_matched"])
        self.assertFalse(mismatched_audit["norm_matched"])

    def test_oracle_probe_v6_dry_run_and_cli_parsing(self) -> None:
        proc_probe = subprocess.run(
            [sys.executable, "-X", "utf8", str(SRC_CAR_RL / "oracle_probe_v6.py"), "--dry-run-plan"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc_probe.returncode, 0, msg=proc_probe.stderr)
        plan = json.loads(proc_probe.stdout)
        self.assertFalse(plan["oracle_labels_used_for_training"])
        self.assertEqual(plan["reset_seed0"], 16_810_000)
        self.assertEqual(plan["stages"], [20, 150, 350])

        # Verify parser refuses touching reserved confirmation test panel 2_810_000+
        proc_reserved = subprocess.run(
            [
                sys.executable,
                "-X",
                "utf8",
                str(SRC_CAR_RL / "oracle_probe_v6.py"),
                "--reset-seed0",
                "2810000",
                "--dry-run-plan",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(proc_reserved.returncode, 0)

        # Verify Kaggle wrapper CLI --help runs cleanly without torch/mujoco
        proc_kaggle = subprocess.run(
            [sys.executable, "-X", "utf8", str(REPO / "kaggle" / "run_oracle_probe_v6.py"), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc_kaggle.returncode, 0, msg=proc_kaggle.stderr)
        self.assertIn("--run-closed-loop-matched-random", proc_kaggle.stdout)

        # Also check helper unit test via imported module
        self.assertEqual(op.stage_label(20), "early")
        self.assertEqual(op.stage_label(150), "mid")
        self.assertEqual(op.stage_label(350), "late")


if __name__ == "__main__":
    unittest.main()
