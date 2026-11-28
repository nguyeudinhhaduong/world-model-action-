"""Kiểm tra runner Kaggle: tín hiệu cổng 6, cổng baseline, PASTE. Số tổng hợp không phải benchmark."""
from __future__ import annotations

import copy
import json

import numpy as np
import pytest

import talp10_core as core
import talp10_pro as pro
import talp10_pro_kaggle as kg

REF = (0., 100.)          # norm = return, dễ kiểm tra tay


def modes_from(seed_means: dict, edits: dict | None = None, term: dict | None = None, S: int = 4, N: int = 5) -> dict:
    """Return mỗi seed = giá trị cho trước + nhiễu đối xứng (mean theo seed giữ nguyên)."""
    jitter = np.tile(np.array([-2., -1., 0., 1., 2.]), (S, 1))[:, :N]
    out = {}
    for m, v in seed_means.items():
        R = np.asarray(v, float)[:, None] + jitter
        L = np.full((S, N), 100)
        out[m] = {"returns": R.tolist(), "lengths": L.tolist(),
                  "terminated": np.full((S, N), (term or {}).get(m, 0)).tolist(),
                  "truncated": np.zeros((S, N), int).tolist(),
                  "edits": np.full((S, N), round(100 * (edits or {}).get(m, 0.))).tolist(), "seconds": 0.}
    return out


BASE = {"bc1": [60, 61, 59, 60], "task": [60, 62, 58, 60], "random_p10": [60, 61, 59, 60], "planq_p10": [61, 62, 60, 61]}


def test_go_signal_requires_task_random_and_planq():
    m = modes_from({**BASE, "guard_p10": [66, 67, 65, 66]}, edits={"guard_p10": .09, "random_p10": .10})
    sg = kg.signals(m, REF, beh_norm=60., plan=kg.PLAN)
    assert sg["verdict"] == "GO_SIGNAL"
    assert sg["pairs"]["task"]["delta"] == pytest.approx(6.)
    assert sg["pairs"]["random_p10"]["seeds_better"] == 4
    assert sg["edit"]["guard_p10"] == pytest.approx(.09) and sg["coverage_gap"] == pytest.approx(-.01)


def test_kill_when_primary_not_better_than_random_coverage_control():
    m = modes_from({**BASE, "guard_p10": [61, 62, 59, 60], "random_p10": [62, 63, 61, 62]})
    assert kg.signals(m, REF, 60., kg.PLAN)["verdict"] == "KILL_SIGNAL"


def test_weak_baseline_blocks_method_verdict():
    # Primary thắng rõ nhưng task < 0,9 × behavior → không được kết luận selector.
    m = modes_from({**BASE, "guard_p10": [80, 80, 80, 80]})
    sg = kg.signals(m, REF, beh_norm=90., plan=kg.PLAN)
    assert not sg["baseline_ok"] and sg["verdict"] == "BASELINE_WEAK"


def test_termination_increase_prevents_go():
    m = modes_from({**BASE, "guard_p10": [66, 67, 65, 66]}, term={"guard_p10": 1, "task": 0})
    sg = kg.signals(m, REF, 60., kg.PLAN)
    assert sg["termination_delta"] == pytest.approx(1.) and sg["verdict"] == "UNCLEAR"


def test_behavior_norm_ignores_holdout_episodes():
    D = core.Data()
    D.records = [{"length": 3, "return": 50.}, {"length": 2, "return": 1e9}, {"length": 3, "return": 70.}]
    D.n = 8
    D.indices = {"train": np.array([0, 1, 2, 5, 6, 7]), "validation": np.array([3, 4]), "test": np.array([], int)}
    assert kg.behavior_norm(D, REF) == pytest.approx(60.)


def test_environment_plan_overrides_single_config_key(monkeypatch, tmp_path):
    monkeypatch.setenv("TALP10_PRO_PLAN", json.dumps({"config": {"eval_episodes": 7}, "preflight": False}))
    captured = {}

    def stop(plan):  # dừng main ngay sau khi gộp plan
        captured.update(plan); raise SystemExit
    monkeypatch.setattr(kg, "ensure_deps", lambda: None)
    monkeypatch.setattr(kg, "locate_sources", stop)
    with pytest.raises(SystemExit):
        kg.main({"out_dir": str(tmp_path)})
    assert captured["config"]["eval_episodes"] == 7 and not captured["preflight"]
    assert captured["config"]["validation_seed0"] == kg.PLAN["config"]["validation_seed0"]
    assert kg.PLAN["config"]["eval_episodes"] == 50          # PLAN gốc không bị sửa


def test_plan_config_is_valid_and_keeps_test_panel_unseen(tmp_path):
    f = tmp_path / "c.json"; f.write_text(json.dumps(kg.PLAN["config"]))
    cfg = pro.configuration(f)
    va = set(range(cfg["validation_seed0"], cfg["validation_seed0"] + cfg["eval_episodes"]))
    assert not va & set(range(cfg["test_seed0"], cfg["test_seed0"] + 100))
    assert not va & set(range(1_810_000, 1_810_100)) and kg.PLAN["primary"] in cfg["modes"]


def test_paste_blocks_render_and_are_delimited():
    m = modes_from({**BASE, "guard_p10": [66, 67, 65, 66]})
    cfg = copy.deepcopy(pro.DEFAULT); cfg.update(seeds=[1, 2, 3, 4], eval_episodes=5)
    keys = ["task_rmse", "world_next_rmse", "task_fqe_bellman_rmse_raw", "termination_brier",
            "termination_brier_constant_train_prevalence", "termination_positive_count", "termination_prob_on_positive"]
    r = {"dataset": "hopper-medium", "data": {"dataset_id": "mujoco/hopper/medium-v0"}, "version": pro.VERSION,
         "signature": "f" * 64, "config": cfg, "split": {"episodes": {"train": [1, 2]}}, "ref": list(REF), "seconds": 1.,
         "train": {"validation": {k: [0.1, None, 0.2, 0.3] for k in keys}, "seconds": {"task": 1.},
                   "train_transitions_per_seed": [10] * 4},
         "evaluation": {"modes": m, "summary": pro.summarize(m, REF), "reset_seeds": list(range(5_810_000, 5_810_005))},
         "signals": kg.signals(m, REF, 60., kg.PLAN)}
    block = kg.paste_block(r, kg.PLAN)
    assert block[0].startswith("===== TALP10PRO PASTE BEGIN") and block[-1].startswith("===== TALP10PRO PASTE END")
    assert any(line.startswith("VERDICT GO_SIGNAL") for line in block)
    table = kg.final_table({"hopper-medium": r}, kg.PLAN, ["hopper-medium", "ant-medium"])
    assert "1/2 tập xong" in table[1] and json.loads(table[-2])["verdict"] == "GO_SIGNAL"
