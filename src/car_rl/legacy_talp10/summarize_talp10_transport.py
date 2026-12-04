"""Summarize the exploratory transport run and same-panel direct-Q control."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import h5py
import numpy as np

import talp10_pro as pro
from talp10_protocol import file_hash, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--directq", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=pro.HERE.parents[2] / "data_minari")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(args.out)
    args.out.mkdir(parents=True, exist_ok=True)
    names = ["hopper-medium", "walker2d-medium", "halfcheetah-medium", "ant-medium"]
    protocol = json.loads((args.results / "protocol.json").read_text(encoding="utf-8"))
    oracle_rows = [json.loads(line) for line in (args.results / "oracle.jsonl").read_text(encoding="utf-8").splitlines()]
    analysis = {"exploratory": True, "primary": "transport_p10", "datasets": {}, "audit": {}}
    summary_table = ["| Dataset | BC task | Guard cũ | Direct-Q | Joint min | Transport mean | Transport min | Random replay |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    delta_table = ["| Dataset | Δ norm transport vs task | CI95 theo training seed | Δ norm vs direct-Q | Edit rate transport / guard |", "|---|---:|---|---:|---:|"]
    error_table = ["| Dataset | Số state oracle | RMSE advantage do world | RMSE advantage phần tail/value | Spearman guard / transport |", "|---|---:|---:|---:|---:|"]
    oracle_table = ["| Dataset | Guard: sửa sai / số sửa | Transport: sửa sai / số sửa | True advantage transport | Random noise cùng state và coverage |", "|---|---:|---:|---:|---:|"]
    comparisons, exact_random = [], []
    episodes_total = 0
    branch_total = len(oracle_rows) * 16
    for name in names:
        path = args.results / f"{name}_validation.json"
        result = json.loads(path.read_text(encoding="utf-8"))
        control = json.loads((args.directq / path.name).read_text(encoding="utf-8"))
        ev = result["evaluation"]; qev = control["evaluation"]
        if ev["reset_seeds"] != qev["reset_seeds"] or result["config"] != control["config"] or result["data"] != control["data"]:
            raise AssertionError("Direct-Q run has different panel, checkpoint configuration or data")
        np.testing.assert_array_equal(ev["modes"]["task"]["returns"], qev["modes"]["task"]["returns"])
        modes = dict(ev["modes"]); modes["planq_p10"] = qev["modes"]["planq_p10"]
        scale = 100 / (pro.core.REFS[name.split("-")[0]][1] - pro.core.REFS[name.split("-")[0]][0])
        primary = np.asarray(modes["transport_p10"]["returns"])
        for mode, values in modes.items():
            array = np.asarray(values["returns"])
            if array.shape != primary.shape or not np.isfinite(array).all():
                raise AssertionError("Result shape/finite check failed")
            if mode in ("task", "guard_p10", "planq_p10", "joint_min_p10", "random_matched", "bc1"):
                delta = (primary-array)*scale; seed_delta = delta.mean(1)
                comparisons.append({"dataset": name, "comparison": "transport_p10 - " + mode,
                                    "delta_norm": float(seed_delta.mean()), "seed_ci_low": pro.core.boot_ci(seed_delta)[0],
                                    "seed_ci_high": pro.core.boot_ci(seed_delta)[1], "seed_deltas": json.dumps(seed_delta.tolist())})
        summaries = pro.summarize(modes, pro.core.REFS[name.split("-")[0]])
        means = {mode: float(np.asarray(v["returns"]).mean()) for mode, v in modes.items()}
        summary_table.append("| " + name + " | " + " | ".join(f"{means[mode]:.2f}" for mode in
                             ("task", "guard_p10", "planq_p10", "joint_min_p10", "transport_mean_p10", "transport_p10", "random_matched")) + " |")
        row = summaries["transport_p10"]; ci = row["paired_delta_ci_seed"]
        versus_q = next(r for r in comparisons if r["dataset"] == name and r["comparison"].endswith("planq_p10"))
        delta_table.append(f"| {name} | {row['paired_delta_norm']:+.3f} | [{ci[0]:+.3f}, {ci[1]:+.3f}] | {versus_q['delta_norm']:+.3f} | {100*row['edit_rate']:.2f}% / {100*summaries['guard_p10']['edit_rate']:.2f}% |")
        oracle = result["oracle"]; old = oracle["summary"]["guard_p10"]; new = oracle["summary"]["transport_p10"]
        error_table.append(f"| {name} | {oracle['states']} | {oracle['world_advantage_rmse_mean']:.2f} | {oracle['tail_advantage_rmse_mean']:.2f} | {old['mean_spearman']:+.3f} / {new['mean_spearman']:+.3f} |")
        records = [r for r in oracle_rows if r["dataset"] == name]
        random_expected = []
        for rec in records:
            selected = rec["selectors"]["transport_p10"]
            random_expected.append(float(np.mean(rec["true_advantage"][5:])) if selected["candidate"] > 0 else 0.)
            # The lower scenario minimum must include the nominal scenario.
            if np.any(np.asarray(rec["scores"]["transport_min"]) > np.asarray(rec["scores"]["joint_min"])+1e-5):
                raise AssertionError("Scenario monotonicity violated")
        exact_random.append({"dataset": name, "states": len(records), "accepted_states": new["edits"],
                             "primary_true_advantage_all_states": new["mean_true_advantage_all_states"],
                             "expected_random_noise_true_advantage_same_accepted_states": float(np.mean(random_expected))})
        oracle_table.append(f"| {name} | {old['false_positive_edits']}/{old['edits']} | {new['false_positive_edits']}/{new['edits']} | {new['mean_true_advantage_all_states']:+.2f} | {np.mean(random_expected):+.2f} |")
        cfg = result["config"]
        panels = set(ev["reset_seeds"]) | {oracle["diagnostic_reset_seed"]}
        with h5py.File(pro.directory(args.data_root, name) / "main_data.hdf5", "r") as corpus:
            collection = {int(g.attrs["seed"]) for g in corpus.values() if "seed" in g.attrs}
            corpus_episodes = len(corpus)
        if collection & panels:
            raise AssertionError("New panels overlap full offline corpus reset seeds")
        analysis["audit"][name] = {"full_corpus_episodes_checked": corpus_episodes, "new_panel_collection_overlap": [],
                                     "baseline_control_equal_bitwise": True, "oracle_restoration_max_error": oracle["restoration_max_error"]}
        analysis["datasets"][name] = {"summary": summaries, "raw_mean": means, "oracle": oracle,
                                      "random_replay_edit_count_difference": ev["diagnostics"]["random_matched"]["edit_count_difference_by_seed_episode"]}
        episodes_total += sum(np.asarray(v["returns"]).size for v in ev["modes"].values())
    analysis.update(rollout_episodes_primary_run=episodes_total, oracle_states=len(oracle_rows), oracle_branches=branch_total,
                    baseline_equal_between_runs=True, comparisons=comparisons, exact_shared_state_random=exact_random,
                    source_snapshot_matches=all(file_hash(args.results / "sources" / name) == digest for name, digest in protocol["source_sha256"].items()))
    write_json(args.out / "analysis.json", analysis)
    for filename, rows in (("paired_comparisons.csv", comparisons), ("oracle_exact_coverage_random.csv", exact_random)):
        with (args.out / filename).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    text = """# TALP10: residual transport và tín hiệu yếu cho paper — 05/10/2026

Đã triển khai và chạy một prototype inference repair mới trong workspace. **Có tín hiệu tăng return trên Walker2d và Ant ở smoke, nhưng chưa có bằng chứng đủ cho method paper hoặc claim “chưa ai làm”.** Oracle cho thấy critic/tail value là bottleneck lớn hơn sai số one-step world. Transport min vẫn xếp hạng candidate yếu và chưa thắng các control cần thiết.

## Thiết lập thực sự đã chạy

Checkpoint pilot PRO v2.2 giữ nguyên: 4 dataset medium, training seed 501/502/503, 128 episode offline, task/world/value/proposal 5000/2000/2000/1000 update. Prototype không train thêm và không chọn BC head sau khi xem return. Dùng 6 online validation reset mới 3810000–3810005 cho mỗi seed/mode; không dùng online test 2810000… Các kết quả trước đã xem và toàn bộ vòng này là exploratory.

Residual bank gồm 64 transition lấy ngẫu nhiên cố định từ **offline validation**, dùng 4 láng giềng gần theo normalized observation + reference action. Đây là dữ liệu calibration của phương pháp, không còn là holdout dùng để chứng minh generalization. Không dùng offline test hoặc oracle label để fit model/gate. Bank có tương quan trong episode và chưa có calibration/coverage guarantee.

Run chính: 504 rollout episode (4 × 3 × 6 × 7 mode). Run direct-Q bổ sung chạy cùng panel và checkpoint, gồm task + direct-Q, 144 episode; task được kiểm tra bitwise giống run chính. Không gộp 648 episode thành 648 lần training độc lập. Oracle có 34 surviving seed-state tại t=20/100/250 trên một reset riêng 4810000: 544 nhánh candidate, một lần sửa rồi BC tới hết horizon còn lại. Sampling oracle ít và chỉ trên state do BC đi qua; đây là chẩn đoán, không phải ước lượng representative risk.

## Cơ chế được triển khai

Với world member e, critic h, action tham chiếu a0 và candidate c, lấy residual factual từ logged calibration transition:

`b[e,i] = x_next[i] - f[e](x[i], action[i])`.

Mỗi scenario dùng **cùng residual** cho cả hai action:

`D[e,h,i,c] = r[e](x,c) - r[e](x,a0) + gamma * ((1-p[e](x,c))*V[h](f[e](x,c)+b[e,i], tau-1) - (1-p[e](x,a0))*V[h](f[e](x,a0)+b[e,i], tau-1))`.

Scenario bank bao gồm b=0. Candidate/reference next state được clip cùng [-20,20] như PRO. Primary `transport_p10` chọn candidate có `min[e,h,i] D > 0`; nếu không, giữ a0. Dùng đúng 16 candidate gốc, cùng lịch cơ hội sửa 10%, cùng prefix budget 10%. Không thêm nhãn simulator vào phương pháp. Survival probabilities chưa được residual-stress/correct thêm; residual reward chung triệt tiêu trong difference nên không mô hình hóa action-dependent reward error.

`joint_min_p10` bỏ residual scenario nhưng giữ từng critic và min; `transport_mean_p10` dùng mean−0.5×std qua scenario/world/critic; `guard_p10` là score paired cũ với critic mean trước world dispersion. `planq_p10` bổ sung dùng direct Q, áp cùng prefix budget với các gate trong runner này. Không chọn mode thắng riêng từng môi trường làm primary sau khi xem kết quả.

Điểm toán học cần kiểm chứng là **common error không tự triệt tiêu trong nonlinear continuation**. Ví dụ V(z)=z², next-state baseline 0/candidate 1 cho nominal delta +1; dịch cả hai -1 cho delta -1. Với V L-smooth, survival chung s và residual b, có bound chuẩn `|D(b)-D(0)| <= gamma*s*L*||f(c)-f(a0)||*||b||` trên miền không clipping. Đây là hệ quả smoothness tiêu chuẩn, không phải định lý mới. Nếu survival khác nhau hoặc lỗi không phải common additive, cần term/bound bổ sung.

Min trên finite residual bank chỉ đảm bảo dương trong các scenario đã liệt kê. Chưa chứng minh bank chứa true error, critic đúng, candidate support đủ hay gate an toàn khi sửa nhiều lần. Không gọi score này là confidence interval/safe policy improvement.

## Return smoke và ablation

Raw return trung bình 3 × 6 reset, cùng checkpoint và reset panel:

""" + "\n".join(summary_table) + """

Primary được khai báo là **transport min**, dù transport mean có mean tốt hơn trên Walker2d. Random replay sao chép các thời điểm transport đã sửa; khi các trajectory kết thúc ở thời điểm khác nhau, số sửa thực tế khác nhau. Chỉ HalfCheetah khớp tuyệt đối số sửa. Xem edit-count differences trong analysis.json; không coi random replay là đã khóa coverage trên các tập còn lại.

""" + "\n".join(delta_table) + """

CI bootstrap dùng **3 training seed**, conditional trên 6 reset cố định, chưa crossed-bootstrap hoặc điều chỉnh multiple comparisons. Tất cả CI primary vs task đều chứa 0. Smoke không đủ power để kết luận hiệu quả ổn định.

## Oracle xác định tín hiệu nào yếu

Đầu tiên tính proxy dùng **real simulator one-step transition + learned BC tail**. So model proxy với proxy này để đo thành phần one-step world. Tiếp đó so proxy real-transition/learned-tail với return full BC continuation để đo thành phần tail/value. Bảng báo trung bình per-state candidate RMSE (bỏ candidate0), không phải RMSE pooled; hai cột không là decomposition cộng trực tiếp của squared error.

""" + "\n".join(error_table) + """

Trên Ant, tail advantage error khoảng 146 lần one-step error; trên Walker2d khoảng 56 lần. Đây là bằng chứng trong sample nhỏ rằng chỉ stress next-state khó sửa bottleneck. Không suy từ one-step Bellman residual nhỏ hơn sang Q ranking đúng hoặc value hội tụ.

""" + "\n".join(oracle_table) + """

“Sửa sai” nghĩa là gate chọn c>0 nhưng true single-edit advantage ≤0. True advantage và random đều tính trung bình trên **tất cả** sampled state, giá trị 0 ở state transport abstain. Random shared-state là kỳ vọng uniform trên 11 noise candidate tại đúng các state transport quyết định sửa, nên khớp coverage tuyệt đối cho chẩn đoán một lần sửa. Đây là analysis sau run, không là một policy được deploy hoặc evidence multi-edit return.

Các điểm yếu có bằng chứng:

1. **Baseline/head averaging**: Hopper BC1 raw 2073.77, BC ensemble 1141.97, transport 1107.16. Không claim repair tốt nếu baseline chính còn yếu; cần một BC đủ mạnh, selection rule độc lập và budget hợp lý.
2. **Value/candidate ranking**: Spearman gần 0 hoặc âm; transport không sửa được ranking trên các shared oracle state. Tail error lớn, đặc biệt Ant/Walker2d. Cần kiểm tra target propagation, FQE convergence và policy/data support trước khi tăng candidate count hoặc world penalty.
3. **Coverage dễ tạo lợi ích giả**: Ant transport online return 2990.21 hơn guard 1464.90, nhưng random replay đạt 3156.32 và exact-coverage shared-state random advantage cũng hơn primary. Chưa cô lập được lợi ích residual transport.
4. **Min làm giảm edit rất mạnh**: HalfCheetah 8.93% của guard xuống 0.31% của primary; gain nhỏ và CI rộng. Cần kiểm soát coverage để phân biệt ranking và abstention.
5. **Termination chưa có đủ positive**: validation pilot chỉ 1 terminal Hopper/Ant, 0 Walker/HalfCheetah. World scenarios không khắc phục uncertainty survival ở state mới.

## Novelty: đối chiếu nguồn sơ cấp và giới hạn claim

| Prior art đã kiểm tra | Phần đã có | Phần prototype này cần chứng minh khác |
|---|---|---|
| [ARMOR](https://arxiv.org/html/2211.04538), Eq.3 | Worst-case relative performance với cùng uncertain model và baseline | Không claim relative pessimism/paired subtraction mới. Khác hẹp là finite factual-error transport ở one-step candidate selection trên policy frozen; chưa có guarantee như ARMOR. |
| [MOBILE](https://proceedings.mlr.press/v202/sun23q/sun23q.pdf), method | Uncertainty qua Bellman estimates từ world ensemble | Transport dùng out-of-fit factual residual ngoài ensemble dispersion, giữ từng critic; cần vượt joint-min/coverage control. |
| [VIPO](https://arxiv.org/html/2504.11944), method Eq.8 | Model training có value inconsistency loss | Prototype không train model mới; không claim alignment world/value nói chung là mới. |
| [VaGraM](https://arxiv.org/html/2204.01464), Sec.3 | Value sensitivity và model objective mismatch | Nonlinear paired sensitivity under shared residual là đối tượng inference hẹp hơn; cần thực nghiệm phân biệt. |
| [Calibrated VAML](https://arxiv.org/html/2505.22772), Sec.4 | Calibration của surrogate loss cho probabilistic models | Empirical residual bank ở đây không là surrogate-loss calibration hoặc statistical coverage. |
| [MBOP](https://arxiv.org/html/2008.05556), Algorithms 1–2 | BC prior + world ensemble + terminal value + offline planning | Kiến trúc này đã có; chỉ stress paired differences là candidate contribution. |
| [DPRL](https://proceedings.mlr.press/v258/sharma25a.html), abstract/proceedings | Decision-point selective improvement/defer to behavior | Selective sửa và giữ baseline đã có. PDF fetch lỗi trong phiên này; không suy scope/proof từ abstract. |
| [ITPO/DWM](https://arxiv.org/html/2603.22430), method | Policy optimization lúc inference qua world model | Inference repair bằng world không mới. |
| [Decoupling Policy Extraction](https://arxiv.org/html/2608.20909), Sec.2–4 | Frozen proposals, critic rerank và candidate-budget diagnosis | Candidate selection/optimizer error không tự là novelty. |

Tìm kiếm theo “paired advantage”, “model residuals”, “relative pessimism”, “residual scenario MPC”, “value-aware model learning”. Không tìm thấy bằng chứng đủ để khẳng định exact implementation là công trình đầu tiên; robust/scenario MPC và relative pessimism là prior art gần. Kết luận novelty hiện tại là **candidate, chưa verified**. Các baseline published chưa reproduce; không dùng số literature làm đối chứng matched.

## Đóng góp paper đáng theo đuổi và phép bác bỏ

Tên làm việc: **When Common Model Error Does Not Cancel in Offline Action Repair**. Contribution cần là chẩn đoán cơ chế + paired-error estimator có ích sau các control, không phải đặt tên mới cho min gate.

H1: shared next-state error làm đảo thứ hạng nonlinear continuation ngay cả khi ensemble disagreement nhỏ. Kiểm tra tỷ lệ đảo dấu/đảo argmax khi stress factual residual và so với actual one-edit advantage, tách critic fitting error. Bác bỏ nếu đảo dấu không dự báo false positives tốt hơn joint-critic uncertainty/support distance.

H2: residual transport tăng precision tại **cùng actual coverage** sau khi có BC/value đủ mạnh. Baselines bắt buộc: direct-Q, reward-only, joint min, coverage-thinned guard, local uncertainty penalty và ARMOR/MBOP-like control trong scope có thể reproduce. Bác bỏ nếu improvement biến mất khi match coverage hoặc khi FQE hội tụ.

H3: shared residual tốt hơn independent-error worst case vì giữ covariance giữa candidate/reference. Thử common/independent/permuted residual bank và local/global bank cùng số scenario, same candidate/compute budget. Ablation independent/permuted chưa chạy trong vòng này.

Ưu tiên vòng tiếp theo theo log: (a) sửa/đánh giá BC ensemble; (b) chạy fixed-grid value update budgets và target-update rates, report cả Bellman error lẫn ranking; (c) chỉ tiếp tục method sau khi vượt random/direct-Q/joint-min ở same coverage; (d) full-data + nhiều training seed, confirmation reset panel mới sau khi khóa thiết kế. Không tune trên panel test hiện có. Nếu H2 không survives, viết paper phân tích có kết quả âm thay vì claim phương pháp tăng điểm chung.

## Artifacts và tái lập

Code: `code/talp10_residual_transport.py`; regression: `code/test_talp10_residual_transport.py`; analyzer: `code/summarize_talp10_transport.py`. **26 tests pass**, gồm 17 PRO tests và 9 transport/physics checks. Tests dùng synthetic data không được coi là benchmark results.

`logs/residual_transport_smoke_four_3seed_20261005/` chứa raw JSON, calibration indices, protocol/source/checkpoint SHA256, progress.jsonl, oracle.jsonl, source snapshot và verification. `logs/residual_transport_directq_control_20261005/` chứa direct-Q control riêng; không thay raw run chính sau khi xem kết quả. `analysis/` chứa report, paired_comparisons.csv, oracle_exact_coverage_random.csv và audit máy đọc.

Run đầu được stage tại temp vì sandbox Python bị từ chối ghi workspace; native copy được cấp quyền chuyển toàn bộ artifact về logs. Các arguments trong protocol lưu đường dẫn staging thực tế. Không chạy final test, publish hoặc thay checkpoint gốc.

```powershell
# Từ talp_mujoco/; output phải mới hoặc trống và tiến trình có quyền ghi.
python -c "import torch,pytest; torch.set_num_threads(2); raise SystemExit(pytest.main(['code/test_talp10_pro.py','code/test_talp10_residual_transport.py','-q']))"
python code/talp10_residual_transport.py --episodes 6 --out logs/transport_new
python code/talp10_residual_transport.py --episodes 6 --modes task planq_p10 --skip-oracle --out logs/directq_new
python code/summarize_talp10_transport.py --results logs/residual_transport_smoke_four_3seed_20261005 --directq logs/residual_transport_directq_control_20261005 --out logs/analysis_new
```

Runner hiện tại đã thêm direct-Q vào default modes; source snapshot của run chính có 7 mode, default mới 8 mode. Reproduce lịch sử bằng source snapshot; xác minh source hashes trước khi chạy. Khi chạy lại cả default và control riêng, direct-Q được lặp, không là thêm independent training seed.
"""
    (args.out / "TALP10_RESIDUAL_TRANSPORT_SMOKE_20261005.md").write_text(text, encoding="utf-8")
    print(json.dumps({"rollout_episodes_primary": episodes_total, "oracle_states": len(oracle_rows),
                      "oracle_branches": branch_total, "source_snapshot_matches": analysis["source_snapshot_matches"],
                      "report": str(args.out / "TALP10_RESIDUAL_TRANSPORT_SMOKE_20261005.md")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
