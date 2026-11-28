"""Tính lại paired statistics và quyết định từ raw log của Bellman-defect pilot."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

REFS = {"hopper": (-20.272305, 3234.3), "walker2d": (1.629008, 4592.3),
        "halfcheetah": (-280.178953, 12135.), "ant": (-325.6, 3879.7)}


def bootstrap(values):
    x = np.asarray(values, dtype=float)
    if len(x) < 2:
        return [None, None]
    rng = np.random.default_rng(0)
    return np.percentile(x[rng.integers(0, len(x), (5000, len(x)))].mean(1), [2.5, 97.5]).tolist()


def csv_file(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def analyze(folder):
    results = {p.name.removesuffix("_validation.json"): json.loads(p.read_text(encoding="utf-8"))
               for p in sorted(folder.glob("*_validation.json"))}
    if len(results) != 4:
        raise ValueError("Require all four completed pilot datasets")
    oracle = [json.loads(line) for line in (folder/"oracle.jsonl").read_text(encoding="utf-8").splitlines()]
    stats, comparisons, diagnostic = [], [], []
    tables, primary_table, oracle_table, coverage_table = [], [], [], []
    for name, result in results.items():
        ev = result["evaluation"]; modes = ev["modes"]
        base = np.asarray(modes["task"]["returns"]); primary = np.asarray(modes["defect_p10"]["returns"])
        ref = REFS[name.split("-")[0]]; scale = 100/(ref[1]-ref[0])
        if base.shape != (3, 6) or not all(np.asarray(m["returns"]).shape == base.shape for m in modes.values()):
            raise ValueError("Unexpected seed/reset shape")
        if not all(np.isfinite(np.asarray(m["returns"])).all() for m in modes.values()):
            raise ValueError("Nonfinite returns")
        for mode, entry in modes.items():
            r = np.asarray(entry["returns"]); ds = ((r-base)*scale).mean(1); ci = bootstrap(ds)
            ed = int(np.asarray(entry["edits"]).sum()); length = int(np.asarray(entry["lengths"]).sum())
            stats.append(dict(dataset=name, mode=mode, raw_mean=float(r.mean()), delta_norm=float(ds.mean()),
                              ci_low=ci[0], ci_high=ci[1], actual_edits=ed, live_steps=length,
                              edit_percent=100*ed/length, seconds=entry["seconds"]))
            gap = ((primary-r)*scale).mean(1); gc = bootstrap(gap)
            comparisons.append(dict(dataset=name, primary="defect_p10", control=mode, delta_norm=float(gap.mean()),
                                    ci_low=gc[0], ci_high=gc[1], seed_deltas=gap.tolist()))
        primary_stats = next(s for s in stats if s["dataset"] == name and s["mode"] == "defect_p10")
        tables.append("| "+name+" | "+" | ".join(f"{np.asarray(modes[k]['returns']).mean():.2f}" for k in
                      ("bc1", "task", "guard_p10", "deep_min_p10", "horizon_min_p10", "defect_p10", "random_replay"))+" |")
        primary_table.append(f"| {name} | {primary_stats['delta_norm']:+.3f} | [{primary_stats['ci_low']:+.3f}, {primary_stats['ci_high']:+.3f}] | {primary_stats['edit_percent']:.3f}% |")
        countdiff = ev["diagnostics"]["random_replay"]["edit_count_difference"]
        coverage_table.append(f"| {name} | {np.asarray(modes['defect_p10']['edits']).sum()} | {np.asarray(modes['random_replay']['edits']).sum()} | {ev['diagnostics']['random_replay']['actual_counts_matched']} |")
        rows = [r for r in oracle if r["dataset"] == name]
        for mode in ("guard_p10", "one_min_p10", "deep_min_p10", "horizon_min_p10", "defect_p10"):
            selected = [r["selectors"][mode] for r in rows]; edits = [r for r in selected if r["candidate"] > 0]
            diag = dict(dataset=name, mode=mode, states=len(rows), edits=len(edits),
                        false_positive_edits=sum(r["false_positive"] for r in edits),
                        mean_true_advantage_all_states=float(np.mean([r["true_advantage"] for r in selected])),
                        random_expected_same_acceptance=float(np.mean([r["random_expected_advantage_same_acceptance"] for r in selected])))
            diagnostic.append(diag)
            if mode == "defect_p10":
                oracle_table.append(f"| {name} | {len(rows)} | {len(edits)} | {diag['false_positive_edits']} | {diag['mean_true_advantage_all_states']:+.2f} | {diag['random_expected_same_acceptance']:+.2f} |")
    same = sum(r["selectors"]["defect_p10"]["candidate"] == r["selectors"]["horizon_min_p10"]["candidate"] for r in oracle)
    summary = dict(exploratory=True, statistics=stats, paired_comparisons=comparisons, oracle=diagnostic,
                   primary_equals_simple_horizon_gate_states=same, total_oracle_states=len(oracle),
                   decision="NO_GO: symmetric defect penalty not supported; no general improvement or verified novelty",
                   limits="3 training seeds, 6 resets, weak BC subset, 1 oracle state per training seed/dataset; not confirmation")
    analysis = folder/"analysis"; analysis.mkdir(exist_ok=True)
    (analysis/"analysis.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    csv_file(analysis/"smoke_summary.csv", stats); csv_file(analysis/"paired_comparisons.csv", comparisons)
    csv_file(analysis/"oracle_summary.csv", diagnostic)
    report = """# TALP: paired Bellman defect — vòng exploratory 06/10/2026

**Kết luận: NO-GO cho thành phần penalty đối xứng hiện tại.** Đã hiện thực và chạy
một cơ chế mới trong project; chưa chứng minh novelty riêng hay hiệu quả đủ cho
paper rank A. Trên HalfCheetah, random có cùng đúng 7 edit vẫn thắng primary.
Trên oracle, primary và gate đồng thuận hai horizon chọn giống nhau toàn bộ
{same}/{states} states. Không tăng depth/tune margin để giữ giả thuyết sau kết quả.

## Thiết lập và provenance

Tiền đăng ký từ ngày 05/10 trước run, thực thi sang ngày 06/10. Checkpoint PRO
v2.2 không đổi: Hopper/Walker2d/HalfCheetah/Ant-medium, 128 offline episodes
subset, 3 training seeds 501/502/503. 6 online reset 6.810.000–6.810.005; mỗi
mode 18 episodes/dataset, tổng **576 closed-loop rollouts**. Gamma=1, t_max=1000,
16 candidate giữ nguyên; frozen BC ensemble là continuation, depth=4, CPU 2
threads. Không dùng test panel. Oracle reset 7.810.000, time20: 12 seed-states ×
16 candidate = **192 branches**, một edit rồi task tới actual finite horizon.

- [Prereg](prereg/PREREG_PAIRED_BELLMAN_DEFECT_20261005.md)
- [Runner](../code/talp10_bellman_defect.py), [CPU launcher](../code/run_talp_cpu.py)
- [Protocol và source hashes](../logs/bellman_defect_smoke_four_3seed_20261006/protocol.json)
- [Console log](../logs/bellman_defect_smoke_20261006.console.log)
- [Raw returns, progress, oracle và source snapshot](../logs/bellman_defect_smoke_four_3seed_20261006/)
- [Số tính lại](../logs/bellman_defect_smoke_four_3seed_20261006/analysis/analysis.json)
- [Verification](../logs/bellman_defect_smoke_four_3seed_20261006/verification.json)

## Cơ chế và toán

Với world member e và critic c, rollout đầu bằng a, sau đó frozen baseline b=π(s).
Gọi w_0=1, w_(j+1)=w_j(1-p_e(s_j,a_j)); clip tại remaining horizon τ.

`J_h(a) = Σ_(j=0)^(h-1) γ^j w_j r_e(s_j,a_j) + γ^h w_h Q_c(s_h,π(s_h),τ-h)`.
`D_h(a,b) = J_h(a)-J_h(b)`, `F = D_4-D_1`.
Primary: `min_(e,c)[D_1-|F|] > 0`, cùng schedule Bernoulli0.1 và prefix budget0.1.
Giữ world member qua mọi depth, hai branches cùng critic/continuation.

`D_4-D_1` bằng tổng paired, survival-weighted Bellman residual ở các bước 1–3.
Identity telescoping này đã test. Penalty phạt cả drift dương và âm; điểm chính
cần chứng minh là hữu ích hơn `min(D_1,D_4)`. Nó luôn ≤ gate đồng thuận đó.
Không có giả định nối defect tới true ranking error, nên **không phải lower
confidence bound/safe policy improvement**. Một counterexample một-state cho
mọi model cùng reward bias +1 thay vì true −1 có defect=0 mà chọn sai: nội bộ
Bellman-consistent vẫn có thể sai thực tế.

## Raw return từ toàn bộ reset

| Dataset | bc1 | task | guard | depth4 min | min hai horizon | primary defect | random replay |
|---|---:|---:|---:|---:|---:|---:|---:|
{raw_table}

Primary paired delta normalized vs task, percentile bootstrap 5.000 draws trên
**3 training-seed means**, conditional fixed reset panel; descriptive exploratory,
không đủ kết luận significance/khả năng generalize. Normalization dùng REFS cũ
trong code, không biến corpus Minari thành D4RL benchmark tương đương.

| Dataset | Δ norm vs task | CI seed 95% mô tả | Actual edit rate |
|---|---:|---:|---:|
{primary_table}

BC Hopper head0 đạt 2056.97 vs ensemble1140.95: primary vẫn dựa baseline yếu.
HalfCheetah task69.50 là mức rất thấp; cần baseline đủ học trước claim method.
Walker/Ant tăng nhưng control `min hai horizon` cao hơn primary ở cả hai.

## Coverage và oracle

| Dataset | Primary edits | Random replay edits | Khớp counts mọi seed×episode |
|---|---:|---:|---|
{coverage_table}

Random replays acceptance times, chỉ khớp khi cả trajectories còn sống. Vì khác
termination, Hopper/Walker/Ant **không phải** exact-coverage closed-loop control.
HalfCheetah không terminal, cùng 7 edits, random102.04 > primary64.67. Random
noise và primary có thể khác loại/magnitude perturbation, nên kết quả này bác
gain thực dụng, chưa tách toàn bộ nguyên nhân ranking vs proposal family.

Oracle random là kỳ vọng đều trên 11 noise actions ở **đúng states primary chấp
nhận**, abstained states=0, khác với return random policy. Không dùng label này
fit/chọn threshold. Reference physics replay max error=0 cả 4 env.

| Dataset | States | Primary edits | False-positive edits | Mean true single-edit gain (mọi state) | Expected random cùng acceptance |
|---|---:|---:|---:|---:|---:|
{oracle_table}

False-positive ít hơn gate một bước đi kèm abstention mạnh. Primary không thắng
random tại accepted oracle states trên Hopper/Walker; Half/Ant abstain hết ở
time20. Primary giống gate min hai horizon ở {same}/{states} states; không có bằng
chứng riêng cho symmetric penalty. Mẫu oracle nhỏ, một thời điểm/panel, không
nâng thành kết luận tổng quát hoặc dùng 192 branches như 192 independent states.

## Prior art và trạng thái claim

Tra nguồn sơ cấp ngày 05–06/10/2026, mức đọc **method**; đây là danh sách đối
chiếu, không exhaustive novelty proof.

| Paper | Cơ chế đã có | Khác của candidate và điều chưa chứng minh |
|---|---|---|
| [MVE](https://arxiv.org/abs/1803.00101) | Short model rollout + bootstrapped value | Multi-step expansion không mới; dùng paired drift làm gate cần gain riêng |
| [STEVE](https://arxiv.org/html/1807.01675) | Ensemble multi-horizon targets, inverse-variance weighting | Chúng ta penalty symmetric paired defect khi inference, không train target weighting; chưa chứng minh hơn weighting |
| [MOBILE](https://proceedings.mlr.press/v202/sun23q/sun23q.pdf) | Penalize Bellman estimates theo ensemble inconsistency | Đo thay đổi depth trong cùng member, theo pair; cần phân biệt với variance penalty và ablation |
| [ARMOR](https://arxiv.org/html/2211.04538) | Worst-case relative performance vs baseline | Min paired advantage/relative pessimism đã có; candidate không thừa hưởng guarantee |
| [RankQ v4, 29/09/2026](https://arxiv.org/html/2605.11151) | TD + self-supervised multi-term action ranking loss | Candidate giữ frozen critic, penalty dựa rollout drift; chỉ khác inference recipe chưa đủ novelty |
| [Decoupling Policy Extraction](https://arxiv.org/html/2608.20909) | Frozen BC proposals + critic reranking | Frozen reranking không được claim first |

Claim đúng: **derived/tested** telescoping; **audited** hashes/finite returns/
oracle restoration; **exploratory** số return và FP; **candidate, unsupported**
novelty độc nhất; **unsupported** general improvement/SOTA/safe/A acceptance.

## Quyết định và hướng cải thiện có cơ sở

Không chọn symmetric-defect gate làm main method paper. Vấn đề còn lại là
baseline/continuation và critic ranking: abstention không tạo thông tin mới về
counterfactuals, consistency không sửa common bias. Trước vòng method tiếp:

1. Dùng strong-baseline full-corpus Kaggle prereg đang có; so BC1/headensemble
   trước và kiểm critic FQE target propagation/horizon với budget đủ. Không sửa
   target thành behavior MC hoặc γ<1 để có score đẹp.
2. Control value conditioning: train-only finite-horizon potential centering,
   target-update/extra-FQE budget. Đây là **control có prior art**, không claim
   shaping là novelty. Nếu nó giải thích gain thì sửa training, bỏ claim mới.
3. Chỉ nghiên cứu learner trực tiếp action contrasts khi có tín hiệu ranking:
   cần support-aware factual targets và control RankQ/advantage learning, tránh
   distill sai labels từ cùng world+critic. Oracle chỉ kiểm, không huấn luyện.
4. Khi có gain vượt baseline mạnh, simple selector và random actual coverage,
   mới freeze confirmation mới. Chưa chọn venue cụ thể/hệ thống rank, chưa đủ
   kết luận paper A. Không chạy sweep tự động sau NO-GO của vòng này.

## Chi phí và tái lập

Các gate đều tính depth4 scores để so rule cùng compute; latency `guard` trong
bảng run **không** là latency PRO một bước tối ưu. Forward cost của runner: 4
world + 7 twin-critic + 10 BC-head calls/scoring call (chưa tính proposal/candidate
construction). Hai additional evaluations của BC tại cùng states có thể cache
nếu cần production; chưa có benchmark caching. Không suy GPU cost từ CPU.

39 tests suite đã pass trước smoke; sau khi thêm counterexample consistency,
toàn suite **40 tests pass**. [Test log](../logs/bellman_defect_tests_20261006.log)
và [post-checks](../logs/bellman_defect_smoke_four_3seed_20261006/analysis/post_checks.json)
lưu bằng chứng. Skill nghiên cứu RL đã được cài cho Codex, bản portable ở
[skills/rl-paper-research](../skills/rl-paper-research/SKILL.md).

```powershell
python -X utf8 -u talp_mujoco/code/run_talp_cpu.py --windows-no-wmi --threads 2 talp_mujoco/code/talp10_bellman_defect.py --out talp_mujoco/logs/bellman_defect_replay_NEW --episodes 6 --depth 4 --threads 2
python -X utf8 talp_mujoco/code/summarize_talp10_defect.py --run talp_mujoco/logs/bellman_defect_replay_NEW --report talp_mujoco/research/DEFECT_REPLAY_NEW.md
```

Replaying các reset này là tái lập exploratory, không confirmation. WMI fallback
chỉ trong process trên máy Windows đã chẩn đoán treo; không sửa library/service.
Đã dừng pytest PID12484 theo yêu cầu và lưu process_stop_20261005.json. Run mới
đã hoàn tất; không để thí nghiệm CPU chạy nền.
""".format(same=same, states=len(oracle), raw_table="\n".join(tables), primary_table="\n".join(primary_table),
            coverage_table="\n".join(coverage_table), oracle_table="\n".join(oracle_table))
    return summary, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    summary, report = analyze(args.run)
    args.report.write_text(report, encoding="utf-8")
    digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (args.run/"analysis/summarizer_sha256.json").write_text(json.dumps({Path(__file__).name: digest})+"\n", encoding="utf-8")
    print(summary["decision"]); print(args.report)


if __name__ == "__main__":
    main()
