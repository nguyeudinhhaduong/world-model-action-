# Sổ thí nghiệm TALP (Experiment ledger)

Một dòng cho mỗi vòng thí nghiệm. **Đọc trước khi đề xuất ý tưởng mới** (skill `rl-research`, cổng 0). Thêm dòng mới ở cuối bảng; không xóa dòng cũ, chỉ đổi trạng thái kèm ngày.

Trạng thái: `REJECTED` (bác bỏ, không thử lại cùng cơ chế), `OPEN` (tín hiệu đáng theo), `EXPLORATORY` (đã xem kết quả, chưa confirmation), `FACT` (sự kiện chẩn đoán đã xác lập), `INFRA` (protocol/code), `CONFIRMED` (frozen test panel).

Khởi tạo ngày 05/10/2026 từ các báo cáo lưu trữ tại `archive/historical_docs/reports/`. Số liệu chép từ báo cáo gốc; khi cần chi tiết, mở báo cáo tương ứng trong `archive/`.

## Bảng thí nghiệm

| # | Ngày | Chủ đề | Thiết lập | Kết luận một câu | Trạng thái | Báo cáo |
|---|---|---|---|---|---|---|
| 1 | 22–24/09 | TALP-Transport gate | Pilot Hopper, ít seed | Gate chấp nhận can thiệp lớn nhưng return giảm (một seed 128,6 → 97,25); thành động cơ cho "agreement failure" | REJECTED (method) | [TALP_TRANSPORT_RESEARCH](../archive/historical_docs/reports/TALP_TRANSPORT_RESEARCH.md), [ROADMAP](../archive/historical_docs/reports/TALP_NOVELTY_SOTA_ROADMAP.md) |
| 2 | 24–25/09 | Closure `mixed` | Hopper medium/simple, 3 seed, 2k update | `mixed` luôn thấp hơn `task` (raw 477,95 vs 1.267,02); seed 17/27 thua 30/30 episode | REJECTED | [CLOSURE](../archive/historical_docs/reports/TALP_CLOSURE_RESEARCH.md), [HOPPER_PILOT](../archive/historical_docs/reports/HOPPER_PILOT_AND_PAPER_DIRECTION_20260925.md) |
| 3 | 25/09 | Chẩn đoán task branch | Hopper, BC state-only độc lập | Task loss tách khỏi encoder, encoder thấy a_{t-1}; BC state-only 5k update ≈ 98 normalized (Hopper-medium) | FACT | [TASK_REPRESENTATION](../archive/historical_docs/reports/TALP_TASK_REPRESENTATION_DIAGNOSIS_20260925.md) |
| 4 | 25/09 | Held-out verifier | Hopper medium/simple | BC độc lập rất mạnh; verifier không thắng BC | REJECTED | [HOPPER_TWO_DATA](../archive/historical_docs/reports/HOPPER_TWO_DATA_CPU_PAPER_PILOT_20260925.md) |
| 5 | 25/09 | Crossfit-weighted BC, fold-consensus | 5 dataset CPU | Thua BC về mean 5/5 tập, std giữa seed cao hơn 5/5 | REJECTED | [FIVE_TASK_NOVELTY](../archive/historical_docs/reports/TALP_FIVE_TASK_NOVELTY_CPU_20260925.md) |
| 6 | 25/09 | Realized world error budget | Hopper medium/simple | Không thắng task, kém giảm beta cố định | REJECTED | [ERROR_BUDGET](../archive/historical_docs/reports/TALP_REALIZED_WORLD_ERROR_BUDGET_20260925.md) |
| 7 | 25/09 | Closed-loop repair (done head) | Hopper-medium, 8 seed | Edit do model chọn 52,5 < random cùng coverage 83,8 < base 98,0; biến thể test-time selection thất bại thứ 9 | REJECTED | [CLOSED_LOOP_REPAIR](../archive/historical_docs/reports/TALP_CLOSED_LOOP_REPAIR_20260925.md) |
| 8 | 25/09 | Selection curse + oracle | Hopper/HalfCheetah/Ant, MuJoCo clone oracle | Oracle γ=1 full horizon thắng base 3/3 seed Hopper-medium (121,4 vs 104,0); γ=0,99 hại; critic/world selector có ρ≈0 | FACT / OPEN (analysis) | [SELECTION_CURSE](../archive/historical_docs/reports/TALP_SELECTION_CURSE_A_20260925.md), [ORACLE](../archive/historical_docs/reports/TALP_A_ORACLE_VA_DINH_VI_PAPER_20260925.md) |
| 9 | 25–29/09 | TALP-10 Kaggle (runner legacy) | 4/10 tập, seed 401–408, 100 ep | Hopper-medium `wvta_p10` 110,29 vs `task` 96,97, 8/8 seed; 3 tập còn lại ≈ hòa; `plan_all` hại mạnh. Runner có leakage preprocessing, chưa có return thô | EXPLORATORY | [TONG_QUAN](../archive/historical_docs/reports/TALP10_TONG_QUAN_KET_QUA_20260929.md), [PHAN_TICH](../archive/historical_docs/reports/TALP10_PHAN_TICH_BAN_THAO_20260929.md) |
| 10 | 05/10 | Leakage audit + PRO v2.1 | 10 tập, 11.473 episode | Xác nhận leakage scaler và `pos_weight` toàn corpus ở runner cũ; PRO sửa train-only, group split, logit correction, FQE | INFRA | [PAPER_REVIEW](../archive/historical_docs/reports/TALP10_PRO_PAPER_REVIEW_20261005.md) |
| 11 | 05/10 | PRO v2.1 pilot CPU | Hopper/HalfCheetah-medium full corpus, seed 501–503, 10 ep | `guard_p10` CI chứa 0 cả hai tập | EXPLORATORY | [PAPER_REVIEW](../archive/historical_docs/reports/TALP10_PRO_PAPER_REVIEW_20261005.md) |
| 12 | 05/10 | PRO v2.2 pilot 4 × 3 | 4 tập medium, 128 ep subset, seed 501–503, 20 ep | `guard_p10`: Walker +9,4 norm, Hopper/Ant giảm; cả 4 CI chứa 0; BC ensemble yếu hơn bc1 trên Hopper | EXPLORATORY | [FOUR_DATA](../archive/historical_docs/reports/TALP10_PRO_FOUR_DATA_3SEED_20261005.md) |
| 13 | 05/10 | Residual transport | Checkpoint #12, 6 reset dev, oracle 34 state | CI primary vs task chứa 0; random replay thắng trên Ant; tail/value error lớn hơn one-step world error 56–146 lần | OPEN (yếu) | [RESIDUAL_TRANSPORT](../archive/historical_docs/reports/TALP10_RESIDUAL_TRANSPORT_SMOKE_20261005.md) |
| 14 | 06/10 | Paired Bellman defect, symmetric penalty | Checkpoint #12, 4 medium × 3 seed × 6 reset, 576 rollout + 192 oracle branch/12 state | Primary thua random cùng 7 edit trên HalfCheetah (64,67 vs 102,04), giống min-horizon gate ở 12/12 oracle state; chưa có hiệu ứng riêng của penalty | REJECTED (penalty hiện tại; exploratory) | [BELLMAN_DEFECT](../archive/historical_docs/reports/TALP10_PAIRED_BELLMAN_DEFECT_20261006.md), [raw logs](../archive/historical_logs/bellman_defect_smoke_four_3seed_20261006/) |
| 15 | 05–06/10 | Dừng CPU và phục hồi runtime Windows | Dừng pytest PID12484; process-local WMI fallback; suite40 tests | WMI treo gây import torch treo; fallback Python trong launcher khắc phục, không sửa dịch vụ/library; không còn TALP Python chạy nền sau run | INFRA | [process stop](../archive/historical_logs/misc/process_stop_20261005.json), [launcher](../src/run_cpu.py), [test log](../archive/historical_logs/misc/bellman_defect_tests_20261006.log) |
| 16 | 06/10 | C11 foundation, strong-head control | 4 medium, cap128, seed501–503, cumulativeBC20k/world8k | BC mạnh lên trên Walker/Ant; head0 tốt hơn ensemble Hopper, nhưng HalfCheetah vẫn yếu | EXPLORATORY (baseline) | [C11 report](../archive/historical_docs/reports/TALP_C11_RESEARCH_20261006.md), [foundation](../archive/historical_logs/c11_foundation_four_3seed_20261006_v1b/) |
| 17 | 06/10 | C11 MC initialization/potential vs plain FQE | 6k critic/1.5k proposal,4×3×6 reset; locked-bank oracle12 states | MC sửa thang Q nhưng tail rank error không giảm ổn định; primary guard không vượt BC đủ tin cậy | REJECTED (primary hiện tại; exploratory) | [C11 report](../archive/historical_docs/reports/TALP_C11_RESEARCH_20261006.md), [round1](../archive/historical_logs/c11_critic_round1_20261006/) |
| 18 | 06/10 | C11 duration/reward decomposition và double-output capacity | Round2+fresh10-reset validation,4medium×3seeds | Duration Walker127,06 vs head0123,24 nhưng ensemble131,72; CI task chứa0, mean4task+1,27 CI[−3,06;8,53]; chưa paper/SOTA | OPEN_WEAK (secondary; không confirmation) | [C11 report](../archive/historical_docs/reports/TALP_C11_RESEARCH_20261006.md), [raw validation](../archive/historical_logs/c11_validation_20261006/) |
| 19 | 06/10 | HalfCheetah full-support BC control | Same init/64×2/batch128/20k,116k vs901k train transitions | Full-data head02,56 vs subset4,85; thêm data chưa giải quyết BC yếu dưới budget/capacity này | FACT (pilot có điều kiện) | [support control](../archive/historical_logs/c11_half_support_control_20261006/), [C11 report](../archive/historical_docs/reports/TALP_C11_RESEARCH_20261006.md) |
| 20 | 06/10 | C11 v4 standalone Kaggle | Onefile/no local modules/no argv;68 tests; paste+fresh-process partial resume | Pause update105 rồi resume cho parameters/raw rolls bitwise như uninterrupted; giữ source/data/config/package signatures | INFRA | [onefile](../src/talp_c11_kaggle.py), [runbook](../archive/historical_docs/reports/TALP_C11_KAGGLE_RUNBOOK_20261006.md), [verification](../archive/historical_logs/c11_release_v4_check_20261006/verification.json) |
| 21 | 06/10 | C11 v5 audit setting/paper/seed independence | 10 corpus/11.473episodes/9.995.635transitions;70 tests;8seed×2reset×6mode technical smoke | Full5×50→8×100; sửa cross-seed loss/clipping, L(tau1)=1, full reserved overlap; v4 raw analysis tái tính khớp, chưa full GPU/novel method | INFRA / AUDITED | [audit/thay đổi](../archive/historical_docs/audits/TALP11_KAGGLE_AUDIT_20261006.md), [novelty + BCOL prior art](../archive/historical_docs/audits/TALP11_NOVELTY_REVIEW_20261006.md), [artifacts](../archive/historical_docs/audits/c11_audit_20261006/verification.json) |
| 22 | 06/10 | C11 v6 Kaggle corpus discovery | User full startup thiếuhopper-simple;47 tests;real ZIP×8seeds×2resets×6modes | Nhận ZIP/wrapper/metadata-ID, cache hashes, báo all missing tasks/startup failed; v6 smoke weights/raw arrays bitwise bằng v5, giữ8×100 full setting | INFRA | [fix report](../archive/historical_docs/audits/TALP11_KAGGLE_DATA_FIX_20261006.md), [verification](../archive/historical_docs/audits/c11_data_fix_20261006/verification.json) |
| 23 | 03/11 audit | C11 v6 Kaggle user notebook | 5 dataset, seed501–508,100 reset/seed/mode; raw outputs và manifest | Hopper-medium proposal−task +315,7 raw, 8/8 seed, nhưng guard−proposal CI chứa 0; Hopper-expert guard−proposal −256,7 raw, 1/8 seed cải thiện. So sánh hậu nghiệm, development; chưa đủ claim method | EXPLORATORY | [Kaggle audit/novelty](../archive/historical_docs/reports/TALP_C11_KAGGLE_NOVELTY_20261103.md), [raw seed analysis](../archive/c11_v6_baseline/kaggle_run_c11_20261103/raw_seed_analysis.json) |
| 24 | 03/11 | Factual-TD paired calibration gate | Checkpoint #23 Hopper-medium/expert ×8 seed×20 reset×7 mode, group-heldout offline calibration | Medium gate−BC ensemble +358,3 raw CI[−93,7;767,7]; expert −131,6 CI[−332,6;47,3], expert gate gần random-half với coverage khác. Không đạt tiêu chí full | NO-GO FULL / EXPLORATORY | [protocol](../archive/historical_docs/reports/TALP_C11_CALIBRATION_PILOT_20261103.md), [kết quả và audit](../archive/historical_docs/reports/TALP_C11_CALIBRATION_RESULTS_20261103.md) |
| 25 | 28/11 | Kiểm tra bản Git và Kaggle quickstart | Tính lại #23–24 từ raw arrays, 87 test TALP, 19 self-test legacy, smoke Hopper-medium 24 rollout | Kiểm chứng pipeline và thống kê. Smoke dùng lại reset development 12.810.000–12.810.001 | INFRA | [Tổng hợp nghiên cứu](RESEARCH_SYNTHESIS.md), [Kaggle quickstart](../kaggle/README.md) |

## Bài học rút ra (không lặp lại)

- Model/critic học offline chọn action lúc suy luận đã thất bại ≥ 9 biến thể (#1, #2, #4–#7). Ý tưởng mới thuộc họ này phải nêu rõ cơ chế khác và vượt random cùng actual coverage.
- Nút thắt đo được là **value/tail ranking**, không phải one-step world error (#8, #13).
- BC mạnh làm mất headroom giả; luôn so với BC mạnh (#3, #4, #12).
- Coverage cao (`*_all`) dễ gây hại; tên `p10` không bảo đảm coverage khớp (#9, #13).

## Panel registry (seed và reset đã dùng)

| Block | Mục đích | Trạng thái |
|---|---|---|
| Training seed 401–408 | TALP-10 Kaggle legacy | đã dùng |
| Training seed 501–508 | PRO (pilot dùng 501–503) | đang dùng |
| Online reset 102007–102021, 810000+ | Các vòng tháng 9 | đã xem |
| Online reset 1.810.000+ | PRO validation | đã xem |
| Online reset 2.810.000+ | PRO **test** | **chưa xem, giữ cho confirmation** |
| Online reset 3.810.000–3.810.005 | Residual transport dev | đã xem |
| Online reset 4.810.000 | Oracle chẩn đoán | đã xem |
| Online reset 5.810.000–5.810.049 | Dành cho strong-baseline full-corpus Kaggle prereg | chưa dùng trong vòng CPU này; kiểm log Kaggle trước reuse |
| Online reset 6.810.000–6.810.005 | Paired Bellman defect closed-loop dev (#14) | đã xem, exploratory |
| Online reset 7.810.000 | Paired Bellman defect oracle time20 (#14) | đã xem, diagnostics only |
| Online reset 8.810.000–8.810.005 | C11 foundation baseline; v5 technical smoke dùng lại8.810.000–8.810.001 | đã xem; technical reuse không confirmation |
| Online reset 9.810.000–9.810.005 | C11 critic round1 | đã xem, exploratory |
| Online reset 10.810.000–10.810.005 | C11 duration/capacity round2 | đã xem, exploratory |
| Online reset 11.810.000–11.810.009 | C11 frozen development-validation | đã xem; không final confirmation |
| Online reset 12.810.000–12.810.099 | C11 Kaggle development panel100 resets | đã dùng trong notebook 5 dataset (#23); không dùng làm untouched confirmation |
| Online reset 13.810.000 | C11 locked-bank oracle/time20 | đã xem, diagnostics only |
| Online reset 14.810.000–14.810.005 | HalfCheetah full-vs-subset BC | đã xem, baseline only |
| Online reset 15.810.000–15.810.019 | C11 factual-TD calibration pilot, Hopper-medium/expert | đã dùng, development; không dùng làm untouched confirmation |
| Online reset 16.810.000–16.810.019 | CAR-RL v6 locked-bank oracle & matched-random dev diagnostic ([PREREG](prereg/PREREG_CAR_RL_V6_ORACLE_DIAGNOSTIC_20261204.md)) | đã đăng ký, chưa chạy; diagnostics only |

Khi dùng block mới, cập nhật bảng này cùng lúc với prereg.
