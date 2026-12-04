# Bối cảnh dự án CAR-RL (trước đây là TALP)

Nguồn sự thật cho lịch sử thí nghiệm là `docs/research/EXPERIMENT_LEDGER.md`. File này tóm tắt ràng buộc và quy ước; nếu mâu thuẫn với ledger hoặc code, tin ledger/code và sửa file này.

## Ràng buộc của người dùng

- Giữ kiến trúc TALP / CAR-RL: task branch (BC/policy) + worldview branch (proposal/sửa action) + world model (ensemble, reward, done head). Baseline chỉ là control.
- Tài liệu nghiên cứu và comment code viết bằng tiếng Việt (hoặc rõ ràng theo chuẩn module).
- Không chạy thí nghiệm nặng trên máy local; chuẩn bị gói Kaggle, người dùng chạy và dán log.
- Mục tiêu: paper hội nghị (người dùng nhắm rank A/B), cần novelty kiểm chứng và so sánh công bằng với GFP/FQL.
- Truy vết bằng Git + SHA256 source/config/data và source snapshot đi kèm run.

## Code hiện hành (`src/car_rl/`)

| File | Vai trò |
|---|---|
| `src/car_rl/talp_c11_kaggle.py` | Runner standalone C11 v6 cho Kaggle/local |
| `src/car_rl/talp_c11_calibration_pilot.py` | Pilot hiệu chỉnh factual-TD trên checkpoint v6 |
| `src/car_rl/probe_talp_c11.py` | Probe oracle khóa candidate bank v4 (lịch sử) |
| `src/car_rl/legacy_talp10/` | Bộ runner PRO v2.2 và các đối chứng cũ (`talp10_core.py`, `talp10_protocol.py`, `talp10_pro.py`, `talp10_residual_transport.py`, `talp10_bellman_defect.py`) |
| `tests/` | Regression tests và diagnostic unit tests (`pytest` / `unittest`) |
| `src/car_rl/make_minari10_zip.py` | Đóng gói corpus cho Kaggle |

Config trong `docs/research/pro_configs/`. Ablation JSON override DEFAULT, không kế thừa pilot; muốn ghép thì gộp thành một JSON.

## Dữ liệu và benchmark

- Minari MuJoCo 10 tập: hopper/walker2d/halfcheetah × simple/medium/expert + ant-medium. Corpus ở `data_minari/mujoco/`; zip Kaggle ở `archive/minari_mujoco10.zip`.
- 10 tập thuộc 4 họ môi trường; các mức chất lượng cùng môi trường **chung initial state/reset**.
- Tham chiếu SOTA: GFP (ICLR 2026) Appendix C, 1M update, 8 seed, 100 episode/seed; FQL là đối thủ mạnh. Số literature khác budget/split → chỉ để tham khảo.

## Sự kiện đã xác lập

- BC state-only độc lập rất mạnh (≈98 normalized Hopper-medium, 5k update). BC ensemble trong PRO pilot yếu hơn bc1 trên Hopper → cần khóa BC mạnh trước khi đo repair.
- Hopper-medium seed 12 ngã 100/100 episode dù val RMSE như seed tốt → val RMSE không dự báo closed-loop.
- Oracle γ=1 full horizon cải thiện được Hopper-medium; γ=0,99 gây hại. Tác vụ có termination: lệch mục tiêu; không termination: ranking kém (ρ≈0).
- Tail/value error áp đảo one-step world error (56–146 lần trên Walker/Ant).
- Termination positives rất hiếm trong validation (Hopper vài positive, HalfCheetah/Walker 0) → khó đánh giá calibration done head.

## Prior art phải trích và phân biệt

Time limits (Pardo 2018), TD3+BC, MBOP, MOPO, MOBILE, ARMOR, SPIBB, DPRL, ITPO/DWM, Decoupling Policy Extraction (2026), A2PR, PAR, DIVO, VIPO, VaGraM, Calibrated VAML, Value Learning Bottleneck (Park 2024), Discount factor (Hu 2022), FQL, GFP, SCAS (NeurIPS'24), CCIL (ICLR'24), DRIL, Recovery RL, Stable-BC, Fighting Copycat Agents. Bảng chi tiết: `research/TALP10_PRO_PAPER_REVIEW_20261005.md`, `research/TALP10_RESIDUAL_TRANSPORT_SMOKE_20261005.md`.

Không claim mới: kiến trúc BC + world ensemble + terminal value; time-awareness/γ=1; selective repair giữ baseline; relative/paired pessimism; inference-time repair bằng world model.

## Hai hướng paper đang mở

1. **Analysis**: "When offline action repair helps" — continuation policy, survival calibration, tần suất can thiệp; chấp nhận kết quả âm tái lập.
2. **Method** (chỉ nếu qua cổng 6): paired-error/residual transport estimator thắng random cùng coverage, direct-Q, joint-min sau khi BC và FQE đủ mạnh.
Ưu tiên kế tiếp (theo báo cáo 05/10): (a) khóa BC mạnh; (b) grid budget/target-update cho FQE, báo cả Bellman error lẫn ranking; (c) chỉ tiếp tục method khi thắng control cùng coverage; (d) full data + nhiều seed + panel mới.
