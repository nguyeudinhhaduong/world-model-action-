# Lịch sử TALP-MuJoCo (nay là CAR-RL)

[Hướng dẫn bắt đầu trên Kaggle](../kaggle/README.md) gồm smoke, tải dữ liệu,
pilot/full và resume. [Báo cáo tổng hợp](research-report.md) cập nhật
kết quả GPU v6 trên 5 dataset, pilot hiệu chỉnh factual TD và hướng nghiên cứu.

Bản giao mới **TALP-C11 v6**: [một file Kaggle](../src/car_rl/talp_c11_kaggle.py),
[cách paste/chạy/resume](research/TALP_C11_KAGGLE_RUNBOOK_20261006.md) và
[báo cáo 6.120 rollout](research/TALP_C11_RESEARCH_20261006.md). Duration critic
là candidate exploratory; chưa vượt BC mạnh ổn định hoặc đạt SOTA. Suite 68
tests pass ở bản v4; v5 audit có 70 tests pass và 96 technical rollout trên 8 seeds.
Full mặc định nay 8 seeds × 100 episodes, sửa gradient clipping/loss riêng seed và
duration boundary. [Audit/thay đổi](../experiments/audits/TALP11_KAGGLE_AUDIT_20261006.md),
[novelty review](../experiments/audits/TALP11_NOVELTY_REVIEW_20261006.md).
Các kết quả 6.120 rollout thuộc source v4; chưa có efficacy full GPU cho v5.
V6 giữ settings học v5, nhận ZIP/folder corpus và lưu discovery errors; mặc định
output `/kaggle/working/talp_c11_v6`. Có 47 C11 tests pass và 96 technical rollout
từ ZIP thật, numerical results bitwise bằng v5 smoke.
[Bản sửa lỗi Kaggle missing-data](../experiments/audits/TALP11_KAGGLE_DATA_FIX_20261006.md).
PRO v2.2/source/checkpoints được giữ để tái lập lịch sử.

Nhánh **PRO v2.2** chạy độc lập với runner legacy. MLP/sampler/statistics nằm trong `src/car_rl/legacy_talp10/talp10_core.py`; đã đối chiếu initialization, forward, sampling và bootstrap với bản cũ.

| Nội dung | Vị trí |
|---|---|
| Sổ thí nghiệm, panel registry, bài học (đọc trước tiên) | [research/EXPERIMENT_LEDGER.md](research/EXPERIMENT_LEDGER.md) |
| Quy trình nghiên cứu (skill `rl-research`) | [../.agents/skills/rl-research/SKILL.md](../.agents/skills/rl-research/SKILL.md) |
| Train, validation và frozen test (legacy PRO) | [../src/car_rl/legacy_talp10/talp10_pro.py](../src/car_rl/legacy_talp10/talp10_pro.py) |
| C11 standalone: settings/audit/train/evaluate/resume trong một file | [../src/car_rl/talp_c11_kaggle.py](../src/car_rl/talp_c11_kaggle.py) |
| Tính lại raw C11 statistics | [../src/car_rl/summarize_talp_c11.py](../src/car_rl/summarize_talp_c11.py) |
| C11 locked candidate oracle (v4) | [../src/car_rl/probe_talp_c11.py](../src/car_rl/probe_talp_c11.py) |
| Core và dataset catalog (legacy PRO) | [../src/car_rl/legacy_talp10/talp10_core.py](../src/car_rl/legacy_talp10/talp10_core.py) |
| Audit và preprocessing (legacy PRO) | [../src/car_rl/legacy_talp10/talp10_protocol.py](../src/car_rl/legacy_talp10/talp10_protocol.py) |
| Regression tests | [../tests/test_talp10_pro.py](../tests/test_talp10_pro.py) |
| Xuất bảng và biểu đồ (legacy PRO) | [../src/car_rl/legacy_talp10/summarize_talp10_pro.py](../src/car_rl/legacy_talp10/summarize_talp10_pro.py) |
| Prototype residual transport và oracle một lần sửa | [../src/car_rl/legacy_talp10/talp10_residual_transport.py](../src/car_rl/legacy_talp10/talp10_residual_transport.py) |
| Phân tích smoke transport và direct-Q control | [../src/car_rl/legacy_talp10/summarize_talp10_transport.py](../src/car_rl/legacy_talp10/summarize_talp10_transport.py) |
| Kiểm tra transport và khôi phục physics | [../tests/test_talp10_residual_transport.py](../tests/test_talp10_residual_transport.py) |
| Paired Bellman defect candidate, controls và oracle | [../src/car_rl/legacy_talp10/talp10_bellman_defect.py](../src/car_rl/legacy_talp10/talp10_bellman_defect.py) |
| Tính lại paired statistics của defect | [../src/car_rl/legacy_talp10/summarize_talp10_defect.py](../src/car_rl/legacy_talp10/summarize_talp10_defect.py) |
| CPU launcher với process-local Windows WMI fallback | [../src/car_rl/run_talp_cpu.py](../src/car_rl/run_talp_cpu.py) |
| Skill `rl-paper-research` | [../.agents/skills/rl-paper-research/SKILL.md](../.agents/skills/rl-paper-research/SKILL.md) |
| Đóng gói corpus Kaggle | [../src/car_rl/make_minari10_zip.py](../src/car_rl/make_minari10_zip.py) |
| Pilot 4 dataset × 3 seed | [cấu hình](research/pro_configs/pilot_four_3seed.json) |
| Kết quả cleanup và pilot | [báo cáo](research/TALP10_PRO_FOUR_DATA_3SEED_20261005.md) |
| Residual transport: smoke, tín hiệu yếu và novelty | [báo cáo nghiên cứu](research/TALP10_RESIDUAL_TRANSPORT_SMOKE_20261005.md) |
| Paired Bellman defect: kết quả âm và hướng cải thiện | [báo cáo 06/10](research/TALP10_PAIRED_BELLMAN_DEFECT_20261006.md) |
| Leakage, prior art và hướng paper | [paper review](research/TALP10_PRO_PAPER_REVIEW_20261005.md) |
| Hướng dẫn chạy | [runbook](research/TALP10_PRO_RUNBOOK_20261005.md) |

Chạy từ thư mục gốc repository:

```powershell
python -m pytest tests/test_talp10_pro.py -q
python src/car_rl/legacy_talp10/talp10_pro.py train --smoke --config docs/research/pro_configs/pilot_four_3seed.json --device cpu --out experiments/logs/smoke_four_new
python src/car_rl/legacy_talp10/talp10_pro.py train --config docs/research/pro_configs/pilot_four_3seed.json --device cpu --out experiments/logs/pilot_four_new
python src/car_rl/legacy_talp10/summarize_talp10_pro.py --results experiments/logs/pilot_four_new --out experiments/logs/pilot_four_new/figures
```

Smoke giữ 4 dataset và 3 seed khai báo, dùng 4 update/phase, 2 evaluation episodes. Pilot dùng 5.000/2.000/2.000/1.000 update cho task/world/value/proposal và 20 paired validation episodes/seed. Cấu hình CPU chọn 128 episode hoàn chỉnh từ split gốc bằng hash độc lập reward để hạn chế RAM; full config mặc định dùng toàn corpus. Kết quả pilot chưa phải confirmation cho paper. Mỗi lần chạy dùng một output mới.

`data_minari/` chứa corpus; `experiments/logs/` chứa raw returns/checkpoints; `docs/research/` giữ nghiên cứu. Đã nén và kiểm SHA256 rồi xóa 39 script legacy, 6 thư mục smoke cũ khỏi cây làm việc: [legacy archive](../archive/talp_mujoco_archives/legacy_talp_before_pro_cleanup_20261005.zip), [manifest](../archive/talp_mujoco_archives/cleanup_manifest_20261005.json). Liên kết code trong tài liệu lịch sử trỏ vào archive; bên trong giữ đường dẫn `code/...` và `logs/...`.

Refactor làm đổi protocol hash. Tái lập kết quả lịch sử bằng package/source snapshot tương ứng, tránh trộn protocol vào bảng confirmation.

Prototype residual transport dùng lại checkpoint pilot, calibration bank từ offline validation và 6 reset development mới. Đã chạy 504 rollout, thêm 144 rollout direct-Q control và 544 oracle branch trên 34 state; không train bằng oracle label hoặc dùng final test. Có gain smoke trên Walker2d/Ant nhưng candidate ranking còn yếu, random control chưa bị vượt ổn định và mọi CI primary vs task đều chứa 0. Novelty chưa được xác nhận; xem báo cáo và raw artifacts tại `experiments/logs/residual_transport_smoke_four_3seed_20261005/`.

Vòng paired Bellman defect ngày 06/10 chạy 576 rollout và 192 oracle branch trên
panel mới; **NO-GO cho symmetric penalty hiện tại**. False positives giảm cùng
abstention mạnh, nhưng primary không vượt gate min hai horizon; HalfCheetah
thua random cùng đúng 7 edits. Suite 40 tests pass. Raw artifacts ở
`experiments/logs/bellman_defect_smoke_four_3seed_20261006/`.

Skill `rl-paper-research` nằm tại `.agents/skills/rl-paper-research/SKILL.md`, cùng `rl-research` tại `.agents/skills/rl-research/SKILL.md`.
