# CAR-RL (trước đây là TALP) trong workspace World Model Action

Cập nhật đường dẫn 04/12/2026: code ở `src/car_rl/` (legacy PRO ở `src/car_rl/legacy_talp10/`), tests ở `tests/`, sổ thí nghiệm & báo cáo ở `docs/research/`, raw runs/audits/logs ở `experiments/`, skill `rl-research` ở `.agents/skills/rl-research/` và `.claude/skills/rl-research/`. Đọc `docs/research/EXPERIMENT_LEDGER.md` và `docs/research-report.md` trước khi đề xuất ý tưởng mới.

Snapshot lịch sử 06/10/2026; đọc trạng thái hiện tại trước khi dùng số liệu. Không hardcode đường dẫn máy cá nhân nếu user đang ở máy khác. Quy trình Claude hiện có ở `.claude/skills/rl-research/`.

Trong project, đọc `docs/research/EXPERIMENT_LEDGER.md` và báo cáo mới nhất trước ý
tưởng mới; dùng panel registry để tránh reuse nhầm. Xem
`docs/research/TALP10_PRO_PAPER_REVIEW_20261005.md`,
`docs/research/TALP10_PRO_FOUR_DATA_3SEED_20261005.md` và
`docs/research/TALP10_RESIDUAL_TRANSPORT_SMOKE_20261005.md` khi cần lịch sử.

PRO v2.2 code: `src/car_rl/legacy_talp10/talp10_pro.py`, `talp10_core.py`, `talp10_protocol.py`.
Pilot hiện có 4 medium dataset × 3 training seed 501/502/503, **128 offline
episode subset**; không full corpus/confirmation. BC ensemble Hopper yếu hơn
single BC head. Oracle nhỏ cho thấy tail-ranking error lớn hơn one-step world
error, nhưng không chứng minh value luôn là bottleneck trên mọi RL benchmark.
Residual transport chưa vượt random trên Ant. Tránh lặp gate variance/minimum
với tên mới; nêu khác biệt có thể falsify. Baseline đầy đủ có runner
`code/talp10_pro_kaggle.py` và prereg riêng, giữ độc lập với inference smoke.

Vòng `research/TALP10_PAIRED_BELLMAN_DEFECT_20261006.md`: 576 rollout, 12 oracle
states/192 branches; symmetric penalty NO-GO, HalfCheetah thua random cùng7
edits, oracle choices giống min-horizon gate12/12. Không thử lại penalty này
với tên khác mà thiếu giả thuyết mới. Panel6.810.000–6.810.005 và7.810.000 đã xem.

Đừng sửa các file ổn định chỉ để chạy một method mới: checkpoint signatures
phụ thuộc source/data/config/package. Dùng file mới và source snapshots.
Online test block 2.810.000+ được giữ cho confirmation ở snapshot này;
5.810.000+ dành strong-baseline Kaggle. Đọc registry hiện tại, không coi hai
block đó vĩnh viễn chưa dùng.

Local Windows đã chẩn đoán WMI treo khiến Python 3.12 `platform.machine()` và
`import torch` treo. Project có launcher `code/run_talp_cpu.py`; chỉ khi lỗi đó
còn áp dụng, dùng `--windows-no-wmi --threads 2` để fallback trong một process.
Không sửa installed Python/Torch hay tắt dịch vụ Windows. TEMP từng trỏ tới
`C:/MinGW/bin`, pytest tmp dir bị ACL chặn; dùng một basetemp mới trong workspace.
Đây là hướng dẫn có điều kiện, không bắt mọi máy disable WMI.

Ví dụ từ root project: `python -X utf8 -u talp_mujoco/code/run_talp_cpu.py
--windows-no-wmi --threads 2 talp_mujoco/code/<runner>.py <args>`.
Chọn threads/resource budget từ máy hiện tại. Chỉ dừng PID đã xác minh thuộc
run được yêu cầu dừng; ghi command line/cwd/time vào log.


C?p nh?t06/10/2026: `code/talp_c11_kaggle.py` l? b?n standalone m?t file,
kh?ng local-module import ho?c argv parser; v4 ch?n duration/reward candidate
sau development-validation, kh?ng primary confirmation. ??c b?o c?o m?i nh?t
`research/TALP_C11_RESEARCH_20261006.md` v? ledger tr??c khi ti?p t?c.
?? ch?y6.120 rollout,192 locked-bank oracle branches/12 states,68 tests.
MC s?a value scale nh?ng kh?ng s?a ranking ?n ??nh. Duration Walker127,06 vs
head0123,24, CI ch?a0 v? ensemble131,72; mean4tasks+1,27 CI[?3,06;8,53].
Full-support BC HalfCheetah d??i c?ng20k/64?2 ch?a m?nh; kh?ng d?ng headroom ??
l?m method evidence. Reward centering/SF decomposition ?? c? prior art.
C11 paste/no-__file__/argv v? partial resume ?? ki?m qua fresh process bitwise.
Panels8.810.000?11.810.000,13.810.000,14.810.000 ?? xem;12.810.000 d?nh default
Kaggle ch?a ch?y trong session n?y. Final2.810.000 v?n gi? nh?ng ph?i ??c registry.
