# Kho lưu trữ lịch sử (`archive/`)

Thư mục này lưu toàn bộ kết quả thực nghiệm nền tảng đã khóa, mã nguồn legacy, các báo cáo audit/nhật ký cũ và nhánh thử nghiệm trước đây, tách biệt hoàn toàn khỏi không gian phát triển mới (`src/`, `experiments/`, `outputs/`, `docs/`).

> [!IMPORTANT]
> **Nguyên tắc bất biến:** Không chỉnh sửa các frozen outputs và source snapshots nằm trong `c11_v6_baseline/` và `historical_docs/audits/c11_*`.

## Mục lục thư mục

| Thư mục | Nội dung |
|---|---|
| `c11_v6_baseline/` | Kết quả chạy GPU **TALP-C11 v6** (`kaggle_run_c11_20261103/`, 24.000 rollouts trên 5 dataset × 8 training seed) và pilot hiệu chỉnh factual-TD (`kaggle_c11_calibration_pilot/`, 2.240 rollouts — **NO-GO cho full**). |
| `legacy_talp10/` | Mã nguồn (`code/`), regression tests (`tests/`), cấu hình (`configs/`) và ghi chú (`online_closure/`) của nhánh cũ **TALP-10 PRO v2.2**, `probe_talp_c11.py` (v4) và `summarize_talp_c11.py`. |
| `historical_docs/` | Tập hợp ~40 báo cáo theo ngày (`reports/`), preregistration cũ (`preregs/`), và 3 báo cáo audit kỹ thuật + novelty (`audits/`). Bản tổng hợp cô đọng mới nằm ở [docs/RESEARCH_SYNTHESIS.md](../docs/RESEARCH_SYNTHESIS.md). |
| `historical_logs/` | Raw logs của các vòng CPU/pilot tháng 10/2026 (`c11_validation_20261006/`, `c11_analysis_20261006/`, `c11_locked_candidate_oracle_20261006/`, `pro_pilot_four_3seed_20261005/`, `residual_transport_*`, `bellman_defect_*`, và `misc/`). |
| `parallel_world_rl/` | Di sản giai đoạn đầu trên môi trường rời rạc BabyAI KeyCorridor (`docs/`, `runs/kaggle_v2_smoke/`, `README_LEGACY.md`). Đã loại bỏ 6 bản sao doc trùng lặp và 1 file backup tiền-smoke. |
| `manifests/` | Manifest kiểm kê cleanup lịch sử (`cleanup_manifest_20261005.json`, `CLEANUP_PROPOSED_DELETIONS_20261005.json`). |

## Tái kiểm tra dữ liệu baseline v6

Chạy từ thư mục gốc repository (chỉ cần NumPy):

```powershell
# Tái tính toàn bộ paired statistics của v6 từ raw JSON (phải giữ nguyên raw_seed_analysis.json)
python -X utf8 archive/c11_v6_baseline/kaggle_run_c11_20261103/analyze_raw.py

# Kiểm toán lại calibration pilot (yêu cầu đặt thêm *.pt vào user_outputs/talp_c11_v6/)
python -X utf8 archive/c11_v6_baseline/kaggle_c11_calibration_pilot/audit_pilot.py
```
