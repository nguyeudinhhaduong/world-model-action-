# CAR-RL (*Counterfactual Action Ranking in Offline RL*)

Nghiên cứu **khi nào và vì sao mô hình thế giới + critic xếp sai thứ hạng hành động thay thế phản thực** so với policy tham chiếu Behavior Cloning (`BC head0`) trong Offline Continuous Control (`Minari` / `MuJoCo`: `Hopper`, `Walker2d`, `HalfCheetah`, `Ant`).

**Tổng hợp kết quả hiện tại:** Trên `Hopper-medium` (GPU v6, 24.000 rollouts), `proposal_p10` cải thiện **+315,7 raw return** so với `BC head0` ở 8/8 training seed, nhưng thêm `guard_p10` không vượt `proposal_p10` (`-12,1`) và làm giảm mạnh trên `Hopper-expert` (`-256,7`) lẫn `Walker2d-medium` (`-37,1`). Pilot hiệu chỉnh factual-TD (2.240 rollouts) trả về **NO-GO**. Trọng tâm hiện nay là tách rõ sai số dự đoán 1 bước của World Model và sai số Tail Critic trên cùng candidate bank, kèm đối chứng random khớp mức can thiệp và chuẩn nhiễu. Xem chi tiết tại [docs/RESEARCH_SYNTHESIS.md](docs/RESEARCH_SYNTHESIS.md).

## Cấu trúc Repository

| Thư mục / Tệp | Vai trò |
|---|---|
| `src/` | Mã nguồn lõi phẳng (`talp_c11_kaggle.py`, `oracle_probe_v6.py`, `ranking_metrics.py`, `matched_random.py`, `calibration_pilot.py`, `plot_paired_returns.py`, `make_minari10_zip.py`, `run_cpu.py`) |
| `tests/` | Unit & regression tests (`test_car_rl_diagnostics.py`, `test_talp_c11_kaggle.py`, `conftest.py`) |
| `kaggle/` | Entrypoint chạy Kaggle (`run_oracle_probe_v6.py`, `run_talp_c11.py`, `README.md`) |
| `docs/` | Tài liệu lõi cô đọng ([RESEARCH_SYNTHESIS.md](docs/RESEARCH_SYNTHESIS.md), [EXPERIMENT_LEDGER.md](docs/EXPERIMENT_LEDGER.md), [PROTOCOL_AND_RUNBOOK.md](docs/PROTOCOL_AND_RUNBOOK.md)), `prereg/`, `figures/` |
| `experiments/` | Không gian sạch chứa cấu hình cho thí nghiệm mới (`configs/`) |
| `data/` | Thư mục dữ liệu Minari local (gitignore) |
| `outputs/` | Thư mục ghi output chạy mới tại local (gitignore) |
| `archive/` | Lưu trữ có cấu trúc kết quả baseline v6 (`c11_v6_baseline/`), legacy TALP-10 (`legacy_talp10/`), tài liệu/log cũ và BabyAI (`parallel_world_rl/`) |

## Kiểm tra nhanh (Local)

```powershell
# 1. Unit tests pure-NumPy cho chẩn đoán ranking & matched-random
python -m unittest discover -s tests -p "test_car_rl_*.py" -v

# 2. Dry-run giao thức chẩn đoán v6 (không cần PyTorch/MuJoCo)
python -X utf8 src/oracle_probe_v6.py --dry-run-plan

# 3. Tái kiểm thống kê raw GPU v6 từ dữ liệu lưu trữ
python -X utf8 archive/c11_v6_baseline/kaggle_run_c11_20261103/analyze_raw.py
```

## Tài liệu chính

| Tài liệu | Nội dung |
|---|---|
| [Tổng hợp Nghiên cứu](docs/RESEARCH_SYNTHESIS.md) | Bài toán, bảng kết quả v6/pilot, prior art, cơ chế đã bác bỏ & hướng đi |
| [Sổ Thí nghiệm (Gate 0)](docs/EXPERIMENT_LEDGER.md) | Lịch sử 25 vòng thí nghiệm, bài học và Panel Registry |
| [Quy chuẩn & Runbook](docs/PROTOCOL_AND_RUNBOOK.md) | Bất biến chống leakage, bootstrap theo seed & lệnh chạy local/Kaggle |
| [Kho lưu trữ (`archive/`)](archive/README.md) | Mục lục di sản cũ, mã legacy và baseline v6 |
