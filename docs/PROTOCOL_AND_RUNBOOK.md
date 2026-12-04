# Quy chuẩn Khoa học & Hướng dẫn Chạy (Protocol & Runbook)

Tài liệu này tổng hợp các bất biến kỹ thuật/khoa học bắt buộc và lệnh chạy chuẩn cho các pipeline mới trong repository.

---

## 1. Bất biến Khoa học (Non-Negotiable Invariants)

1. **Gate 0 — Đọc Ledger trước mọi thí nghiệm**: Luôn kiểm tra [EXPERIMENT_LEDGER.md](EXPERIMENT_LEDGER.md) và [RESEARCH_SYNTHESIS.md](RESEARCH_SYNTHESIS.md) trước khi đề xuất ý tưởng mới. Không lặp lại cơ chế đã `REJECTED` dưới tên gọi mới.
2. **Không bao giờ train trên nhãn Oracle**: Rollout phân nhánh simulator (`src/oracle_probe_v6.py`) chỉ dùng để chẩn đoán hậu nghiệm. Nếu một phương pháp dùng simulator rollouts lúc train, phải khai báo rõ là *simulator-assisted*.
3. **Kỷ luật Panel Registry**: Tuyệt đối không chạm vào test panel xác nhận **`2_810_000+`** trong quá trình phát triển hay phân tích khám phá. Mọi block reset development mới phải được đăng ký trước trong bảng Panel Registry ở [EXPERIMENT_LEDGER.md](EXPERIMENT_LEDGER.md) kèm file tiền đăng ký trong `docs/prereg/`.
4. **Chống Data Leakage**:
   - Mọi tham số chuẩn hóa (`obs_mean`, `obs_std`, `reward_scale`, `rtg_scale`), `reward_mean`, và `termination pos_weight` chỉ được fit trên split `train`.
   - Split `train / validation / test` phải gom nhóm theo episode liên thông / reset chung (các mức `simple / medium / expert` của cùng một môi trường MuJoCo dùng chung initial state).
5. **Đơn vị thống kê = Training Seed**: Khoảng tin cậy 95% (paired bootstrap CI) tính trên **trung bình của từng training seed** (`501–508`), có điều kiện trên panel reset ghép cặp. Không coi nhiều episode trong cùng một model đã train là mẫu độc lập.
6. **Bất biến Frozen Snapshots**:
   - Giữ `src/talp_c11_kaggle.py` nguyên vẹn từng byte (SHA-256 `4FD3A54145427235E32F9D7714CBD346243BFFFF2702CE72EA7273D70EB2601E`) để tương thích checkpoint/resume v6.
   - Không sửa các file frozen trong `archive/c11_v6_baseline/` và `archive/historical_docs/audits/c11_*`.
7. **Thang phân loại Claim**: Gắn rõ mọi phát biểu với mức `audited`, `derived`, `tested`, `exploratory`, `confirmed`, hoặc `unsupported`. Không gọi ensemble `std` là confidence interval; không gọi `mean - kappa * std` là bảo đảm an toàn; luôn báo cáo **actual edit rate** và chuẩn nhiễu khi so các mode `p10`.

---

## 2. Chẩn đoán & Pipeline Kiểm chứng Local

Yêu cầu tối thiểu tại local: Python 3.10+ và NumPy (`pip install numpy`).

```powershell
# 1. Chạy unit tests pure-NumPy cho metrics phân rã lỗi & matched-random control
python -m unittest discover -s tests -p "test_car_rl_*.py" -v

# 2. Kiểm tra dry-run protocol của probe v6 (không cần PyTorch/MuJoCo)
python -X utf8 src/oracle_probe_v6.py --dry-run-plan

# 3. Kiểm tra CLI wrapper cho Kaggle
python -X utf8 kaggle/run_oracle_probe_v6.py --help
python -X utf8 kaggle/run_talp_c11.py --help

# 4. Kiểm tra cú pháp toàn bộ mã nguồn đang hoạt động
python -m compileall -q src tests kaggle

# 5. Tái kiểm thống kê raw v6 từ archive (phải giữ nguyên raw_seed_analysis.json)
python -X utf8 archive/c11_v6_baseline/kaggle_run_c11_20261103/analyze_raw.py
```

Khi máy có đủ stack PyTorch + Gymnasium + MuJoCo + h5py + pytest (`pip install -r requirements.txt pytest`):

```powershell
python -m pytest tests -q
```

---

## 3. Chạy trên Kaggle GPU (V6 Oracle Probe & TALP-C11)

Xem hướng dẫn chi tiết từng cell notebook tại [kaggle/README.md](../kaggle/README.md).

### Chạy Locked-Bank Oracle Diagnostic + Matched-Random trên v6 Checkpoints

```bash
python /tmp/world-model-action/kaggle/run_oracle_probe_v6.py \
  --datasets hopper-medium hopper-expert walker2d-medium \
  --num-resets 20 \
  --device cuda \
  --run-closed-loop-matched-random
```

### Đóng gói dữ liệu Minari 10 tập lên Kaggle Datasets

```powershell
python -X utf8 src/make_minari10_zip.py
```

### Tạo lại biểu đồ baseline v6 + pilot

```powershell
python -X utf8 src/plot_paired_returns.py
```
