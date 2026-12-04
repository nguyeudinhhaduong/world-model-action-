# Chạy CAR-RL / TALP-C11 trên Kaggle

Các bước dưới đây hướng dẫn chạy smoke/pilot/full cho **TALP-C11 v6** ([src/talp_c11_kaggle.py](../src/talp_c11_kaggle.py)) và chạy chẩn đoán **Locked-Bank Oracle + Matched-Random** ([src/oracle_probe_v6.py](../src/oracle_probe_v6.py)) trên Kaggle Notebook. Xem thêm quy trình đầy đủ tại [docs/PROTOCOL_AND_RUNBOOK.md](../docs/PROTOCOL_AND_RUNBOOK.md).

## 1. Tạo Notebook và tải mã

Tạo một **Kaggle Notebook** kiểu Python, bật **Internet** (và **GPU** nếu chạy pilot/full/probe) trong **Settings → Session options**:

```bash
%%bash
set -e
repo=/tmp/world-model-action
if [ ! -d "$repo/.git" ]; then
  git clone --depth=1 https://github.com/nguyeudinhhaduong/world-model-action-.git "$repo"
fi
```

## 2. Chạy chẩn đoán Locked-Bank Oracle + Matched-Random (Ưu tiên hiện tại)

Sau khi gắn corpus Minari và dataset output chứa checkpoint v6 (`fork-of-world-model`) bằng **Add Input**, chạy:

```bash
!python /tmp/world-model-action/kaggle/run_oracle_probe_v6.py \
  --datasets hopper-medium hopper-expert walker2d-medium \
  --num-resets 20 \
  --device cuda \
  --run-closed-loop-matched-random
```

Kết quả được ghi ra `/kaggle/working/car_rl_oracle_probe_v6/` (`summary.json`, `SUMMARY.md`, và `<dataset>.json`).

## 3. Chạy smoke / pilot / full TALP-C11 v6

### Smoke trên CPU

```bash
%%bash
set -e
python -m pip install -q 'minari[hf]==0.5.3'
export MINARI_DATASETS_PATH=/tmp/talp-minari
if [ ! -f "$MINARI_DATASETS_PATH/mujoco/hopper/medium-v0/data/main_data.hdf5" ]; then
  minari download mujoco/hopper/medium-v0
fi
python /tmp/world-model-action/kaggle/run_talp_c11.py --profile smoke --device cpu --data-root "$MINARI_DATASETS_PATH"
```

Smoke thành công khi log ghi `Finished complete` (24 rollout từ 2 seed × 2 reset × 6 mode).

### Pilot hoặc Full trên GPU

```python
# Pilot mặc định: Hopper, Walker2d, HalfCheetah, Ant (medium), 3 seed, 6 reset
!python /tmp/world-model-action/kaggle/run_talp_c11.py --profile pilot --device cuda

# Full 1 tập ví dụ (Hopper-medium, 8 seed × 100 reset)
!python /tmp/world-model-action/kaggle/run_talp_c11.py --profile full --device cuda --datasets hopper-medium --out-dir /kaggle/working/talp_c11_full_hopper
```

| Profile | Dữ liệu mặc định | Training seed | Reset mỗi seed và mode |
|---|---:|---:|---:|
| `smoke` | 1 tập | 2 | 2 |
| `pilot` | 4 tập medium | 3 | 6 |
| `full` | 10 tập | 8 | 100 |

## Xử lý sự cố thường gặp

| Dấu hiệu | Cách xử lý |
|---|---|
| `Missing Minari datasets` | Mở `data_discovery.json` trong thư mục output để xem đường dẫn đã dò; gắn đúng corpus hoặc truyền `--data-root`. |
| `Ambiguous corpus` | Trỏ `--data-root` đến đúng một folder hoặc ZIP cố định. |
| `CUDA` không khả dụng | Kiểm tra Accelerator GPU trong Session options hoặc dùng `--device cpu` cho smoke. |
| Checkpoint hoặc signature khác | Giữ nguyên source, cấu hình và phiên bản thư viện khi resume; dùng `--out-dir` mới khi chạy thí nghiệm mới. |
