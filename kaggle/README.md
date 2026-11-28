# Chạy TALP-C11 trên Kaggle

Các bước dưới đây chạy một smoke trên Hopper-medium với CPU. Sau khi xác nhận dữ liệu và chương trình hoạt động, bạn có thể chuyển sang pilot hoặc full trên GPU. Entry point là [run_talp_c11.py](run_talp_c11.py), dùng [mã mô hình và huấn luyện TALP-C11 v6](../talp_mujoco/code/talp_c11_kaggle.py).

## 1. Tạo Notebook và tải mã

Tạo một **Kaggle Notebook** kiểu Python. Bật **Internet** trong **Settings → Session options** để tải mã và cài các dependency cần thiết. Kaggle cung cấp PyTorch sẵn. Runner cài đúng phiên bản Gymnasium, MuJoCo và h5py khi cần. [Tài liệu Kaggle Notebooks](https://www.kaggle.com/docs/notebooks)

Dán cell sau và chạy.

```bash
%%bash
set -e
repo=/tmp/world-model-action
if [ ! -d "$repo/.git" ]; then
  git clone --depth=1 https://github.com/nguyeudinhhaduong/world-model-action-.git "$repo"
fi
```

## 2. Chạy smoke

Nếu đã có corpus Minari, chọn **Add Input** để gắn thư mục chứa `main_data.hdf5` và `metadata.json`, hoặc ZIP có layout Minari. Smoke chỉ cần `mujoco/hopper/medium-v0`. Chạy cell sau để runner dò dữ liệu trong `/kaggle/input`.

```python
!python /tmp/world-model-action/kaggle/run_talp_c11.py --profile smoke --device cpu
```

Nếu chưa có corpus, dùng cell dưới đây để tải đúng tập Hopper-medium từ Farama và chạy smoke. [Hopper-medium trên Minari](https://minari.farama.org/v0.5.3/datasets/mujoco/hopper/medium-v0/)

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

Smoke thành công khi log ghi `Finished complete`. Thư mục `/kaggle/working/talp_c11_v6_smoke/` có `manifest.json` và `hopper-medium.json`. Kết quả gồm **24 rollout** từ 2 seed × 2 reset × 6 mode và dùng để kiểm tra đường chạy.

## 3. Chạy pilot hoặc full

Bật **GPU** trong **Settings → Session options → Accelerator**. Gắn đủ corpus bằng **Add Input** và chạy lại cell tải mã nếu Kaggle khởi động lại phiên. Có thể thêm `--data-root /kaggle/input/...` vào lệnh để chỉ định đúng folder hoặc ZIP. [Cấu hình từng profile](../talp_mujoco/research/TALP_C11_KAGGLE_RUNBOOK_20261006.md)

```python
# Pilot mặc định dùng Hopper, Walker2d, HalfCheetah và Ant ở mức medium.
!python /tmp/world-model-action/kaggle/run_talp_c11.py --profile pilot --device cuda
```

```python
# Full mặc định dùng 10 dataset. Ví dụ này chỉ chạy Hopper-medium.
!python /tmp/world-model-action/kaggle/run_talp_c11.py --profile full --device cuda --datasets hopper-medium --out-dir /kaggle/working/talp_c11_full_hopper
```

| Profile | Dữ liệu mặc định | Training seed | Reset mỗi seed và mode |
|---|---:|---:|---:|
| `smoke` | 1 tập | 2 | 2 |
| `pilot` | 4 tập medium | 3 | 6 |
| `full` | 10 tập | 8 | 100 |

Mỗi profile có thư mục output riêng. Khi đổi tập dữ liệu hoặc cấu hình, đặt `--out-dir` mới. Để tiếp tục một lượt đang dở, chạy lại cùng lệnh với cùng source, dữ liệu, cấu hình và phiên bản thư viện. Sang phiên Kaggle mới, lưu output notebook rồi gắn output đó bằng **Add Input** để runner tìm checkpoint tương thích. [Chi tiết checkpoint và resume](../talp_mujoco/research/TALP_C11_KAGGLE_RUNBOOK_20261006.md)

## Nếu notebook báo lỗi

| Dấu hiệu | Cách xử lý |
|---|---|
| `Missing Minari datasets` | Mở `data_discovery.json` trong thư mục output, kiểm tra các dataset thiếu và đường dẫn đã dò. Gắn đúng corpus hoặc dùng `--data-root`. |
| `Ambiguous corpus` | Trỏ `--data-root` đến đúng một folder hoặc ZIP để giữ nguyên nguồn dữ liệu giữa các lần chạy. |
| `CUDA` không khả dụng | Bật GPU và kiểm tra lại accelerator. Smoke có thể chạy với `--device cpu`. |
| Checkpoint hoặc signature khác | Dùng cùng source và thông số nếu muốn resume. Khi bắt đầu thí nghiệm mới, chọn `--out-dir` mới. |

## Dùng bản một file

Nếu đã tải [talp_c11_kaggle.py](../talp_mujoco/code/talp_c11_kaggle.py) về máy, có thể dán nguyên file vào một cell Kaggle sau khi gắn corpus. Chạy cell cài biến môi trường dưới đây trước cell source để chọn smoke. Source chạy với profile full theo mặc định trên Kaggle.

```python
import json
import os

os.environ["TALP_C11_CFG"] = json.dumps({
    "profile": "smoke",
    "device": "cpu",
    "out_dir": "/kaggle/working/talp_c11_v6_smoke",
})
```
