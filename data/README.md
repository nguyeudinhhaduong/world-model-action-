# Data (`data/`)

Thư mục lưu corpus offline **Minari MuJoCo** tại máy cục bộ (toàn bộ dữ liệu HDF5/JSON/ZIP trong thư mục này được `.gitignore` bỏ qua, chỉ giữ `README.md`).

## Tải dữ liệu Minari cho smoke / thử nghiệm local

```powershell
python -m pip install -r requirements.txt
$env:MINARI_DATASETS_PATH = Join-Path (Get-Location) 'data'
minari download mujoco/hopper/medium-v0
```

Đóng gói 10 tập Minari để upload lên Kaggle Datasets:

```powershell
python -X utf8 src/make_minari10_zip.py
```
