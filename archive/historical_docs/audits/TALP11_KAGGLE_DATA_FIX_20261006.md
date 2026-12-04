# C11 v6: sửa lỗi không tìm thấy corpus trên Kaggle

Log người dùng ngày06/10/2026 chạy xong bước cài thư viện, chọn `device=cuda`, rồi
dừng tại `discover_data`: không tìm thấy `hopper-simple`. **Lỗi làm dừng là
FileNotFoundError về dữ liệu**. Các cảnh báo pip báo conflict với
`kaggle-environments`/`dopamine-rl`; trong log này pip đã trả về và chương trình
đã đi tiếp. Chưa có bằng chứng những cảnh báo đó gây lỗi MuJoCo của TALP.

Chưa được xem filesystem Kaggle của người dùng nên không khẳng định dataset
chưa attach, còn nằm trong ZIP, thiếu một số task hay bị đổi layout. V6 hỗ trợ
các trường hợp phù hợp và ghi rõ những gì đã tìm thấy để phân biệt nguyên nhân.

## Thay đổi đã làm

Code giao: [talp_c11_kaggle.py](../code/talp_c11_kaggle.py), version
`talp-c11-standalone-20261006-v6-data-discovery`.

Diff đầy đủ v5 → v6: [code_changes.patch](c11_data_fix_20261006/code_changes.patch).

- Tìm thư mục có `main_data.hdf5` + `metadata.json` theo `dataset_id`, nhận cả
  wrapper directory hoặc folder đã bị đổi tên. Canonical-path/metadata mismatch
  bị từ chối. `data_root` explicit giới hạn search vào đúng folder/ZIP được chỉ.
- Khi không có extracted input cho task, tìm ZIP; giải nén **chỉ HDF5/metadata
  của các task yêu cầu**, giữ nguyên bytes. ZIP nhận layout Minari chuẩn với
  wrapper tùy ý; flattened ZIP không có namespace path cần giải nén trước để
  tìm theo metadata. Mặc định `auto_extract_zip=True`.
- Stream extraction, kiểm CRC qua ZIP reader, SHA256 từng file, cache theo
  SHA256 archive; reuse cache đã kiểm hash, khôi phục cached file bị hỏng. Không
  giải nén các member ngoài corpus, không dùng member path làm đường ghi file.
- Thư mục extracted input được ưu tiên; nhiều nguồn cùng ID nhưng khác bytes
  bị từ chối. Không tự bỏ task thiếu, không thay corpus bằng dataset khác, không
  tự tải Minari hoặc giảm số seed để chạy được.
- `data_discovery.json` lưu search paths, input names, available IDs, ZIPs và
  danh sách task thiếu. Thiếu data báo đầy đủ và hướng dẫn `Add Input`.
- Discovery failure cập nhật manifest thành `failed`, stage `data_discovery`,
  ghi `startup_error.json`; không để manifest `running` sau crash.
- Output mới mặc định `/kaggle/working/talp_c11_v6`, tránh source snapshot v5
  của lần chạy lỗi. Settings học vẫn **8 seeds×100 episodes**, package pins và
  toàn bộ loss/model/selector giữ nguyên v5. Signature source v6 khác v5, nên
  không ép resume checkpoint giữa hai version.

## Chạy lại trên Kaggle

**Cập nhật đường dẫn do người dùng cung cấp:**
`/kaggle/input/datasets/duong125/mujicoco/minari_mujoco10`.
Trong cùng kernel, sau cell v6 vừa báo `FileNotFoundError`, chạy cell sau:

```python
main({
    "data_root": "/kaggle/input/datasets/duong125/mujicoco/minari_mujoco10",
    "out_dir": "/kaggle/working/talp_c11_v6_mujicoco",
})
```

[Cell đã lưu](c11_data_fix_20261006/kaggle_mujicoco_cell.py).
Override chỉ đổi hai đường dẫn vận hành; giữ các setting học hiện có.
Output mới tách lần chạy này khỏi lần startup lỗi. Source v6 và bằng chứng
kiểm chứng phía dưới giữ nguyên. Chưa truy cập filesystem Kaggle để xác nhận
mount thực tế; nếu đường dẫn không tồn tại ở phiên hiện tại, report discovery
sẽ ghi `missing` tại đúng đường dẫn này. Với kernel mới, cần chạy toàn bộ v6
để định nghĩa `main` trước, hoặc sửa `data_root`/`out_dir` trong CFG trước khi dán.

1. `Add Input` dataset chứa corpus Minari10. Upload/source `.py` không chứa data.
   File đã có trong workspace: [minari_mujoco10.zip](../archives/minari_mujoco10.zip),
   khoảng2,46GiB. Dataset attach có thể chứa ZIP này hoặc cây đã giải nén.
2. Dán **toàn bộ file v6** vào cell mới và chạy. Runner tự tìm `/kaggle/input`;
   không cần truyền argv. Để `data_root=None` nếu muốn auto-discovery.
3. Nếu đã biết đường dẫn, sửa CFG trước khi chạy; cả hai dạng dưới đều được:

```python
"data_root": "/kaggle/input/ten-dataset/minari_mujoco10.zip",
# hoặc folder chứa corpus, kể cả có wrapper:
"data_root": "/kaggle/input/ten-dataset",
```

Tên `ten-dataset` phải thay bằng đường dẫn thực tế. Nếu cần xem input đang mount,
chạy một cell nhỏ:

```python
from pathlib import Path
for path in Path('/kaggle/input').iterdir():
    print(path)
```

Nếu chỉ attach vài task, full sẽ báo các task còn thiếu. Muốn một subset thì phải
khai báo chủ động `CFG['datasets']`; không gọi subset đó là full10 benchmark.
Không thay Gymnasium pin chỉ để hết cảnh báo pip: việc đó đổi môi trường nghiên
cứu và không giải quyết dữ liệu thiếu. Runtime v6 vẫn dùng1.2.3/3.2.3/3.15.1 theo
Gymnasium/MuJoCo/h5py đã audit.

## Kiểm tra đã chạy

- Regression trước sửa:6 fail,2 pass trong nhóm discovery được chọn.
- Sau sửa: **47 C11 tests pass**: thêm ZIP, wrapper, metadata ID, missing input,
  incomplete full selection, ambiguous archives, cache reuse/corruption và startup
  failure; các tests scientific/resume/notebook cũ vẫn pass.
  [Log](c11_data_fix_20261006/tests_final.log).
- Dùng ZIP Minari10 **thật**2.644.356.123bytes; SHA256
  `45c050459a8adf00100085466f34031fde4293d8454a4a76b9f3994833a80cc2`.
  Cell không `__file__`, argv có `-f kernel.json`; extract riêng Hopper-medium
  133,1MiB rồi chạy8 seeds×2 resets×6 modes =**96 technical rollout**, manifest
  `complete`. Không cần local TALP module.
- So v5 audited smoke: **toàn bộ model state và raw return/length/termination/
  truncation/edit arrays khớp bitwise**; data provenance bằng nhau. Đây là kiểm
  không đổi numerical behavior của smoke, không chứng minh convergence/efficacy
  hoặc full CUDA training. [Verification](c11_data_fix_20261006/verification.json),
  [run log](c11_data_fix_20261006/real_zip_smoke_final.log).
- Chỉ dùng lại reset8.810.000–8.810.001 đã xem; không mở final panel.
  Source v5 giữ tại [snapshot](c11_audit_20261006/talp_c11_v5_audited_source.py).

Smoke được chạy trên Windows CPU để kiểm ingestion và notebook behavior; chưa
truy cập hoặc chạy lại Kaggle của người dùng. Nếu `/kaggle/input` không có corpus,
code vẫn cần người dùng attach dữ liệu, và sẽ báo rõ thay vì chạy một benchmark
thiếu task.
