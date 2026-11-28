# Chạy TALP-10 PRO v2.2

Đọc [research review](TALP10_PRO_PAPER_REVIEW_20261005.md) trước khi dùng score cho manuscript. Runner legacy đã được nén trong [archive](../archives/legacy_talp_before_pro_cleanup_20261005.zip). PRO v2.2 tách core và đọc/chuẩn hóa theo khối để giảm RAM. Checkpoint v1 không load được vào PRO; kết quả v2.1 cần source/package v2.1 vì protocol hash thay đổi sau refactor.

## Đầu vào và đầu ra

- Đặt ba file `talp10_pro.py`, `talp10_protocol.py`, `talp10_core.py` cạnh nhau. Core cung cấp MLP/sampler/statistics; không tự train hoặc cài pip.
- `--data-root` trỏ vào cây có `mujoco/<env>/<quality>-v0/data/{main_data.hdf5,metadata.json}`. HDF5 chỉ đọc, không đổi dữ liệu nguồn. Không cần tạo lại ZIP dữ liệu 10 tập hiện có.
- Dependency stack đã kiểm tra: Python 3.12.9, torch 2.7.1, numpy 2.5.3, h5py 3.15.1, gymnasium 1.2.3, mujoco 3.2.3. Không pin torch wheel CPU cho Kaggle GPU; chọn môi trường phù hợp rồi freeze tại môi trường đó.
- Mỗi dataset train ghi `.pt`, `*_validation.json`, split manifest và hash. `test` ghi `*_test.json`; từ chối ghi đè. Không resume optimizer giữa phase hoặc job; checkpoint hoàn chỉnh có thể dùng đánh giá. Runner không giới hạn 12h tự động như v1; nên chọn dataset subset phù hợp một phiên, đo thời gian thực trên GPU trước khi lên lịch.

## Kaggle

Gói source hiện hành: [talp10_pro_v22_source_20261005.zip](../archives/talp10_pro_v22_source_20261005.zip). Gói này không chứa corpus/checkpoint. Gói v2.1 trước đó được giữ để tái lập lịch sử. Sau khi giải nén vào `/kaggle/working/talp10_pro_source`, chạy bằng shell cell thay vì dán file chứa CLI trực tiếp vào cell:

```python
!python /kaggle/working/talp10_pro_source/code/talp10_pro.py train --smoke --data-root /kaggle/input/YOUR-DATASET/minari_mujoco10 --out /kaggle/working/pro_smoke
```

Thay đường dẫn `YOUR-DATASET/minari_mujoco10` bằng thư mục thực tế. `--device` mặc định dùng CUDA nếu có. Nếu thiếu simulator dependencies, cài theo `requirements-talp-mujoco.txt`; script không tự cài hoặc download corpus.

Mặc định full config 10 tập × 8 seed rất lớn. Pilot CPU đã đo không cho phép suy ra GPU full-run duration. Tạo JSON chỉ có `datasets` subset và các override cần thiết; các trường còn lại lấy DEFAULT. Giữ cùng config khi freeze/train/test.

Pilot bốn môi trường dùng `pro_configs/pilot_four_3seed.json`: Hopper/Walker2d/HalfCheetah/Ant-medium; seeds 501/502/503; 20 episodes/seed. `max_episodes=128` chọn tối đa 128 episode hoàn chỉnh từ các group của split gốc bằng hash độc lập reward, sau đó chỉ fit chuẩn hóa trên train được chọn. Đây là pilot trên subset. Muốn dùng đầy đủ corpus đặt `max_episodes=null` (mặc định của full config). `--smoke` giữ explicit dataset/seed lists nhưng giảm xuống 4 update/phase và 2 evaluation episodes.

## Các đối chứng có sẵn

`pro_configs/confirmatory.json` là cấu hình đề xuất chưa khóa để nộp. Các JSON ablation override đầy đủ DEFAULT, **không kế thừa pilot_cpu.json**:

| Config | Thay đổi |
|---|---|
| `ablate_behavior_mc.json` | Value continuation từ behavior MC |
| `ablate_gamma99.json` | Gamma .99 với task FQE |
| `ablate_state_only_proposal.json` | Proposal không nhận thời gian |
| `ablate_unweighted_termination.json` | Unweighted BCE, logit correction bằng 0 |

Để chạy ablation nhỏ, ghép cả override pilot và ablation thành **một JSON** trước chạy. Không so hai file nếu budget/network/split khác.

`random_p10`, `wvta_p10`, `planq_p10`, `plan_p10` dùng cùng sparse opportunity schedule. `guard_p10` có thể sửa ít hơn; `guard_all` được xét mọi bước nhưng còn prefix cap. Luôn xem actual edit rate; không gọi chúng là coverage-matched chỉ vì tên p10.

## Confirmation

Freeze lưu SHA256 source/config/data/metadata và versions của torch/numpy/h5py/gymnasium/mujoco. Nếu đổi package/code/data/config, phải tạo protocol mới; không trộn results. Freeze không che file test hay ngăn con người tự đọc test, nên log provenance không thay thế study discipline.

Không tune trên `*_test.json`. Nếu dùng kết quả test để redesign, đánh dấu vòng đó exploratory và dùng confirmation panel mới. Muốn báo uncertainty cho cả reset panel và training seed cần bổ sung crossed bootstrap; hiện CI theo training seed với reset panel cố định.
