# Kiểm tra RTX PRO 6000 qua Kaggle API cho Generalist Gaming Agent

Script gửi một notebook riêng tư để kiểm tra phần cứng trước khi chạy agent dự thi. Notebook gắn dữ liệu **Generalist Gaming Agent**, tắt Internet, xác nhận GPU bằng `nvidia-smi` và chạy một phép tính PyTorch trên CUDA. Kết quả được lưu vào `cuda-proof.json`. [Cuộc thi Generalist Gaming Agent](https://www.kaggle.com/competitions/generalist-gaming-agent/code)

Lượt kiểm tra ngày 11/12/2026 hoàn thành trên **NVIDIA RTX PRO 6000 Blackwell Server Edition** với 97.887 MiB VRAM, PyTorch `2.11.0+cu130` và checksum CUDA `16777216`. Lượt này chờ Kaggle cấp máy khoảng 22 phút.

## Chạy thử

1. Tham gia cuộc thi trên Kaggle bằng tài khoản bạn dùng để chạy notebook.
2. Clone repo, cài hai phiên bản client đã dùng để xác minh lượt chạy và đăng nhập bằng tài khoản Kaggle của bạn. Nếu máy đã có `KAGGLE_API_TOKEN` hoặc thông tin xác thực Kaggle, có thể dùng lại. [Tài liệu xác thực của Kaggle](https://github.com/Kaggle/kaggle-cli/blob/main/docs/README.md#authentication)

   ```sh
   git clone https://github.com/nguyeudinhhaduong/world-model-action-.git
   cd world-model-action-/kaggle/gga-rtx-pro6000
   python -m pip install kaggle==2.2.5 kagglesdk==0.1.38
   kaggle auth login
   ```

3. Chạy từ thư mục chứa `run.py`.

   ```sh
   python run.py
   ```

4. Đợi đến khi script in `Verified GPU` với tên **NVIDIA RTX PRO 6000**, checksum CUDA `16777216` và phiên bản PyTorch. Nếu ngắt theo dõi, dùng mã lượt chạy đã in để tiếp tục.

   ```sh
   python run.py --watch OWNER/NOTEBOOK/VERSION
   ```

## Kiểm tra cấu hình và log

API dùng `competition_data_sources=["generalist-gaming-agent"]`, `machine_shape="NvidiaRtxPro6000"` và `enable_internet=False`. Chế độ **Save & Run All** chạy notebook với giới hạn 5 phút sau khi được cấp máy. Script chỉ tạo phiên bản notebook trên tài khoản Kaggle của bạn. [Tuỳ chọn GPU trong Kaggle CLI](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md#kaggle-kernels-push)

Nếu trạng thái là `Queued`, Kaggle đang chờ máy. Nếu log ghi `Tesla T4` hoặc thiếu `cuda-proof.json`, mở link Logs script đã in và kiểm tra nguồn cuộc thi, trạng thái Internet cùng loại GPU thực tế. Hạn mức GPU chung và tên GPU trong cấu hình chỉ mô tả điều kiện và yêu cầu cấp máy.

Nếu cần hủy lượt đang chờ, mở notebook trên Kaggle và chọn **Active Events → Cancel** đúng phiên bản. Chờ Kaggle xác nhận hủy trước khi tạo lượt mới. [Theo dõi phiên bản notebook trên Kaggle](https://www.kaggle.com/docs/notebooks#notebook-versions-and-containers)
