# Experiments (`experiments/`)

Không gian sạch dành riêng cho các cấu hình và kế hoạch thí nghiệm **mới** của CAR-RL.

> [!NOTE]
> Toàn bộ dữ liệu lịch sử cũ (runs v6, calibration pilot, CPU logs, audits) đã được lưu trữ tách biệt tại [../archive/README.md](../archive/README.md).

## Quy ước tổ chức

- `experiments/configs/`: Lưu các file JSON cấu hình chuẩn cho các lần chạy mới (commit vào Git để tái lập).
- Mọi kết quả sinh ra khi chạy local (`*.json`, `*.pt`, ảnh biểu đồ tạm) ghi vào [../outputs/](../outputs/) (đã được `.gitignore` bỏ qua).
- Trước mỗi vòng pilot/diagnostic mới, luôn cập nhật preregistration trong [../docs/prereg/](../docs/prereg/) và đăng ký block reset vào [../docs/EXPERIMENT_LEDGER.md](../docs/EXPERIMENT_LEDGER.md).
