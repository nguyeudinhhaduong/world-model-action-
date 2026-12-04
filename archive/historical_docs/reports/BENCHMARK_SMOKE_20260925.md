# Kiểm tra chuyển TALP sang 5 dataset Minari

Ngày 25/09/2026. Cả 5 dataset trong [báo cáo chọn benchmark](BENCHMARK_SELECTION_20260925.md) đã tải vào `data_minari/` và đọc được. Runner dùng `closure`, seed train 7, 2.048 transition, batch 256, 10 update, 2 episode đánh giá mỗi mode từ seed môi trường 2107. Kết quả dưới đây là **raw return của smoke test**, không phải so sánh hiệu năng hay SOTA.

| Dataset | Task | Mixed TALP | No TALP | Trạng thái |
|---|---:|---:|---:|---|
| Hopper medium | 53,22 | 53,22 | 53,22 | Hoàn tất |
| Hopper simple | 55,53 | 55,53 | 55,53 | Hoàn tất |
| Walker2d medium | 22,21 | 22,21 | 22,21 | Hoàn tất |
| HalfCheetah medium | -11,21 | -11,21 | -11,21 | Hoàn tất |
| Ant medium | 1.007,91 | 1.010,83 | 1.021,61 | Hoàn tất |

Kết quả gốc: `runs_benchmark_hopper_smoke_fixed_20260925/hopper-medium/closure/report.json` và `runs_benchmark_other4_smoke_20260925/<dataset>/closure/report.json`. Mỗi output có checkpoint, JSONL huấn luyện, episode đánh giá và `suite_protocol.json` ở thư mục cấp trên. Trên Ant, cả `legacy` và `transport` cũng hoàn tất smoke trong `runs_benchmark_ant_methods_smoke_20260925/`; như vậy cả ba biến thể đã chạy được qua runner mới. Lượt Hopper ban đầu trong `runs_benchmark_hopper_smoke_20260925/` dừng ở bước đánh giá vì reward môi trường thành tensor `float64`; code đã ép `previous_reward` về `float32` và chạy lại thành công. Checkpoint InvertedPendulum lịch sử sau khi chuyển thư mục cũng đã đánh giá lại được với 2 episode.

Các số này chỉ chứng minh code dùng được trên kích thước observation/action và môi trường của cả năm bài. Để kết luận TALP có ích trên data mới, cần chạy pilot nhiều seed theo `benchmark_suite.py`, so paired `mixed - task` và `mixed - no_talp`, rồi thêm baseline độc lập với ngân sách huấn luyện phù hợp trước khi so với paper.
