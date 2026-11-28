# Chọn 5 dataset Minari cho TALP

Ngày rà nguồn: 25/09/2026. Mục tiêu: kiểm tra can thiệp TALP trong **pure-offline RL** trên bài khó hơn InvertedPendulum, đồng thời có mốc paper gần đây. Đây là lựa chọn cho dự án này, không phải bảng xếp hạng chất lượng mọi dataset RL.

## Cơ sở chọn

- [Guided Flow Policy (GFP), bản 2026](https://arxiv.org/html/2512.03973v2) công bố kết quả pure-offline Minari cho Hopper, Walker2d và HalfCheetah, gồm hai mức chất lượng Hopper. Bảng đầy đủ ở Appendix C báo cáo FQL, GFP actor và GFP VaBC. Paper dùng 1 triệu gradient step trên Minari, 8 seed huấn luyện và 100 episode đánh giá/seed; điểm **normalized**, không phải raw return.
- [SOPE, preprint 2026](https://arxiv.org/html/2605.05863v1) đánh giá Minari MuJoCo ở mức simple/medium/expert, gồm cả Ant. Đây là **online RL với prior data**: 300.000 bước tương tác online, 10 seed; chỉ dùng để thấy độ khó và mức bão hòa, không làm baseline pure-offline cho TALP.
- Dataset card chính thức Minari xác nhận kích thước và không gian observation/action. Năm dataset dưới đây đều có môi trường `-v5` có thể `recover_environment()` để đánh giá cùng protocol của TALP.

## Năm dataset được chọn, theo thứ tự triển khai

| Ưu tiên | Dataset ID | Transition; obs/action | Vì sao chọn | Mốc GFP pure-offline (normalized) |
|---:|---|---:|---|---:|
| 1 | [`mujoco/hopper/medium-v0`](https://minari.farama.org/main/datasets/mujoco/hopper/medium-v0/) | 999.404; 11/3 | Bài locomotion có termination do ngã, action nhiều chiều; paper cho baseline trực tiếp | FQL `81,9 ± 23,9`; GFP actor `79,6 ± 14,5`; GFP VaBC `78,2 ± 24,2` |
| 2 | [`mujoco/hopper/simple-v0`](https://minari.farama.org/main/datasets/mujoco/hopper/simple-v0/) | 999.206; 11/3 | Cùng môi trường Hopper nhưng dữ liệu behavior yếu hơn; kiểm tra gate khi support/quality thay đổi | FQL `57,2 ± 5,9`; GFP actor `91,6 ± 4,3`; GFP VaBC `87,4 ± 6,6` |
| 3 | [`mujoco/walker2d/medium-v0`](https://minari.farama.org/main/datasets/mujoco/walker2d/medium-v0/) | 999.613; 17/6 | Tăng số chiều hành động, kiểm tra độ ổn định và rủi ro can thiệp | FQL `127,6 ± 3,0`; GFP actor `133,7 ± 1,1`; GFP VaBC `126,1 ± 3,5` |
| 4 | [`mujoco/halfcheetah/medium-v0`](https://minari.farama.org/main/datasets/mujoco/halfcheetah/medium-v0/) | 1.000.000; 17/6 | Kiểm tra return liên tục và chất lượng hành động trên một bài locomotion khác | FQL `100,2 ± 6,7`; GFP actor `121,3 ± 5,8`; GFP VaBC `108,6 ± 5,3` |
| 5 | [`mujoco/ant/medium-v0`](https://minari.farama.org/main/datasets/mujoco/ant/medium-v0/) | 999.116; 105/8 | Stress test observation và action lớn; phát hiện giới hạn bộ nhớ, proposal và world model | GFP không báo cáo hàng Ant; SOPE `93,6 ± 6,5` normalized sau **300.000 bước online**, không so điểm trực tiếp |

Các số GFP lấy từ [Appendix C, bảng kết quả Minari](https://arxiv.org/html/2512.03973v2). Con số SOPE lấy từ [bảng Medium Dataset](https://arxiv.org/html/2605.05863v1). GFP dùng tham chiếu D4RL để chuẩn hóa điểm Minari locomotion; TALP hiện báo cáo **raw return**. Muốn so paper cần tái lập cùng công thức chuẩn hóa và ngân sách, hoặc đánh giá code baseline trên cùng seed môi trường. Không đặt raw và normalized vào một cột xếp hạng.

`mujoco/inverteddoublependulum/medium-v0` là bài kiểm tra chuyển môi trường nhỏ, nhưng không nằm trong 5 bài chính: [Minari card](https://minari.farama.org/main/datasets/mujoco/inverteddoublependulum/medium-v0/) ghi 99.288 transition, obs/action 9/1; SOPE cho thấy nhiều phương pháp gần mức expert. Nó ít giúp phân biệt phương pháp hơn Hopper-simple và không có hàng GFP pure-offline.

## Protocol TALP đã chuẩn bị

`benchmark_suite.py` chỉ dùng dữ liệu Minari để huấn luyện. Mỗi dataset chạy `legacy`, `transport`, `closure` với seed train `7/17/27`, 10.000 optimizer step, batch 256; đánh giá `task`, `mixed`, `no_talp` trên 100 seed môi trường bắt đầu từ `2107`. Đây là **pilot chuyển môi trường**, chưa tương đương 1 triệu update/8 seed của GFP. Output nằm dưới `runs_benchmark_5/<dataset>/<method>/`; script từ chối ghi đè kết quả cũ.

Sau pilot, nên khóa một protocol paper riêng: tối thiểu 5 seed train, baseline BC/IQL/TD3+BC độc lập, cùng transition và seed eval, báo cáo raw return, SD giữa seed, chênh lệch ghép cặp `mixed−task` và `mixed−no_talp`, cùng tỷ lệ episode bị hại. Với Ant, cần đo RAM trước khi chạy full vì loader hiện ghép toàn bộ transition vào bộ nhớ; dataset 105 chiều observation có thể tốn nhiều GB. Không chọn checkpoint/ngưỡng từ tập eval cuối.

## Thao tác

Chạy từ thư mục `talp_mujoco/`:

```powershell
python code/benchmark_suite.py list
python code/benchmark_suite.py download
python code/benchmark_suite.py run --datasets hopper-medium --methods legacy transport closure --out-root logs/runs_benchmark_hopper_pilot
```

Nếu muốn kiểm tra đường chạy trước, dùng `--smoke` với một output mới; kết quả smoke chỉ xác nhận tương thích code. Dữ liệu InvertedPendulum và báo cáo ngày 24/09 được giữ trong cùng folder để đối chiếu hồi quy. Các script online `talp_online_closure/` hiện là thí nghiệm **riêng cho InvertedPendulum**, chưa được coi là baseline online cho 5 dataset này.

Đến 25/09/2026, cả 5 dataset đã được tải và chạy smoke thành công: [báo cáo kiểm tra](BENCHMARK_SMOKE_20260925.md).
