# Hopper medium: pilot TALP và hướng nghiên cứu paper

Ngày 25/09/2026. Trạng thái: kết quả **pilot**, chưa phải so sánh SOTA hay bằng chứng novelty.

## Thiết lập và dữ liệu gốc

- Dataset: [`mujoco/hopper/medium-v0`](https://minari.farama.org/main/datasets/mujoco/hopper/medium-v0/), 999.404 transition, 1.327 episode, obs/action 11/3. Huấn luyện chỉ đọc Minari; MuJoCo chỉ dùng khi đánh giá checkpoint cố định.
- Closure: 3 seed huấn luyện `7/17/27`, toàn bộ transition, batch 256, 2.000 update, split validation theo episode 10%. Mỗi checkpoint đánh giá 30 episode ghép cặp với seed môi trường `2107–2136`. Kết quả gốc: [`runs_hopper_closure_pilot_20260925/hopper-medium/closure/report.json`](../logs/runs_hopper_closure_pilot_20260925/hopper-medium/closure/report.json).
- Return episode trong chính dataset: mean 2.817,79, median 3.567,08, p10 1.707,40, p90 3.654,11 (đọc trực tiếp trường `rewards` của HDF5). Đây là phân phối behavior đã ghi, không phải baseline policy tái huấn luyện.

## Kết quả pilot 2.000 update

Đơn vị là **raw episodic return**, không phải normalized score. `Task` là policy nền trong cùng checkpoint; `no_talp` tắt dịch latent nhưng vẫn dùng proposal và gate.

| Seed train | Task | No TALP | Closure mixed | Mixed − task | Mixed − no TALP |
|---:|---:|---:|---:|---:|---:|
| 7 | 199,99 | 547,72 | 560,82 | +360,83 | +13,10 |
| 17 | 2.206,51 | 363,88 | 320,72 | −1.885,79 | −43,15 |
| 27 | 1.394,57 | 1.265,63 | 552,30 | −842,26 | −713,33 |
| **Mean ± SD giữa seed** | **1.267,02 ± 1.009,32** | **725,74 ± 476,51** | **477,95 ± 136,23** | **−789,08** | **−247,79** |

Seed 17 và 27: `mixed` thấp hơn `task` ở **30/30 episode** mỗi seed. Seed 7 tăng ở 30/30 episode. Không được lấy mean episode làm đơn vị độc lập cho kết luận phương pháp; chỉ có ba seed train ở đây.

**Chẩn đoán chính:** gate Closure có `gate_acceptance` validation xấp xỉ 1,000 ở cả ba seed cuối training. `mixed`, `fixed` và `endpoint` cho cùng return, nghĩa là bộ chọn prefix hiện không lọc được đề xuất khi mô hình học đủ để chấm proposal dương. Factual fit trên validation có reward MAE khoảng 0,04 và TD MAE khoảng 0,17–0,20, nhưng không đo đúng ranking phản thực của hành động chưa ghi. Từ số liệu này không thể suy ra world model hoặc critic đáng tin khi can thiệp.

Audit chỉ dùng 3.000 observation validation và 32 trạng thái train gần nhất: khoảng cách tới hành động đã ghi gần nhất của factual khoảng 0,133–0,136; `task` khoảng 0,215–0,228; `mixed` khoảng 0,231–0,244. Các seed tốt/xấu có chỉ số tương tự nhau. Một ngưỡng nearest-neighbor support đơn lẻ không có tín hiệu phân biệt đáng tin trên pilot này. Kết quả gốc: `support_seed7.json`, `support_seed17.json`, `support_seed27.json` trong thư mục pilot; đây chỉ là proxy hỗ trợ, không phải ước lượng tác động của hành động.

## Sửa bảo thủ đã thử

[`talp_saturation_guard.py`](../archives/legacy_talp_before_pro_cleanup_20261005.zip) đọc acceptance trên tập validation theo episode. Nếu acceptance ≥ 0,9, nó chọn đúng policy `task` cho toàn checkpoint; ngược lại chọn `mixed`. Nó không dùng reward mô phỏng để ra quyết định. Ngưỡng 0,9 được đặt **sau khi đã xem pilot**, nên đây là kiểm tra phát triển, không phải phép thử xác nhận độc lập.

Đánh giá lại ba checkpoint trên 30 seed môi trường mới `3107–3136`: mean `task=1.294,47`, `mixed=484,26`, `guarded=1.294,47`. Cả ba checkpoint bị guard từ chối vì validation acceptance ≥ 0,9999. Kết quả gốc: [`runs_hopper_saturation_guard_eval_20260925/report.json`](../logs/runs_hopper_saturation_guard_eval_20260925/report.json). Guard loại bỏ mức giảm do can thiệp trên tập này bằng cách **không can thiệp**; nó cũng bỏ lợi ích của seed 7, và không phải thuật toán mới đủ để viết paper.

## Định vị so với paper

Theo [GFP, Appendix C và protocol Minari](https://arxiv.org/html/2512.03973v2), Hopper medium có FQL `81,9 ± 23,9`, GFP actor `79,6 ± 14,5` normalized; paper chạy **1 triệu update, batch 1.024, 8 seed train, 100 episode/seed**. Paper dùng mốc D4RL do Minari chưa có reference score locomotion. Theo [mốc D4RL chính thức](https://github.com/Farama-Foundation/D4RL/blob/master/d4rl/infos.py), Hopper min/max là `−20,272305 / 3.234,3`; nếu áp cùng công thức, mean pilot mixed tương ứng khoảng **15,31 normalized**. Đây chỉ là phép đổi thang: ngân sách 2.000 so với 1 triệu update, batch 256 so với 1.024 và protocol khác nhau. Kết quả hiện chưa cạnh tranh với mốc paper, nhưng không thể quy toàn bộ chênh lệch cho phương pháp khi ngân sách còn rất khác.

Các công trình gần nhất với ý tưởng can thiệp có chọn lọc:

| Công trình | Phần đã có | Điều TALP cần chứng minh khác biệt |
|---|---|---|
| [SPIBB, ICML 2019](https://proceedings.mlr.press/v97/laroche19a.html) | Trở về baseline khi dữ liệu không đủ tin cậy | Lợi ích của kiểm định *một hành động dọc đường can thiệp*, sau khi kiểm soát fallback |
| [STR, ICML 2023](https://proceedings.mlr.press/v202/mao23c.html) | Tối ưu trong support hành vi | Hơn một ràng buộc support đơn lẻ, tại cùng mức coverage |
| [MOBILE, ICML 2023](https://proceedings.mlr.press/v202/sun23q.html) | Model–Bellman inconsistency qua ensemble dynamics | Kiểm định chênh lệch **proposal so với task** và lỗi mô hình độc lập |
| [DPRL, AISTATS 2025](https://proceedings.mlr.press/v258/sharma25a.html) | Chọn decision point có đủ dữ liệu để cải thiện | Chọn **hành động và độ dài prefix** ngay trong một decision point |
| [SSAR, ICML 2025](https://proceedings.mlr.press/v267/luo25p.html) và [ACTIVE, ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/c06f788963f0ce069f5b2dbf83fe7822-Abstract-Conference.html) | Điều chỉnh mức tin Bellman/imitate theo state hoặc ensemble | Chứng minh phần kiểm định action-path thêm thông tin vượt adaptive regularization |
| [Counterfactually Safe RL, preprint 2026](https://arxiv.org/abs/2605.25114) | Đo và kiểm soát harm so với baseline | Không tuyên bố đã giải bài toán harm phản thực từ dữ liệu factual |

### Giả thuyết đóng góp có thể kiểm định

**Episode-cross-fitted action-path falsification:** tách episode để học proposal, critic/world model kiểm tra độc lập và tập calibration. Với mỗi điểm `a(β)=a_task+β(a_proposal−a_task)`, chỉ nhận prefix khi (1) hành động nằm trong vùng hỗ trợ đã định trước, (2) cận dưới thực nghiệm của chênh Q trên các critic *không dùng cùng mẫu để học proposal* dương, (3) backup từ các world model độc lập không bác bỏ thứ hạng ấy sau khi trừ sai số factual đo trên calibration. Không đủ bằng chứng thì trả **đúng** hành động task. Mục tiêu paper là cải thiện **return và lower-tail harm ở cùng tỷ lệ can thiệp**, không phải chỉ tăng mean return bằng cách can thiệp nhiều hơn.

Đây là **đề xuất chưa triển khai**. Factual residual trên dữ liệu đã ghi chỉ giúp bác bỏ mô hình kém trong vùng hỗ trợ; nó không tạo nhãn phản thực hay chứng nhận an toàn cho hành động ngoài support. [Foster và cộng sự, COLT 2022](https://proceedings.mlr.press/v178/foster22a.html) chỉ ra các giới hạn nền tảng của offline RL khi giả định phủ dữ liệu/biểu diễn yếu. Vì thế không dùng từ “safe policy improvement” hoặc “novel method” cho bản Closure hiện tại.

## Điều kiện đủ để tiến tới bản thảo

1. Huấn luyện task policy mạnh hơn và báo cáo baseline BC độc lập; sau đó so IQL, TD3+BC, ReBRAC/FQL/GFP với protocol tương thích. Chạy đủ ngân sách trên GPU; máy hiện tại chỉ có PyTorch CPU.
2. Khóa train/calibration/test theo episode, ngưỡng và checkpoint trước đánh giá cuối. Ít nhất 5 seed train, 100 episode/seed, nhiều dataset trong 5 bài đã chọn.
3. So gate mới với Closure, `no_talp`, fixed, chỉ critic, chỉ world model, chỉ support, và cross-fitting bị tắt. Báo cáo risk–coverage curve ở các mức can thiệp khóa trước, `mixed−task`, `mixed−no_talp`, tỷ lệ episode thua và worst-decile paired delta.
4. Giả thuyết thất bại nếu gate mới lại bão hòa, nếu chỉ bằng cách tắt mọi can thiệp mới tránh harm, hoặc nếu lợi ích biến mất sau khi ghép ngân sách và baseline mạnh. Khi đó hướng paper nên chuyển sang phân tích **failure mode của kiểm định Bellman chung dữ liệu** thay vì tuyên bố thuật toán thắng benchmark.

## Mở rộng ngân sách 10.000 update

Để kiểm tra giả thuyết huấn luyện quá ngắn, đã chạy lại **seed 17 từ đầu** với 10.000 update, cùng dataset và batch 256, rồi đánh giá trên 30 episode `3107–3136`. Kết quả gốc: [`runs_hopper_closure_10k_seed17_20260925/hopper-medium/closure/report.json`](../logs/runs_hopper_closure_10k_seed17_20260925/hopper-medium/closure/report.json).

| Seed 17, 10.000 update | Raw return |
|---|---:|
| Task | 1.065,13 |
| No TALP | 703,99 |
| Closure mixed | 700,89 |
| Fixed | 694,66 |
| Mixed − task | **−364,24; thua 30/30 episode** |

Validation gate acceptance còn **0,929**; ngưỡng guard 0,9 cũng sẽ chọn `task` cho checkpoint này. Mean mixed đổi thang D4RL khoảng 22,16 normalized. Trên **cùng** seed môi trường `3107–3136`, checkpoint 2.000 update seed 17 trong phép thử guard có `task=2.317,66`, `mixed=325,68`; checkpoint 10.000 update có `task=1.065,13`, `mixed=700,89`. Mixed tăng nhưng task giảm; cả hai checkpoint đều thua task ở 30/30 episode ghép cặp. Tăng ngân sách lên 10.000 update **không đủ** sửa phản ví dụ. Lượt 10.000 chỉ có **một** seed train nên không thay thế pilot ba seed.
