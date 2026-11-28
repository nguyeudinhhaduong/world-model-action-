# TALP hai nhánh: ngân sách sai số world model quan sát được

Ngày 25/09/2026. Đây là **giả thuyết nghiên cứu và pilot CPU**, chưa chứng minh tính mới, cải thiện benchmark hay an toàn. Kiến trúc [`task` + `worldview` + world model](../archives/legacy_talp_before_pro_cleanup_20261005.zip) vẫn giữ nguyên. MuJoCo chỉ chấm policy đã khóa; không có gradient update hoặc thu thập dữ liệu cho huấn luyện lúc eval.

## Khoảng trống sau khi rà paper

- [TATU (2023)](https://arxiv.org/abs/2304.04660) đã tích lũy bất định để cắt **trajectory tưởng tượng** trong model-based offline RL. Do đó “ngân sách bất định tích lũy” riêng lẻ **không mới**.
- [MOBILE (ICML 2023)](https://proceedings.mlr.press/v202/sun23q.html) đã dùng bất nhất model–Bellman; không thể nhận critic/world disagreement là ý tưởng mới.
- [Inference-Time Policy Optimization with Differentiable World Models (2026)](https://arxiv.org/abs/2603.22430) đã dùng world model lúc suy luận cho offline RL. Dùng world model ở test time tự nó **không mới**.
- [GFP (ICLR 2026)](https://arxiv.org/html/2512.03973v2) là mốc điểm Minari trực tiếp cho bốn trong năm ID; protocol paper 1 triệu update, 8 seed, 100 episode/seed. Không thể xếp hạng pilot này với GFP.

**Giả thuyết hẹp cần thử:** TALP đo sai số world model của **transition thật vừa thực thi**, dùng nó để kiểm soát tổng mức chỉnh sửa action của nhánh worldview trong các quyết định tiếp theo. Điều khác với TATU là tín hiệu thực nghiệm sau hành động thật và can thiệp trên một policy hai nhánh đã huấn luyện, thay vì cắt imagined rollout để tạo dữ liệu. Đây là suy luận từ các nguồn đã rà, **không phải bằng chứng chưa ai công bố cùng cơ chế**; cần rà thêm trước khi nộp paper.

## Cơ chế đã code

[`talp_realized_error_budget.py`](../archives/legacy_talp_before_pro_cleanup_20261005.zip) nạp checkpoint Closure đã khóa. Trên episode validation chưa dùng để train checkpoint, tính q90 của lỗi latent dự đoán và reward dự đoán từ **action factual**. Hai lỗi chuẩn hóa tạo innovation `e_t`; q90 của điểm kết hợp được đặt bằng 1. Ngưỡng này chỉ nói 10% transition validation factual có lỗi lớn hơn, **không là calibration phản thực**.

Ở bước `t`, TALP tạo `a_task`, `a_worldview`, `beta_raw`; ngân sách từ các bước trước cho `beta_t = beta_raw exp(−λ D_t)` (nhỏ hơn 1% `beta_max` thì trả đúng action task). Sau khi môi trường trả `s_{t+1}, r_t`, cập nhật `D_{t+1} = ρ D_t + (beta_t/beta_max) max(e_t−1, 0)`. Khởi tạo lại `D=0` mỗi episode. Không dùng quan sát hoặc reward của bước tương lai để chọn action hiện tại. Pilot cố định `λ=2`, `ρ=0,95` trước dải reset eval.

Đối chứng cùng checkpoint: `task`, Closure `mixed`, `half_mix` (`0,5 beta_raw`), `unweighted_budget` (lỗi quan sát được tích lũy không nhân mức can thiệp). Đối chứng `half_mix` là phép thử quan trọng: nếu nó tương đương hoặc tốt hơn, không thể gán lợi ích cho bộ nhớ sai số world model. Verifier tách episode trong [`talp_heldout_path_verifier.py`](../archives/legacy_talp_before_pro_cleanup_20261005.zip) còn có tùy chọn `--realized-budget`, thêm `verified_half` và `verified_budget` sau khi đề xuất đã được lọc trước. Các ablation mới chỉ hoạt động khi bật cờ này; kết quả cũ của script giữ nguyên.

## Kết quả pilot đóng băng checkpoint

Nguồn [Hopper-medium 3 seed](../logs/runs_realized_budget_hopper_medium_3seed_20260925.json): checkpoint Closure 2.000 update, train seed 7/17/27, 15 episode/seed, reset `92007–92021`, hiệu chuẩn 4.096 factual validation transition. Bảng là raw return mean ± SD **giữa train seed**.

| Policy | Hopper-medium raw | Seed thắng `task` |
|---|---:|---:|
| TALP `task` | 1.334,98 ± 1.106,33 | — |
| Closure `mixed` | 502,33 ± 139,43 | 1/3 |
| `half_mix` | 1.125,69 ± 319,45 | 1/3 |
| `realized_budget` | 749,51 ± 44,86 | 1/3 |
| `unweighted_budget` | 778,42 ± 35,95 | 1/3 |

Trong chính ba seed, `realized_budget` đạt `797,00 / 707,86 / 743,66` raw; `task` đạt `198,24 / 2.408,16 / 1.398,54`. Nó giảm hại so với `mixed` nhưng **thua `task` ở 2/3 seed** và mean thấp hơn `half_mix`. SD nhỏ hơn ở đây không chứng minh ổn định tốt hơn vì mean giảm nhiều và chỉ có ba seed.

[Hopper-simple seed 7](../logs/runs_realized_budget_hopper_simple_seed7_20260925.json), cùng 15 reset `92007–92021`, raw: `task=421,68`, `mixed=322,96`, `half_mix=374,01`, `realized_budget=356,47`, `unweighted_budget=360,30`. Cả hai ngân sách vẫn thua `task` và `half_mix`.

Theo [mốc D4RL chính thức](https://github.com/Farama-Foundation/D4RL/blob/master/d4rl/infos.py), đổi đơn vị Hopper cho `realized_budget` được khoảng **23,65 normalized** trên medium và **11,58** trên simple. [GFP Appendix C](https://arxiv.org/html/2512.03973v2) báo GFP actor lần lượt **79,6 ± 14,5** và **91,6 ± 4,3**. Khoảng cách điểm là lớn, nhưng đây **không phải phép so cùng setting**: checkpoint TALP chỉ 2.000 update, 3/1 train seed và 15 episode/seed, so với 1 triệu update, 8 seed và 100 episode/seed của GFP.

Ba episode smoke trước dải eval chính nằm ở [JSON smoke](../logs/runs_realized_budget_smoke_20260925.json). Tôi đã kiểm tra `task` và `mixed` của code mới cho **return từng episode trùng chính xác** hàm eval TALP gốc trên ba reset đó; vì vậy cải thiện/suy giảm ở các mode mới không do thay đổi cách chạy policy gốc.

### Verifier tách episode + ngân sách sai số

[`runs_verifier_realized_budget_hopper_medium_seed17_20260925.json`](../logs/runs_verifier_realized_budget_hopper_medium_seed17_20260925.json) dùng chính Closure checkpoint seed 17, verifier fit 1.000 update trên 66 episode chưa dùng để train TALP, calibration trên 67 episode khác, 15 reset mới `93007–93021`. `verified` kiểm tra value ensemble và behavior support **trước** hành động; `verified_half` giảm nửa beta đã chọn; `verified_budget` dùng thêm sai số world model TALP quan sát được sau hành động để ảnh hưởng bước kế tiếp. Không dùng reward eval để chọn ngưỡng.

| Policy | Raw return | Coverage rollout | Paired delta với `task` |
|---|---:|---:|---:|
| `task` | 2.008,27 | 0% | — |
| Closure `mixed` | 329,41 | 100% | −1.678,86 |
| `verified` | **2.339,41** | 18,29% | +331,14 |
| `verified_half` | 2.304,92 | 16,50% | +296,65 |
| `verified_budget` | 1.874,92 | 16,57% | −133,35 |

Đây là **một checkpoint** và 15 episode: verifier gốc có tín hiệu, còn thành phần ngân sách mới làm **giảm 464,48 raw** so với `verified`. Coverage của `verified_half` và `verified_budget` gần nhau nhưng chưa khớp chính xác theo state/action; kết quả không chứng minh nhân quả. Tín hiệu `verified` cũng chưa được xác nhận ở các seed và dataset khác; pilot cũ cho thấy verifier có thể gây hại trên Hopper-simple.

## Quyết định hiện tại

**Ngân sách sai số bị bác bỏ như ứng viên method paper ở dạng hiện tại:** bản đơn lẻ chưa thắng task và kém phép giảm beta cố định trên Hopper-medium/simple; bản kết hợp còn kém verifier gốc trên seed 17. Không dùng con số này làm claim SOTA hoặc novelty. Vấn đề có thể là world model chỉ đo hậu quả sau khi action xấu đã thực thi, còn lỗi factual cao cả dưới task policy; đây là cách giải thích, chưa phải kết luận nhân quả. Nếu tiếp tục, cần một tín hiệu **trước hành động** độc lập với proposal và đánh giá đối chứng tại cùng coverage. Chỉ khi phần mới thắng trên 5 dataset × 3 seed trong vòng sàng lọc mới nên mở rộng sang protocol 8 seed/1 triệu update/100 episode và baseline FQL/GFP để so paper.
