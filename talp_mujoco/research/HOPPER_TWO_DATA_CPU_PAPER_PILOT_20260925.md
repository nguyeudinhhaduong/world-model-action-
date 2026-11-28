# Hai tập Hopper: đối chiếu GFP và phép thử cải tiến TALP trên CPU

Ngày 25/09/2026. Tập: `mujoco/hopper/medium-v0`, `mujoco/hopper/simple-v0` của Minari. **Kết luận hiện tại: baseline BC độc lập rất mạnh; Closure gốc giảm điểm ở cả hai tập; verifier mới có tín hiệu trên medium nhưng làm hại simple. Chưa có phương pháp TALP vừa thắng baseline mạnh trên hai tập vừa được chứng minh novelty.** Các rollout MuJoCo chỉ dùng để đánh giá sau khi train/calibrate; không đưa transition mới vào train.

## Protocol và giới hạn so sánh

| Thành phần | [GFP/FQL, ICLR 2026](https://arxiv.org/html/2512.03973v2) | Lượt đã chạy ở đây |
|---|---|---|
| Dataset | Cùng ID Minari Hopper medium/simple | Cùng ID, khoảng 1 triệu transition/tập, môi trường `recover_environment(eval_env=True)` |
| Batch | 1.024 | 1.024 |
| Update | 1 triệu | Closure **2.000**; BC **5.000**; verifier thêm **1.000** trên holdout |
| Seed train | 8, tách seed tuning | Closure **1** cho mỗi tập; BC **8** (`7,17,27,8,9,10,11,12`); verifier **1** cho mỗi tập |
| Episode đánh giá | 100/seed, checkpoint cuối | Closure 30/seed; BC **100/seed**; verifier 30/seed |
| Dữ liệu train | Minari offline | Policy TALP/BC train trên 90% episode; 10% giữ lại. Verifier học 1/2 holdout, đặt ngưỡng trên 1/2 còn lại. Do đó số transition policy train ít hơn GFP. |
| Điểm | Normalized theo mốc D4RL | Raw và normalized dùng cùng mốc [D4RL Hopper](https://github.com/Farama-Foundation/D4RL/blob/master/d4rl/infos.py): random `−20,272305`, expert `3.234,3`. |

Môi trường chạy: Minari `0.5.3`, Gymnasium `1.2.3`, MuJoCo `3.2.3`, PyTorch `2.7.1+cpu`, `cuda=False`, 2 CPU thread cho mỗi lượt. Closure batch 1.024 tốn **281,7 giây / 2.000 update** medium và **288,7 giây** simple. Ngoại suy tuyến tính: 1 triệu update × 8 seed × 2 tập khoảng **626 giờ (26 ngày) CPU**, chưa tính đánh giá. Đây là lý do lượt này mới khớp dataset và batch, **chưa khớp toàn bộ ngân sách GFP**. Lệnh full, khi có GPU và ngân sách chạy, ở cuối báo cáo.

## 1. Closure gốc ở batch của paper

Checkpoint seed 7, 2.000 update, 30 episode ghép cặp từ seed môi trường `5107`. Đơn vị: raw episode return. Mỗi tập dùng toàn bộ dataset khi load, với 10% episode dành cho validation.

| Tập | `task` cùng checkpoint | `mixed` Closure | `mixed−task` | Acceptance validation |
|---|---:|---:|---:|---:|
| Hopper medium | 537,71 | 425,47 | −112,24; thua 30/30 episode | ~1,000 |
| Hopper simple | 419,62 | 318,20 | −101,41; thua 30/30 episode | ~1,000 |

[`report.json` medium](../logs/runs_hopper_pair_batch1024_seed7_20260925/hopper-medium/closure/report.json) và [`report.json` simple](../logs/runs_hopper_pair_batch1024_seed7_20260925/hopper-simple/closure/report.json) chứa return từng episode và các mode `no_talp/fixed/endpoint`. `mixed=fixed=endpoint` ở cả hai tập: gate đã bão hòa. Tăng batch theo paper **không** sửa failure mode ở 2.000 update.

## 2. Baseline BC độc lập: 8 seed × 100 episode

[`offline_bc_baseline.py`](../archives/legacy_talp_before_pro_cleanup_20261005.zip) học policy **state-only**, tách khỏi encoder/critic/world của TALP, 5.000 update, batch 1.024 trên 90% episode. Cả 8 checkpoint dùng cùng 100 seed môi trường `10107–10206`; [`bc_re_evaluate.py`](../archives/legacy_talp_before_pro_cleanup_20261005.zip) chấm lại ba checkpoint đầu. `±` dưới đây là **SD giữa 8 seed train**, không phải 800 episode độc lập.

| Tập | BC raw mean ± SD | BC normalized mean ± SD | FQL paper | GFP actor paper |
|---|---:|---:|---:|---:|
| Hopper medium | **3.195,74 ± 699,88** | **98,82 ± 21,50** | 81,9 ± 23,9 | 79,6 ± 14,5 |
| Hopper simple | **3.157,18 ± 96,47** | **97,63 ± 2,96** | 57,2 ± 5,9 | 91,6 ± 4,3 |

Số FQL/GFP trích [bảng Minari Appendix C](https://arxiv.org/html/2512.03973v2). Kết quả gốc và từng seed: [`BC medium`](../logs/runs_bc_hopper_medium_8seed_100ep_20260925.json), [`BC simple`](../logs/runs_bc_hopper_simple_8seed_100ep_20260925.json). BC dùng **ít update hơn và ít episode train hơn** paper; cùng ID/batch/số seed/số episode và thang điểm nhưng chưa là tái lập protocol đầy đủ. Đây là baseline kiểm tra bắt buộc cho TALP, **không phải novelty**: BC là thuật toán cũ.

Medium có seed 11 = `2.850,33` và seed 12 = `1.567,22` raw dù sáu seed còn lại khoảng `3.468–3.585`; do vậy không lấy riêng seed tốt để công bố. Simple có seed 8 = `2.919,43`, còn bảy seed khác khoảng `3.171–3.199`. Validation action RMSE BC khoảng `0,23–0,26`, thấp hơn `task` head TALP khoảng `0,31–0,32` tại 2.000 update. Điều này gợi ý nhiễu từ representation/loss chung và khác ngân sách, nhưng cần ablation để quy nguyên nhân.

## 3. Verifier tách episode: kết quả có đối chứng

[`talp_heldout_path_verifier.py`](../archives/legacy_talp_before_pro_cleanup_20261005.zip) là **prototype**, không phải CAPV cross-fitting đầy đủ. Nó dùng proposal từ Closure đã khóa; ba value net bootstrap, một behavior net và (ở biến thể thứ hai) ba world net học trên các episode TALP/BC chưa train. Calibration chỉ dùng episode offline tách biệt để đặt ngưỡng score và support; mặc định nhắm 20% acceptance cho cạnh đầu action path. Return đánh giá không dùng chọn ngưỡng. World backup là heuristic, không là chứng chỉ an toàn phản thực.

| Tập / checkpoint seed 7 | Eval reset | Base BC | Verifier value + support | Coverage rollout | Verifier + world backup | Coverage rollout |
|---|---:|---:|---:|---:|---:|---:|
| Hopper medium | `5107–5136` / `12107–12136` | 3.483,05 / 3.519,19 | **3.524,83** (`+41,78`) | 33,93% | **3.565,55** (`+46,36`) | 36,06% |
| Hopper simple | `5107–5136` / `12107–12136` | 3.192,74 / 3.191,82 | **2.838,35** (`−354,39`) | 23,12% | **2.549,13** (`−642,68`) | 19,10% |

Các số trong cùng cột biến thể ghép cặp với BC trên **cùng reset seed**; không so hai cột khác seed như một phép thử ghép cặp. Kết quả: [`medium value`](../logs/runs_verifier_bc_hopper_medium_seed7_20260925.json), [`simple value`](../logs/runs_verifier_bc_hopper_simple_seed7_20260925.json), [`medium world`](../logs/runs_verifier_world_hopper_medium_seed7_20260925.json), [`simple world`](../logs/runs_verifier_world_hopper_simple_seed7_20260925.json). World check không bác bỏ được đủ đề xuất xấu trên simple. Ở checkpoint TALP seed 17/27 cũ (batch 256), verifier giảm mức hại so với `mixed` nhưng vẫn kém `task`; báo cáo: [`seed 17`](../logs/runs_verifier_hopper_medium_seed17_20260925.json), [`seed 27`](../logs/runs_verifier_hopper_medium_seed27_20260925.json).

## Quyết định nghiên cứu

**Chưa đạt điều kiện “SOTA và novelty” cho một method paper.** BC độc lập có mean cao hơn các hàng GFP đã rà trên đúng hai tập, nhưng nó là baseline có sẵn. TALP Closure thấp hơn cả `task`; verifier mới chỉ tăng điểm trên medium một seed, đồng thời gây hại lớn trên simple. [MOBILE](https://proceedings.mlr.press/v202/sun23q.html) đã có model–Bellman inconsistency; [DPRL](https://proceedings.mlr.press/v258/sharma25a.html) đã có chọn điểm can thiệp. Ghép một gate và checker chưa đủ là đóng góp mới nếu không chứng minh lợi ích riêng qua ablation và nhiều seed.

Hướng cần thử tiếp, nhưng **chưa xác nhận**, là dùng BC mạnh làm nền, học bộ kiểm định lợi ích *base-relative* có độ tin cậy được hiệu chuẩn theo vùng dữ liệu và đánh giá ở **cùng tỷ lệ can thiệp thực tế**. Phải chứng minh nó hơn value-only, world-only, support-only, random veto và fallback, trên ít nhất hai tập trước khi mở rộng. Không tiếp tục chọn ngưỡng bằng các reset seed đã xem trong báo cáo này. Nếu không có tín hiệu ở simple với reset seed mới và nhiều seed train, dừng claim cải thiện thuật toán; giữ đây như kết quả âm về tự xác nhận của offline action gate.

## Lệnh tái lập

Các script chạy từ `talp_mujoco/`. Kết quả mỗi lệnh cần output path **chưa tồn tại**.

```powershell
# Paper-sized TALP protocol; chỉ chạy khi có GPU và thời gian đủ.
python code/benchmark_suite.py run --datasets hopper-medium hopper-simple --methods closure --steps 1000000 --batch-size 1024 --seeds 101 102 103 104 105 106 107 108 --episodes 100 --eval-seed 21107 --device cuda --out-root logs/runs_hopper_paper_full

# Pilot CPU đã chạy ở báo cáo này.
python code/benchmark_suite.py run --datasets hopper-medium hopper-simple --methods closure --steps 2000 --batch-size 1024 --seeds 7 --episodes 30 --eval-seed 5107 --threads 2 --out-root logs/runs_hopper_pair_batch1024_seed7_20260925
```

Lệnh đầu khớp **dataset/batch/update/số seed/số episode** của [GFP](https://arxiv.org/html/2512.03973v2); các train seed `101–108` và reset seed `21107–21206` chưa dùng để chọn thiết kế trong pilot. TALP vẫn dùng kiến trúc và phương pháp riêng; cần báo tỷ lệ episode giữ cho train. Chưa chạy lệnh đầu trên CPU.
