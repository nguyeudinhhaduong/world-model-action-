# Kết quả theo seed: TALP offline và online ngày 24/09/2026

Tổng hợp từ báo cáo JSON của lượt chạy ngày 24/09/2026 trên `mujoco/invertedpendulum/medium-v0`. Đơn vị điểm là **return thô trung bình mỗi episode**; seed 7, 17, 27 là **seed chạy/huấn luyện**, không phải ba episode đánh giá. `task` chỉ dùng task head; `mixed` dùng chính sách trộn; `no_talp` bỏ perturbation TALP trong cùng checkpoint.

## Offline: 10.000 bước optimizer, không thu thêm dữ liệu môi trường

Mỗi biến thể Legacy, Transport và Closure học từ cùng 99.075 transition Minari. Bảng đầu đánh giá mỗi checkpoint trên 100 seed môi trường `1007–1106`; bảng thứ hai đánh giá lại checkpoint đã khóa trên 100 seed mới `2107–2206`. Các cột `task/mixed/no_talp` là ba mode của **cùng một checkpoint**. Không gộp điểm online vào đây.

| Biến thể | Seed | Task ban đầu | Mixed ban đầu | No-TALP ban đầu | Mixed − task |
|---|---:|---:|---:|---:|---:|
| Legacy | 7 | 119,52 | 121,71 | 120,53 | +2,19 |
| Legacy | 17 | 138,01 | 152,61 | 149,37 | +14,60 |
| Legacy | 27 | 140,01 | 147,07 | 146,28 | +7,06 |
| Transport | 7 | 102,05 | 119,81 | 120,75 | +17,76 |
| Transport | 17 | 142,89 | **474,51** | 469,54 | +331,62 |
| Transport | 27 | 150,57 | 171,33 | 161,61 | +20,76 |
| Closure | 7 | 106,23 | 120,38 | 119,72 | +14,15 |
| Closure | 17 | 145,33 | 155,08 | 154,61 | +9,75 |
| Closure | 27 | 151,01 | 167,61 | 166,36 | +16,60 |

| Biến thể | Seed | Task seed mới | Mixed seed mới | No-TALP seed mới | Mixed − task |
|---|---:|---:|---:|---:|---:|
| Legacy | 7 | 119,45 | 121,02 | 119,91 | +1,57 |
| Legacy | 17 | 141,18 | 155,82 | 152,16 | +14,64 |
| Legacy | 27 | 143,71 | 150,87 | 150,02 | +7,16 |
| Transport | 7 | 101,71 | 119,49 | 120,44 | +17,78 |
| Transport | 17 | 144,98 | **530,12** | 525,76 | +385,14 |
| Transport | 27 | 151,47 | 175,21 | 163,44 | +23,74 |
| Closure | 7 | 105,70 | 119,87 | 119,26 | +14,17 |
| Closure | 17 | 143,93 | 154,14 | 153,60 | +10,21 |
| Closure | 27 | 149,91 | 167,93 | 166,32 | +18,02 |

Trung bình mixed ± SD **giữa ba seed huấn luyện** trên tập seed mới: Legacy `142,57 ± 18,83`; Transport `274,94 ± 222,74`; Closure `147,31 ± 24,75`. Transport dẫn đầu nhờ seed 17; seed 7 chỉ đạt `119,49`. Closure không vượt Transport ở seed 17 hoặc 27 và lợi ích riêng của TALP so với `no_talp` nhỏ. Các số trên là trung bình episode; SD này đo biến thiên giữa ba lần huấn luyện, không phải SD giữa episode. Tập đánh giá đầu đã có 20 seed xuất hiện trong pilot trước đó; tập `2107–2206` là lượt kiểm tra mới sau khi khóa checkpoint.

## Online: CEM và distill vào Closure

CEM tìm bộ điều khiển tuyến tính trực tiếp bằng return từ MuJoCo, **không học từ dataset offline**. Mỗi controller được đánh giá trên 100 seed giữ riêng `6107–6206`. Sau đó, controller tạo nhãn hành động qua 10 episode online và hai vòng thu trạng thái từ student để distill vào task head của checkpoint Closure offline tương ứng. Mỗi checkpoint sau distill được đánh giá trên 30 seed mới `11107–11136`. Bước đánh giá giữ riêng không tính vào ngân sách huấn luyện.

| Seed | Bước online CEM | Bước online distill | Tổng bước online | CEM: return/100 seed | Mixed trước distill/30 seed | Task sau distill/30 seed | Mixed sau distill/30 seed | No-TALP sau distill/30 seed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 7 | 18.434 | 29.911 | **48.345** | 1.000 ± 0 | 121,73 | 1.000 ± 0 | 1.000 ± 0 | 1.000 ± 0 |
| 17 | 18.372 | 29.887 | **48.259** | 1.000 ± 0 | 153,60 | 1.000 ± 0 | 1.000 ± 0 | 1.000 ± 0 |
| 27 | 28.561 | 30.000 | **58.561** | 1.000 ± 0 | 159,37 | 1.000 ± 0 | 1.000 ± 0 | 1.000 ± 0 |

Cả ba controller CEM đạt `100/100` episode ở trần 1.000; sau distill, cả ba mode `task/mixed/no_talp` đều đạt `30/30`. Vì task head một mình đã đạt trần, lượt này **không đo được đóng góp tăng return của TALP/Closure**. Bước online CEM trong bảng là bộ đếm của báo cáo; ngân sách tổng cộng cộng thêm transition thu trong distill, không cộng bước đánh giá giữ riêng.

### Pilot online Closure trực tiếp (3.000 bước/seed)

Pilot này là thí nghiệm khác CEM/distill, đánh giá trên 30 seed môi trường `4107–4136`.

| Seed | Mixed trước cập nhật | Mixed sau cập nhật | No-TALP sau cập nhật |
|---|---:|---:|---:|
| 7 | 117,83 | 108,90 | 119,30 |
| 17 | 153,87 | 170,50 | 190,37 |
| 27 | 175,37 | 197,67 | 183,37 |

Pilot có một seed giảm sau cập nhật. Vì vậy kết quả CEM/distill ở trên không phải bằng chứng rằng cập nhật Closure trực tiếp ổn định.

## Đối chiếu sơ bộ với paper và artifact công khai

Bản rà nguồn sơ bộ ngày 25/09/2026: Minari dataset card, model card Farama và các paper liên kết dưới đây; nhận định “chưa có điểm” chỉ áp dụng cho **những nguồn đã kiểm tra**, không khẳng định mọi công trình đã xuất bản đều không có kết quả này.

Bảng sau giữ nguyên thang điểm và setting của từng nguồn. `Raw` là return episode 0–1.000; `normalized` là thang 0 = random, 100 = expert theo paper SOPE. **Không trừ hai thang điểm cho nhau và không xếp chúng thành một leaderboard.**

| Nguồn/phương pháp | Setting và ngân sách | Kết quả InvertedPendulum medium | Mức so sánh với TALP |
|---|---|---:|---|
| TALP offline, fresh holdout (log này) | Chỉ 99.075 transition Minari; 10.000 optimizer step; 3 seed train × 100 episode | Legacy `142,57 ± 18,83`; Transport `274,94 ± 222,74`; Closure `147,31 ± 24,75` **raw** | Mốc nội bộ; SD giữa seed train |
| [SAC-medium của Farama](https://huggingface.co/farama-minari/InvertedPendulum-v5-SAC-medium) | Policy online tạo dataset medium; [Minari ghi huấn luyện SAC 10.000 bước](https://minari.farama.org/main/datasets/mujoco/invertedpendulum/medium-v0/) | `131,00 ± 18,26` **raw**, model card tự báo cáo | Cùng môi trường, nhưng khác nguồn học và protocol đánh giá; chỉ là mốc tham khảo |
| TALP CEM + distill (log này) | `48.259–58.561` bước online/seed, cộng checkpoint Closure offline cho distill; 3 seed | `1.000 ± 0` **raw** trên 30 episode/seed sau distill; CEM độc lập cũng `1.000 ± 0` trên 100 episode/seed | Đạt trần ở eval nội bộ, chưa đo hiệu quả riêng của TALP |
| [SAC-expert của Farama](https://huggingface.co/farama-minari/InvertedPendulum-v5-SAC-expert) | Policy SAC online tạo dataset expert; [Minari ghi huấn luyện 1 triệu bước](https://minari.farama.org/main/datasets/mujoco/invertedpendulum/expert-v0/) | `1.000 ± 0` **raw**, model card tự báo cáo | Cùng môi trường và trần điểm; khác ngân sách và protocol |
| [SOPE preprint, bảng Medium Dataset](https://arxiv.org/html/2605.05863v1) | Minari InvertedPendulum medium + **300.000 bước online**, 10 seed; Cal-QL còn có 1 triệu update offline | SPEQ O2O `97,0 ± 5,2`; RLPD `100,0 ± 0,0`; Cal-QL `100,0 ± 0,0`; SACfD `89,4 ± 26,0`; SOPE `99,3 ± 1,7` **normalized** | Paper không in dataset ID trong hàng bảng; suy từ danh mục Minari đây là cùng bài medium, nhưng khác ngân sách, thang điểm và protocol; không phải baseline pure-offline |
| [Guided Flow Policy (GFP)](https://arxiv.org/html/2512.03973v2) | Pure-offline Minari; 1 triệu gradient step, 8 seed train, 100 episode/seed | **Không báo cáo InvertedPendulum-medium** trong bảng Minari | Có thể dùng làm baseline sau khi chạy lại trên đúng dataset |
| [MOBILE](https://proceedings.mlr.press/v202/sun23q.html) | Model-based offline RL; paper đánh giá D4RL và NeoRL | **Không có điểm đối chiếu trong nguồn này** cho Minari InvertedPendulum-medium | Đối thủ gần về cơ chế model/critic, cần chạy lại cùng protocol |

Đối chiếu số thô với SAC-medium: TALP offline mixed trên holdout mới cao hơn mốc model card `+11,57` (Legacy), `+143,94` (Transport) và `+16,31` (Closure) điểm. Đây là **chênh lệch mô tả giữa hai báo cáo**, không phải thắng lợi ghép cặp hay có ý nghĩa thống kê: model card không cho cùng tập eval seed, số seed train và ngân sách học khác nhau. Transport có SD `222,74` giữa ba seed, nên trung bình đặc biệt nhạy với seed 17. Mốc `100 normalized` của SOPE/RLPD/Cal-QL cũng **không đồng nghĩa phép đo raw 1.000 trên cùng episode**; nó chỉ biểu thị mức expert theo chuẩn hóa của paper.

Kết luận sơ bộ: online đã đạt hiệu năng trần trên **một môi trường dễ bão hòa**, phù hợp với việc nhiều phương pháp trong SOPE cũng đạt gần hoặc đúng mức expert. Offline chưa có điểm paper pure-offline chạy trên đúng `mujoco/invertedpendulum/medium-v0` để đối chiếu công bằng. Bước cần thiết để xác nhận vị trí là chạy BC, IQL, TD3+BC, ReBRAC và ít nhất một model-based baseline như MOBILE trên cùng 99.075 transition, cùng tập eval seed, với ngân sách optimizer được công bố và nhiều seed train. Sau đó mới so thêm trên các môi trường khó hơn để đánh giá khả năng khái quát.

### Định vị TALP hiện tại

| Trục đánh giá | Bằng chứng trên data này | Vị trí có thể phát biểu |
|---|---|---|
| **Pure-offline** | Ba biến thể TALP dùng đúng `mujoco/invertedpendulum/medium-v0` và 10.000 update; Transport mixed `274,94 ± 222,74` trên seed mới, Closure `147,31 ± 24,75`. Các nguồn công khai kiểm tra ở trên chưa cho điểm pure-offline đúng dataset và protocol này. | **Pilot nội bộ có tín hiệu**, chưa thể xếp hạng với phương pháp đã công bố. Trung bình Transport chịu ảnh hưởng rất lớn của một seed; Closure không vượt Transport. |
| **Đóng góp riêng của TALP** | Trên seed mới, mixed − no-TALP trung bình chỉ `+1,87` Legacy, `+5,06` Transport, `+0,92` Closure; cùng checkpoint và eval seed. | Có chênh lệch nhỏ trong ablation nội bộ, **chưa đủ chứng minh TALP là thành phần tạo phần lớn return**. |
| **Online / offline-to-online** | CEM **không dùng TALP** đạt `1.000` trước distill; sau distill, `task`, `mixed`, `no_talp` đều đạt `1.000`. Paper SOPE báo cáo RLPD/Cal-QL đạt `100 normalized` ở cuối 300.000 bước online trên InvertedPendulum medium. | TALP đạt trần của task sau học online, **không đứng riêng ở đầu bảng** và chưa có đường học cùng ngân sách để kết luận tiết kiệm mẫu hơn paper. |
| **Cơ chế và novelty** | Closure hiện chọn độ can thiệp bằng chênh lệch critic trừ sai lệch giữa chênh lệch critic và backup một bước của world model học từ dữ liệu factual; các estimator này có thể cùng sai. | Nằm trong hướng **chọn lọc can thiệp dựa trên model/value**, gần MOBILE và các nghiên cứu selective policy improvement; chưa có bằng chứng để tuyên bố cơ chế chưa từng có hoặc có bảo đảm an toàn. |

Về công trình gần cơ chế: [MOBILE](https://proceedings.mlr.press/v202/sun23q.html) đã dùng model–Bellman inconsistency để đánh giá rủi ro model-based offline RL. [SPIBB](https://proceedings.mlr.press/v97/laroche19a.html) dùng quay về baseline khi thiếu dữ liệu tin cậy; [Decision-Point Guided Safe Policy Improvement](https://proceedings.mlr.press/v258/sharma25a.html) giới hạn nơi policy được lệch khỏi behavior; [Learning to Trust Bellman Updates](https://proceedings.mlr.press/v267/luo25p.html) điều chỉnh mức tin cậy theo trạng thái. Chúng **không báo cáo điểm cho dataset hiện tại** trong các nguồn đã kiểm tra, nên đây là đối chiếu ý tưởng, không phải kết quả thực nghiệm. Code Closure hiện tại chưa thực hiện bộ kiểm tra sai số factual độc lập/cross-fit và kiểm tra support như **đề xuất tương lai** trong [`TALP_PRECISION_NOVELTY_NEXT.md`](TALP_PRECISION_NOVELTY_NEXT.md); không gộp đề xuất đó vào claim về kết quả đã chạy.

**Cách viết vị trí trung thực cho bản thảo:** “Trên Minari InvertedPendulum-medium, chúng tôi quan sát thấy hiệu năng pure-offline và độ nhạy seed của các biến thể TALP; can thiệp được chọn lọc có lợi ở một số checkpoint nhưng chưa ổn định. Online CEM/distillation giải môi trường, song ablation cho thấy đóng góp tăng return thuộc về controller online và task head. Chúng tôi xem đây là pilot nghiên cứu về *khi nào nên từ chối can thiệp của world model*, chưa phải bằng chứng SOTA, safe improvement hay novelty đã kiểm chứng.”

Để nâng vị trí từ pilot lên kết quả paper, cần **(1)** chạy BC, [IQL](https://arxiv.org/abs/2110.06169), [TD3+BC](https://arxiv.org/abs/2106.06860), [ReBRAC](https://arxiv.org/abs/2305.09836) và MOBILE trên **cùng dữ liệu** và đánh giá ghép cặp; **(2)** tách lợi ích của task head, proposal, gate, TALP direction và world-model check; **(3)** chốt ngưỡng trước holdout, tăng số seed train và báo cáo tác hại ở đuôi phân phối; **(4)** lặp lại trên nhiều môi trường Minari khó hơn. Với online, cần đường return theo số bước tương tác cho TALP, CEM độc lập và baseline dùng prior data ở các mốc giống nhau; chỉ điểm cuối 1.000 không phân biệt được phương pháp.

## Đã là SOTA chưa?

**Chưa đủ bằng chứng để tuyên bố SOTA.** Đối chiếu với paper ở trên chỉ là sơ bộ; offline chưa có BC, IQL, TD3+BC hoặc baseline mạnh khác chạy trên cùng dataset, ngân sách và protocol. Điểm offline tốt nhất ở seed riêng lẻ (`530,12`) còn xa trần và không đại diện cho ba seed. Online CEM/distill đạt mức tối đa của môi trường này, nhưng đó là kết quả sau `48.259–58.561` bước tương tác; không thể dùng để xếp hạng pure-offline. CEM và distillation là kỹ thuật đã có; task head sau distill cũng đạt 1.000 nên chưa chứng minh TALP là nguyên nhân tạo thành tích.

[Minari dataset card](https://minari.farama.org/main/datasets/mujoco/invertedpendulum/medium-v0/) ghi `reward_threshold=950` và `max_episode_steps=1000`: đạt 950 là vượt ngưỡng giải môi trường, còn 1.000 là trần return trong protocol này. [SAC-expert artifact của Farama](https://huggingface.co/farama-minari/InvertedPendulum-v5-SAC-expert) cũng báo cáo `1000 ± 0` trên InvertedPendulum-v5, cho thấy điểm trần không phải một kỷ lục độc quyền. Đây là mốc tham chiếu khác ngân sách huấn luyện, **không phải đối chứng công bằng** với CEM/distill. Muốn dùng chữ SOTA cần chốt setting offline hoặc online, chạy baseline bên ngoài theo cùng protocol trên nhiều seed và báo cáo biến thiên cùng ngân sách tương tác.

## Nguồn dữ liệu trong repo

- Offline: [`runs_talp_full_comparison_20260924.json`](../logs/runs_talp_full_comparison_20260924.json), [`runs_talp_fresh_eval_20260924/summary.json`](../logs/runs_talp_fresh_eval_20260924/summary.json), và các `report.json` trong `runs_talp_{legacy,transport,closure}_full_20260924/`.
- Online CEM: [`talp_online_closure/runs/cem_early_20260924/report.json`](../logs/talp_online_closure/runs/cem_early_20260924/report.json).
- Distill: `talp_online_closure/runs/distill_early_seed{7,17,27}_20260924/report.json`.
- Pilot online Closure: [`talp_online_closure/runs/pilot_20260924/report.json`](../logs/talp_online_closure/runs/pilot_20260924/report.json).
- Phân tích chi tiết đã có: [`TALP_FULL_COMPARISON_20260924.md`](TALP_FULL_COMPARISON_20260924.md) và [`talp_online_closure/ONLINE_950_REPORT_20260924.md`](talp_online_closure/ONLINE_950_REPORT_20260924.md).
