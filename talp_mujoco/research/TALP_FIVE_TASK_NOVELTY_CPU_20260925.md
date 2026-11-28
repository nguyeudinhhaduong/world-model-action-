# Năm tập Minari: phép thử thuật toán và điều kiện viết paper

Ngày 25/09/2026. Trạng thái: **thử nghiệm CPU**, không phải tuyên bố SOTA hay novelty đã được xác lập. Dữ liệu huấn luyện là năm ID Minari trong [`benchmark_suite.py`](../archives/legacy_talp_before_pro_cleanup_20261005.zip). MuJoCo chỉ được dùng để chấm policy đã khóa.

## Ràng buộc kiến trúc TALP

Giữ nguyên lõi trong [`nghien_cuu_talp_mujoco.py`](../archives/legacy_talp_before_pro_cleanup_20261005.zip): **task policy và worldview policy là hai nhánh ra quyết định**, shared encoder được neo bằng dữ liệu thật, **world model** gồm dynamics/reward/termination heads, cùng critic ensemble, TALP direction và hệ số trộn `beta`. Các thử nghiệm crossfit BC và fold-consensus dưới đây là **đối chứng/nhánh thăm dò riêng**, không phải phiên bản thay thế kiến trúc TALP. Kết quả của chúng không được dùng để tuyên bố TALP đã cải thiện.

Hướng cải tiến tiếp theo phải dùng chính `a_task` và `a_worldview` của TALP. World model tham gia ước lượng rủi ro của việc trộn dần theo `beta` và kiểm định đường hành động; một verifier tách dữ liệu, nếu được thử, chỉ bổ sung bằng chứng cho bộ quyết định cuối và không xóa hai nhánh hay bỏ world model. Cần so `task`, `worldview`, `mixed` và các gate đơn giản trên **cùng checkpoint**, cùng mức can thiệp thực tế. Đây là thiết kế cần kiểm chứng, chưa phải đóng góp đã chứng minh.

## Định vị với công trình gần nhất

| Paper | Phần đã làm | Hệ quả cho ý tưởng này |
|---|---|---|
| [AWR](https://arxiv.org/abs/1910.00177) | Hồi quy value rồi clone action với trọng số advantage | Weighted BC tự nó đã có từ 2019. |
| [CWBC](https://arxiv.org/abs/2210.05158) | Tăng trọng số trajectory return và regularize BC | Trọng số return hoặc regularizer bảo thủ tự nó không mới. |
| [GFP, ICLR 2026](https://arxiv.org/html/2512.03973v2) | Policy value-aware và flow; đúng 4/5 ID Minari, batch 1.024, 1 triệu update, 8 seed, 100 episode/seed | Đây là bảng điểm tham khảo trực tiếp cho bốn tập; Ant medium không có hàng GFP. |
| [Decoupled Policy Extraction, 08/2026](https://arxiv.org/html/2608.20909v1) | BC đưa ra nhiều action và critic riêng xếp hạng lúc suy luận trên offline goal-conditioned RL | BC + critic reranking không còn là claim mới cho TALP. |

## Hai giả thuyết đã code

**1. Episode-crossfit BC** ở [`episode_crossfit_bc.py`](../archives/legacy_talp_before_pro_cleanup_20261005.zip). Chia episode huấn luyện thành hai fold. Với transition ở một fold, hai value net chỉ học factual discounted return trên fold kia. Dùng trung bình và độ lệch giữa hai dự đoán để tính trọng số:

`w_i ∝ clip(exp((G_i − mean(V_out(s_i)) − λ·std(V_out(s_i))) / τ), 0,25, 4)`.

Huấn luyện policy bằng MSE action có trọng số, giữ BC không trọng số cùng kiến trúc, cùng khởi tạo, minibatch và số update làm đối chứng. Return-to-go `G_i` đến từ episode đã ghi; nó **không phải** return phản thực của một action khác. Điểm cần thử riêng là tách episode cho value và trừ bất đồng dự đoán; đó là giả thuyết thiết kế, chưa phải novelty được chứng minh.

Chi tiết để tái lập đúng lượt này: chuẩn hóa target return bằng mean/SD của **toàn bộ phần policy train** trước khi fit từng value fold. Mỗi value net vẫn chỉ nhận minibatch từ fold đối diện, nhưng hai hằng số chuẩn hóa có dùng return của fold được dự đoán; vì vậy đây chưa là cross-fitting nghiêm ngặt nếu yêu cầu mọi bước tiền xử lý target cũng tách fold. Một bản paper phải sửa thành thống kê fit-fold rồi chạy lại, không sửa lặng lẽ các số dưới đây.

**2. Fold-consensus residual policy** ở [`fold_consensus_bc.py`](../archives/legacy_talp_before_pro_cleanup_20261005.zip). Bắt đầu từ BC nền cố định. Hai specialist cùng khởi tạo từ BC đó, rồi được fine-tune trên **hai fold episode không giao nhau**, dùng trọng số factual out-of-fold và penalty giữ gần BC. Vì chia sẻ khởi tạo BC, chúng **không phải hai policy độc lập hoàn toàn**. Tại state `s`, mỗi specialist đề xuất residual `d_j(s)=π_j(s)−π_BC(s)`. Chỉ giữ từng chiều action nếu hai residual cùng dấu; độ lớn tối đa bằng residual nhỏ hơn và nhân với cosine agreement của hai vector. Ngưỡng độ lớn được đặt trên **validation episode** nhằm đạt 20% can thiệp. Nếu dưới ngưỡng, xuất nguyên action BC. Đây là một cơ chế kiểm soát độ lệch của specialist theo đồng thuận trên dữ liệu tách fold. Nó không chứng nhận cải thiện reward hoặc an toàn.

Các script [`crossfit_five_suite.py`](../archives/legacy_talp_before_pro_cleanup_20261005.zip) và [`consensus_five_suite.py`](../archives/legacy_talp_before_pro_cleanup_20261005.zip) chạy 5 tập × 3 seed, lưu protocol, checkpoint, return theo episode, raw/normalized mean ± SD giữa seed và chênh lệch ghép cặp với BC. `--resume` chỉ hoạt động khi protocol lưu sẵn khớp hoàn toàn. Kết quả nằm dưới `logs/`.

[`reevaluate_bc_variants.py`](../archives/legacy_talp_before_pro_cleanup_20261005.zip) nạp lại checkpoint và chấm trên reset seed mới, không cập nhật model. Ví dụ: `python code/reevaluate_bc_variants.py --checkpoint logs/runs_consensus_five_cpu_20260925/hopper-medium/seed101.pt --episodes 100 --eval-seed 51007 --out logs/runs_consensus_five_cpu_20260925/hopper-medium/seed101_fresh_eval.json`.

## Thiết kế pilot CPU

| Yếu tố | Crossfit | Consensus | GFP paper |
|---|---:|---:|---:|
| Dataset | 5 ID Minari, đủ dữ liệu | 5 ID Minari, đủ dữ liệu | 4 ID trùng; không có Ant medium |
| Train seed | 7, 17, 27 | 101, 102, 103 (giữ mới sau lượt crossfit) | 8 seed tách khỏi tuning |
| Batch actor | 1.024 | 1.024 | 1.024 |
| Update actor | 2.000 | 2.000 base + 1.000 mỗi specialist | 1.000.000 |
| Value model | 500 update × 4 net | 500 update × 4 net | Kiến trúc/chi phí GFP riêng |
| Episode eval | 30/seed, reset 31007–31036 | 30/seed, reset 41007–41036 | 100/seed |
| Dữ liệu policy | 90% episode, 10% validation | 90% episode, 10% validation; mỗi specialist 1/2 phần train | Protocol GFP riêng; không mặc nhiên coi giống split này |

Như vậy pilot **khớp ID Minari và batch**, nhưng **chưa khớp update, số seed, số episode và tỷ lệ dữ liệu policy**. Điểm normalized dùng cùng mốc D4RL theo [file tham chiếu chính thức](https://github.com/Farama-Foundation/D4RL/blob/master/d4rl/infos.py); việc đổi đơn vị không làm protocol tương đương.

Đối chứng BC của consensus có cùng **2.000 update cho anchor**, nhưng consensus còn dùng 2.000 update specialist và 2.000 update value net cộng lại. Vì vậy ngay cả nếu consensus thắng BC, đây vẫn **chưa phải phép so compute-matched**; cần BC 4.000/6.000 update và baseline RL mạnh ở ngân sách tương ứng.

Đã chạy đối chứng [`bc_compute_control_suite.py`](../archives/legacy_talp_before_pro_cleanup_20261005.zip): BC 6.000 update, batch 1.024, seed `101/102/103`, cùng split episode và reset `41007–41036` trên Hopper medium/simple. [`reevaluate_bc_variants.py`](../archives/legacy_talp_before_pro_cleanup_20261005.zip) và `bc_re_evaluate.py` chấm lại các checkpoint đã khóa trên **100 reset mới `51007–51106`**. Dải reset mới được chọn trước khi xem kết quả chấm lại.

Lệnh đã khóa cho pilot, chạy từ `talp_mujoco/`:

```powershell
python code/crossfit_five_suite.py --steps 2000 --value-steps 500 --batch-size 1024 --episodes 30 --eval-seed 31007 --threads 2 --out-root logs/runs_crossfit_five_cpu_20260925
python code/consensus_five_suite.py --steps 2000 --specialist-steps 1000 --value-steps 500 --batch-size 1024 --episodes 30 --eval-seed 41007 --threads 2 --out-root logs/runs_consensus_five_cpu_20260925
```

## Kết quả 1: episode-crossfit BC (đã đủ 15 lượt)

Nguồn gốc: [`summary.json`](../logs/runs_crossfit_five_cpu_20260925/summary.json), cùng thư mục có protocol, checkpoint và return của từng episode. Các số raw là **mean ± SD giữa ba seed train**, delta tính **theo cặp seed** rồi lấy mean. Dấu `+/3` đếm seed mà crossfit thắng BC.

| Tập | BC raw | Crossfit raw | Delta raw crossfit−BC | Seed thắng | Crossfit normalized (D4RL) |
|---|---:|---:|---:|---:|---:|
| Hopper medium | 1.179,77 ± 233,87 | 1.115,79 ± 337,22 | −63,98 | 1/3 | 34,91 |
| Hopper simple | 3.175,42 ± 36,61 | 3.136,07 ± 39,39 | −39,35 | 0/3 | 96,98 |
| Walker2d medium | 5.775,49 ± 409,95 | 5.350,02 ± 607,24 | −425,47 | 0/3 | 116,51 |
| HalfCheetah medium | 490,87 ± 232,50 | 256,48 ± 359,44 | −234,39 | 1/3 | 4,32 |
| Ant medium | 3.014,90 ± 75,95 | 2.367,73 ± 174,90 | −647,17 | 0/3 | 64,05 |

**Quyết định:** dừng hướng crossfit-weighted BC làm method paper ở cấu hình này. Nó thua BC trên mean **5/5 tập**, và độ lệch chuẩn giữa seed cao hơn BC ở **5/5 tập**. Với Walker2d/Ant có episode giảm return rất mạnh. Return-to-go có thể lẫn chất lượng action với độ dài episode và trạng thái đã gặp; đó là một cách giải thích hợp lý, **chưa phải kết luận nhân quả**. Cross-fitting value không loại bỏ sự lẫn này. Trên HalfCheetah cả BC 2.000 update còn rất yếu, nên cũng chưa phải phép thử sức mạnh ở ngân sách paper.

## Kết quả 2: fold-consensus

Đã đủ 15 lượt seed `101/102/103`: [`summary.json`](../logs/runs_consensus_five_cpu_20260925/summary.json). Mean ± SD tính giữa seed train, delta ghép cặp với BC 2.000 update cùng seed và reset `41007–41036`. Đây là **pilot**, không phải mức 1 triệu update/8 seed của GFP.

| Tập | BC raw | Consensus raw | Delta raw consensus−BC | Seed thắng | Consensus normalized |
|---|---:|---:|---:|---:|---:|
| Hopper medium | 1.533,10 ± 622,45 | 1.501,11 ± 151,42 | −31,99 | 2/3 | 46,75 |
| Hopper simple | 1.749,42 ± 1.290,13 | 3.017,32 ± 298,04 | +1.267,90 | 3/3 | 93,33 |
| Walker2d medium | 5.148,93 ± 300,50 | 5.114,50 ± 524,83 | −34,43 | 2/3 | 111,38 |
| HalfCheetah medium | 52,90 ± 50,02 | 150,19 ± 169,27 | +97,29 | 2/3 | 3,47 |
| Ant medium | 2.700,82 ± 169,98 | 2.641,59 ± 424,42 | −59,23 | 1/3 | 70,56 |

**Quyết định:** fold-consensus **không đạt** mục tiêu cải thiện mean trên 4/5 tập; thực tế chỉ 2/5. Walker2d và Ant còn tăng SD giữa seed và có episode giảm rất mạnh. Hopper-simple là tín hiệu riêng đáng phân tích; HalfCheetah có cải thiện raw nhỏ so với khoảng cách lớn tới paper. Một claim “ổn định hơn các paper” trên năm tập hiện **không được dữ liệu hỗ trợ**. Đối chứng BC 6.000 update cùng seed trên Hopper-medium đạt **3.521,95 ± 60,27 raw**, cao hơn nhiều consensus **1.501,11 ± 151,42**; thêm compute vào BC đơn giản đã giải quyết phần lớn chênh lệch ở medium.

Calibration đặt **20%** can thiệp trên validation state, nhưng coverage thực tế khi rollout trên HalfCheetah lần lượt **31,4% / 95,9% / 1,7%** cho seed `101/102/103` (xem JSON từng seed). Chênh lệch rất lớn này là bằng chứng trực tiếp rằng ngưỡng offline không giữ được coverage khi policy tự thay đổi phân bố state; cần báo coverage thực tế và không gắn nhãn “20% intervention” cho kết quả online eval.

### Kiểm tra 100 reset mới trên Hopper-simple

Ba checkpoint fold-consensus đã khóa được đánh giá lại trên reset `51007–51106`; [JSON từng seed](../logs/runs_consensus_five_cpu_20260925/hopper-simple/) và [BC 6.000 update cùng reset](../logs/runs_bc_compute_control_hopper_20260925/hopper-simple/fresh100.json) có đầy đủ return từng episode. Mỗi hàng so cùng **seed train và reset môi trường**. BC 6.000 update là đối chứng số bước optimizer gần hơn, nhưng số FLOP/kiến trúc vẫn khác.

| Seed | BC 6k raw | Consensus raw | Delta ghép cặp | Episode consensus thua BC 6k |
|---:|---:|---:|---:|---:|
| 101 | 1.580,79 | 2.769,27 | +1.188,49 | 34/100 |
| 102 | 1.697,75 | 3.186,86 | +1.489,11 | 40/100 |
| 103 | 3.180,23 | 3.194,03 | +13,80 | 13/100 |
| **Mean ± SD giữa seed** | **2.152,92 ± 891,59** | **3.050,05 ± 243,19** | **+897,13 ± 779,62** | — |

Tín hiệu đáng theo tiếp: cả 3 seed tăng mean và độ phân tán giữa seed giảm trên **một** dataset. Giới hạn: seed 101 có decile xấu nhất của chênh lệch episode **−1.933 raw**, và seed 102 thua 40/100 episode dù mean tăng lớn. Ba seed cũng chưa đủ cho kết luận thống kê chắc hoặc SOTA; kết quả trên bốn tập còn lại và ablation sẽ quyết định hướng này.

### Ablation đã khóa checkpoint trên Hopper-simple

Trên **30 reset khác `61007–61036`**, [`ablate_consensus_checkpoint.py`](../archives/legacy_talp_before_pro_cleanup_20261005.zip) dùng cùng ba checkpoint để so các cách ghép specialist; [`continue_bc_from_consensus.py`](../archives/legacy_talp_before_pro_cleanup_20261005.zip) tiếp tục BC nền 2.000 update thêm 2.000 update, learning rate `1e-4`, toàn bộ train episode, không dùng fold hay return weight. JSON từng seed nằm trong [thư mục Hopper-simple](../logs/runs_consensus_five_cpu_20260925/hopper-simple/). Số dưới là raw mean ± SD giữa 3 seed.

| Cách xuất action | Raw return |
|---|---:|
| BC nền 2k | 1.827,19 ± 1.264,40 |
| Specialist fold 0 | 3.186,96 ± 8,73 |
| Specialist fold 1 | 3.184,15 ± 11,16 |
| Trung bình hai specialist | **3.188,63 ± 4,52** |
| Đồng thuận, không ngưỡng | 3.187,62 ± 4,22 |
| Đồng thuận, ngưỡng 20% | 3.056,80 ± 227,90 |
| BC tiếp tục 2k ở learning rate thấp | 3.154,55 ± 57,72 |

**Suy luận từ ablation:** cải thiện lớn trên Hopper-simple **không cần** gate đồng thuận hoặc calibration; hai specialist riêng lẻ và phép trung bình đơn giản đã đạt điểm tương tự hoặc cao hơn. BC chỉ cần tiếp tục học ở learning rate thấp cũng gần bằng. Vì thế **không được nhận gate đồng thuận là novelty tạo ra lợi ích**. Phần còn cần kiểm tra là trọng số return out-of-fold, chia fold và optimizer schedule; kiểm tra này phải dùng seed/reset mới và compute-matched.

Phép bỏ trọng số đã chạy với [`--uniform-specialist-weights`](../archives/legacy_talp_before_pro_cleanup_20261005.zip) trên cùng train seed `101/102/103`, cùng số update, fold và khởi tạo. Chấm **fold-mean** trên 30 reset mới `81007–81036`: bản có trọng số lần lượt `3.184,63 / 3.188,66 / 3.194,80` raw; bản **không trọng số** `3.186,71 / 3.189,39 / 3.196,87`. Mean ± SD là **3.189,37 ± 5,12** so với **3.190,99 ± 5,27**. [JSON weighted](../logs/runs_consensus_five_cpu_20260925/hopper-simple/) và [JSON uniform](../logs/runs_uniform_specialist_hopper_simple_20260925/) lưu return từng episode. Mức chênh lệch nhỏ, nhưng không có tín hiệu lợi ích của cross-fit return weighting ở phép thử này. **Hướng novelty này nên dừng**, trừ khi một giả thuyết mới có đối chứng rõ hơn.

### Phép thử fold-mean trên đủ năm tập

[`eval_fold_mean_five.py`](../archives/legacy_talp_before_pro_cleanup_20261005.zip) chấm **cùng checkpoint** bằng BC nền, fold-mean và gate hiệu chuẩn trên 30 reset mới `71007–71036`; [summary và JSON từng seed](../logs/runs_fold_mean_five_eval_20260925/summary.json) giữ đầy đủ return. Dưới đây là chênh lệch raw mean ghép theo train seed với BC, và số seed thắng trên 3. Các kết quả này là **phân tích tiếp theo của pilot**, không phải bảng test cuối đã khóa từ đầu.

| Tập | Fold-mean − BC | Seed thắng | Gate − BC | Seed thắng | Fold-mean normalized | GFP actor paper |
|---|---:|---:|---:|---:|---:|---:|
| Hopper medium | +41,50 | 2/3 | −67,27 | 2/3 | 50,82 | 79,6 ± 14,5 |
| Hopper simple | +1.391,46 | 3/3 | +1.303,49 | 3/3 | 98,64 | 91,6 ± 4,3 |
| Walker2d medium | −388,57 | 2/3 | +415,06 | 2/3 | 97,69 | 133,7 ± 1,1 |
| HalfCheetah medium | +138,64 | 2/3 | +89,51 | 3/3 | 4,44 | 121,3 ± 5,8 |
| Ant medium | −433,02 | 1/3 | +32,22 | 1/3 | 70,40 | — |

Số GFP từ [Appendix C của paper](https://arxiv.org/html/2512.03973v2). Cột cùng thang normalized giúp nhìn mức độ khó, **không là bảng xếp hạng SOTA** vì update/seed/episode/data split khác. Fold-mean tăng mean **3/5 tập** trên dải reset này, gate **4/5** nhưng gate chỉ **2/5** ở dải pilot `41007`; hai phương án đều có seed thất bại nặng. Ant chưa có hàng GFP trực tiếp. Kết quả Hopper-simple đáng giữ như quan sát, nhưng uniform ablation và BC learning-rate control cho thấy chưa thể quy nó cho một cơ chế mới.

## Kết luận cho bản thảo

**Chưa có thuật toán đạt cả novelty lẫn cải thiện ổn định trên năm tập.** Weighted BC thua mean 5/5 tập. Gate đồng thuận thua mean 3/5 trong pilot; kết quả có thể đổi dấu theo dải reset. Trên tập có tín hiệu mạnh nhất, Hopper-simple, uniform-weight specialists và BC tiếp tục học đã giải thích gần hết cải thiện; gate hiệu chuẩn còn kém phép trung bình đơn giản. Vì vậy không nên dùng các số pilot này làm claim SOTA hay tên một method mới.

Hướng nghiên cứu tiếp theo phải có **cơ chế riêng có thể bị bác bỏ**, ví dụ kiểm soát rủi ro *tích lũy theo trajectory* của các action edit thay vì chỉ xếp hạng một action tại một state. Trước khi viết paper, khóa trước đối chứng cùng coverage với gate ngẫu nhiên, gate chỉ support, gate chỉ value/world, BC tiếp tục học và FQL/GFP trên cùng Minari ID; đo tail harm, coverage lúc rollout và chi phí. Chỉ mở rộng lên protocol **1 triệu update, 8 seed, 100 episode/seed** sau khi phần mới thắng các đối chứng ở nhiều tập. Với Ant cần baseline pure-offline Minari riêng vì GFP không có hàng Ant. Đây là kế hoạch nghiên cứu, **chưa phải novelty được chứng minh**.
