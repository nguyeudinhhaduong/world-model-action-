# TALP trên 5 tập Minari: vị trí so với paper và giả thuyết nghiên cứu

Ngày rà nguồn: **25/09/2026**. Đây là bản định vị và kế hoạch kiểm chứng, **chưa phải kết quả của phương pháp mới**. Phạm vi chính là *pure-offline RL*: huấn luyện chỉ từ dữ liệu Minari cố định, môi trường MuJoCo chỉ dùng để đánh giá policy đã khóa. Năm tập đã tải và chạy smoke: Hopper medium/simple, Walker2d medium, HalfCheetah medium, Ant medium; chi tiết kích thước ở [bảng chọn tập](BENCHMARK_SELECTION_20260925.md).

**Cập nhật thực nghiệm CPU cùng ngày:** [báo cáo 5 tập × 3 seed và ablation](TALP_FIVE_TASK_NOVELTY_CPU_20260925.md) đã chạy sau khi viết kế hoạch này. Các hướng crossfit-weighted BC và fold-consensus chưa đạt tiêu chuẩn cải thiện ổn định/novelty để viết method paper; xem kết quả mới trước khi dùng các đề xuất ở dưới.

**Ràng buộc thiết kế:** TALP tiếp tục dùng hai nhánh `task`/`worldview` và world model hiện có. BC độc lập, FQL và các policy khác trong kế hoạch là **đối chứng**, không thay thế lõi TALP. CAPV, nếu triển khai, chỉ sửa cách kiểm định đề xuất và chọn `beta` trên đường từ action task tới action worldview. World model của TALP vẫn được học và dùng; verifier tách dữ liệu là phép kiểm tra bổ sung cho nguy cơ hai model đồng xác nhận sai, không phải lý do bỏ world model.

**Cập nhật tiếp:** [thử nghiệm ngân sách sai số world model quan sát được](TALP_REALIZED_WORLD_ERROR_BUDGET_20260925.md) đã code và chấm trên ba checkpoint Hopper-medium cùng một checkpoint Hopper-simple. Nó giảm hại của Closure nhưng chưa vượt nhánh task; ghép với verifier cũng kém verifier gốc trong pilot seed 17. Vì vậy hướng này chưa là method paper.

## 1. Paper nào so điểm trực tiếp được?

[Guided Flow Policy (GFP), ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/33f131b806a93d376cf0ce1a456464bb-Abstract-Conference.html) là mốc gần nhất tìm được trên **đúng bốn ID Minari** và cùng bài toán pure-offline. [Appendix A/C của paper](https://arxiv.org/html/2512.03973v2) ghi: batch **1.024**, **1 triệu gradient update**, chấm checkpoint cuối, **8 seed train độc lập** với seed chọn hyperparameter, **100 episode/seed**, điểm normalized theo mốc D4RL do Minari chưa có mốc locomotion. FQL trong cùng bảng là baseline mạnh và cùng protocol. Dấu `±` là SD giữa seed train, không phải sai số của 100 episode.

| Tập Minari | FQL | GFP actor | GFP VaBC | TALP hiện có |
|---|---:|---:|---:|---|
| `mujoco/hopper/medium-v0` | 81,9 ± 23,9 | 79,6 ± 14,5 | 78,2 ± 24,2 | Pilot 3 seed × 2.000 update, batch 256, 30 episode/seed: `mixed` **477,95 ± 136,23 raw return**; kém `task` 789,08 raw. Chưa so điểm tương đương. |
| `mujoco/hopper/simple-v0` | 57,2 ± 5,9 | 91,6 ± 4,3 | 87,4 ± 6,6 | Mới smoke; chưa có kết quả full. |
| `mujoco/walker2d/medium-v0` | 127,6 ± 3,0 | 133,7 ± 1,1 | 126,1 ± 3,5 | Mới smoke; chưa có kết quả full. |
| `mujoco/halfcheetah/medium-v0` | 100,2 ± 6,7 | 121,3 ± 5,8 | 108,6 ± 5,3 | Mới smoke; chưa có kết quả full. |
| `mujoco/ant/medium-v0` | — | — | — | Mới smoke; phải tự chạy baseline pure-offline cùng dữ liệu. |

Số GFP/FQL/VaBC lấy nguyên từ [bảng Minari, Appendix C](https://arxiv.org/html/2512.03973v2). `—` nghĩa là **paper GFP không báo cáo ID này**; trong những nguồn đã rà, chưa tìm thấy số pure-offline Ant medium Minari trực tiếp. Không chuyển số của D4RL `ant-medium` sang tập Minari chỉ vì tên gần giống. Muốn đối chiếu thang điểm paper, dùng cùng mốc random/expert D4RL và công thức `100 × (raw − random)/(expert − random)`; luôn báo cả raw. Mốc này giúp quy đổi đơn vị, không bù được chênh lệch ngân sách hay protocol. [GFP nêu rõ lựa chọn mốc](https://arxiv.org/html/2512.03973v2); [D4RL lưu các mốc gốc](https://github.com/Farama-Foundation/D4RL/blob/master/d4rl/infos.py).

[SOPE, preprint tháng 5/2026](https://arxiv.org/html/2605.05863v1) dùng prior data Minari và có cả Ant medium (`93,6 ± 6,5` normalized), **nhưng chạy 300.000 bước online với 10 seed**. Đây là mốc bối cảnh cho độ khó tập, không phải đối thủ điểm của pure-offline TALP. SOPE còn dùng tập validation tách biệt và tín hiệu OPE theo actor để dừng cập nhật critic; vì vậy không thể coi “validation để phát hiện bão hòa” tự nó là novelty.

### Vị trí thực tế của TALP hôm nay

[Pilot Hopper](HOPPER_PILOT_AND_PAPER_DIRECTION_20260925.md) cho `task=1.267,02`, `no_talp=725,74`, `mixed=477,95` raw mean qua 3 seed sau 2.000 update. Ở seed 17 và 27, `mixed` thua `task` cả 30/30 episode ghép cặp. Một lượt **10.000 update** seed 17 vẫn thua `task` 364,24 raw trên 30 episode mới và gate acceptance validation 0,929. Gate 0,9 thử sau pilot chỉ đưa policy về `task` trên các checkpoint xấu; đó là tránh can thiệp, chưa tạo cải thiện. So với 1 triệu update, ngân sách 2.000/10.000 tương ứng ít hơn **500/100 lần update**; batch cũng nhỏ hơn 4 lần. Do đó hiện chưa thể kết luận chênh lệch với GFP là do thuật toán, nhưng đã có phản ví dụ rõ cho tuyên bố rằng Closure hiện hoạt động tốt.

## 2. Những ý tưởng đã có và khoảng trống cần kiểm tra

| Công trình | Phần đã có, ảnh hưởng đến claim TALP | Khoảng trống có thể thử |
|---|---|---|
| [Counterfactual Transport Flows, RLxF@ICML 2026](https://arxiv.org/abs/2606.09115) | Hướng tinh chỉnh riêng cho mẫu và cường độ dịch chuyển trên đường trajectory, kiểm tra D4RL MuJoCo/AntMaze. “Transport path” hay “chọn độ dài path” đơn lẻ đã có trước. | TALP phải chứng minh phép **veto hành động ở từng prefix** bằng đánh giá tách khỏi proposal, không chỉ một đường dịch chuyển mới. Paper này dùng D4RL, chưa là mốc điểm trực tiếp Minari. |
| [MOBILE, ICML 2023](https://proceedings.mlr.press/v202/sun23q.html) | Model–Bellman inconsistency với ensemble dynamics để ước lượng bất định. Sai khác critic/world không tự nó mới. | Kiểm tra *chênh lệch proposal so với base* trên cùng state, với checker độc lập và phép thử thành phần. |
| [DPRL, AISTATS 2025](https://proceedings.mlr.press/v258/sharma25a.html), [SPIBB, ICML 2019](https://proceedings.mlr.press/v97/laroche19a.html) | Chọn điểm quyết định có đủ dữ liệu; trở về baseline khi thiếu hỗ trợ. Fallback/chọn nơi can thiệp đã có. | Chọn **mức dịch hành động** có lợi trong các decision point được chọn, hơn fallback/support đơn thuần. |
| [SSAR, ICML 2025](https://proceedings.mlr.press/v267/luo25p.html), [ACTIVE, ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/c06f788963f0ce069f5b2dbf83fe7822-Abstract-Conference.html) | Điều chỉnh trust/regularization theo state hay ensemble. Gate thích nghi là đóng góp chưa đủ. | Chứng minh thông tin bổ sung của kiểm định action path ở **cùng coverage**. |
| [SOPE, 2026](https://arxiv.org/html/2605.05863v1) | Validation/OPE theo actor để chọn độ dài ổn định hóa critic trong online RL có prior data. | Bài toán TALP là phán quyết **hành động khi inference** trong pure-offline, không chọn số update. |
| [MPC với Differentiable World Models, preprint 2026](https://arxiv.org/abs/2603.22430) | Tối ưu policy lúc inference qua imagined rollout trên D4RL. Dùng world model lúc test cũng không mới. | Đo chi phí inference và lợi ích của bộ kiểm định từng hành động so với scorer đơn giản. |
| [Certified Safety Curation, preprint 10/09/2026](https://arxiv.org/abs/2609.12014) | Hiệu chuẩn Learn-then-Test cho tỷ lệ trajectory không an toàn sau khi lọc, dùng so sánh đoạn trajectory và một số nhãn vượt budget. Hiệu chuẩn có chứng chỉ đã xuất hiện trong offline RL với **thông tin an toàn bổ sung**. | TALP không có loại nhãn đó: chỉ nên tuyên bố kiểm định thực nghiệm risk–coverage, không mượn bảo đảm phân phối tự do của paper này. |

Một claim có cơ hội: **bộ kiểm định action path tách dữ liệu huấn luyện khỏi proposal, quyết định theo chênh lệch so với policy nền và có đường cong lợi ích–coverage đo được trên pure-offline Minari**. Đây là *giả thuyết kết hợp cần chứng minh*, chưa xác nhận là novelty đủ mạnh. Không gọi đó là “safe policy improvement” hay chứng chỉ phản thực: dữ liệu factual không chứa return của hành động chưa thực hiện. [Giới hạn coverage trong offline RL](https://proceedings.mlr.press/v178/foster22a.html) và [Counterfactually Safe RL, preprint 2026](https://arxiv.org/abs/2605.25114) càng buộc phát biểu harm thận trọng.

## 3. Vì sao Closure hiện thất bại và sửa gì trước

Trong [`nghien_cuu_talp_mujoco.py`](../archives/legacy_talp_before_pro_cleanup_20261005.zip), proposal được tối ưu theo `paired_closure`; loss đồng thời ép `closure_critic_gap` gần `closure_backup_gap`. Khi inference, gate lại dùng `critic_gap − |critic_gap − backup_gap|` trên **cùng hệ critic/world**. Hai mô hình có thể cùng cho điểm lạc quan về một hành động; việc chúng đồng ý nhau không chứng minh action đó tốt. Pilot cho gate nhận gần như mọi proposal và `mixed≈fixed≈endpoint`, đúng failure mode này. Reward/TD residual nhỏ trên action đã ghi cũng không xác thực ranking action phản thực. Đây là **chẩn đoán từ code và dữ liệu**, chưa phải chứng minh nhân quả duy nhất.

Đề xuất thử **Cross-fitted Action-Path Verification (CAPV)**, tên làm việc:

1. **Policy nền mạnh, cố định.** Huấn luyện một BC độc lập và ít nhất một baseline offline mạnh (ưu tiên FQL hoặc ReBRAC theo khả năng chạy). So với `task` nội bộ và với baseline độc lập. Proposal TALP chỉ đưa ra `a_prop`; không được đồng huấn luyện theo checker dùng để ra quyết định cuối.
2. **Tách theo episode.** Trong pilot, chia 70% episode cho base/proposal, 15% cho verifier, 15% cho calibration; mọi phương pháp trong phép so nội bộ dùng cùng phần train. Checker gồm critic ensemble và dynamics/reward ensemble khởi tạo riêng, không chia sẻ encoder với proposal. Nếu pilot có tín hiệu, chuyển sang 5 fold: với mỗi fold verifier, huấn luyện cặp base/proposal trên các fold còn lại, kiểm định bằng verifier chưa thấy những episode đó, rồi gộp các cặp ở inference; calibration vẫn tách hẳn. Báo cáo chi phí của nhiều cặp model. Factual residual dùng để loại checker kém, không được gọi là bảo đảm counterfactual.
3. **Xét đường hành động.** Với `a(β)=a_base+β(a_prop−a_base)`, β trên lưới khóa trước, tính chênh lệch Q với `a_base` và một score backup từ dynamics/reward cho từng prefix. Chỉ xét candidate đủ support theo mô hình hành vi hoặc kiểm tra lân cận có điều kiện; riêng Ant 105 chiều observation cần đánh giá support có điều kiện, tránh tin khoảng cách Euclid thô. Dùng cận kinh nghiệm bảo thủ từ phân tán ensemble và sai số factual calibration, nhưng ghi rõ đây là **heuristic**, không là lower bound của return thật. Chọn prefix dài nhất mà mọi bước trước vẫn đạt ngưỡng; nếu không có bước nào đạt, dùng nguyên `a_base`.
4. **Phép thử chống tự xác nhận.** Hoán đổi checker của các split/seed và so với gate dùng checker đồng huấn luyện. Đo acceptance, độ dài prefix, predicted gain, khoảng cách support và **return MuJoCo sau khi policy đã khóa**. Nếu checker tách dữ liệu vẫn nhận gần hết action và làm hại return, giả thuyết bị bác bỏ.

Tránh lỗi nghiên cứu phổ biến: không điều chỉnh ngưỡng theo episode eval; không so gate từ chối 100% với gate can thiệp 100% rồi gọi đó là cải thiện. Ngưỡng từ calibration chỉ quyết định coverage mục tiêu (ví dụ 5/10/20% trên validation); **coverage thực tế lúc rollout** phải báo riêng vì phân bố state đã thay đổi. Chỉ so reward của các gate khi coverage thực tế tương đương, kèm điểm policy nền không can thiệp.

## 4. Protocol đủ để đi đến bản thảo

| Bước | Kết quả cần có | Quyết định |
|---|---|---|
| **A. Kiểm tra Hopper** | Sửa gate tách dữ liệu, báo acceptance theo state; chạy cùng checkpoint/proposal với gate cũ, critic-only, world-only, support-only, random veto cùng coverage. Dùng seed eval mới và khóa tham số trước đánh giá. | Tiếp nếu verifier tạo can thiệp **khác 0** và giảm harm so với các gate đơn giản ở cùng coverage. Guard trả toàn bộ về base là kết quả âm. |
| **B. Baseline và ngân sách** | BC độc lập, FQL/ReBRAC hoặc baseline mạnh tương đương trên cùng ID Minari; đưa training lên quy mô đủ so paper, có learning curve 10k→100k→1M update, batch và số mẫu được công bố. Nếu GPU chưa có, chỉ đưa ra kết luận pilot, không so SOTA. | Nếu lợi ích TALP mất khi base mạnh hoặc khi khớp ngân sách, không tuyên bố thắng SOTA. |
| **C. Năm tập** | ≥5 seed train cho mỗi tập; nếu đối chiếu trực tiếp GFP, ưu tiên **8 seed, 100 episode/seed, 1M update, batch 1.024**. Cùng ID, phiên bản Minari/MuJoCo, quy trình eval, mốc chuẩn hóa và **tỷ lệ dữ liệu train**; nếu tách bớt dữ liệu cho verifier/calibration thì phải công bố khác biệt này, không gọi đó là cùng protocol. Ant chỉ dùng baseline chạy lại trên chính Ant Minari. | Báo raw/normalized, mean±SD theo seed train, paired delta `mixed−base` và `mixed−no_talp`, CI theo seed train, tỉ lệ episode thua và lower-tail. |
| **D. Chứng minh đóng góp** | Ablation bỏ split, bỏ Q, bỏ dynamics, bỏ support, bỏ prefix, đổi proposal; risk–coverage curve, chi phí train/inference và độ nhạy ngưỡng. | Cần lợi ích lặp lại trên nhiều môi trường và phần verifier đóng góp độc lập; một seed thắng trên Hopper không đủ. |

**Tiêu chuẩn go/no-go đề xuất cho dự án, không phải quy định của venue:** để viết method paper, đặt trước mục tiêu cải thiện return ghép cặp so với **base mạnh** trên ít nhất 4/5 tập, tại coverage khác 0 và có lợi ích trước baseline gate đơn giản ở cùng coverage; không có suy giảm lớn lặp lại ở nhiều seed. Nếu không đạt nhưng lỗi tự xác nhận tái hiện rõ, hướng paper thực nghiệm về *failure of self-verified offline action improvement* có thể còn giá trị, với benchmark và giải thích thống kê tốt. Không đổi tiêu chí này sau khi xem kết quả cuối.

### Thứ tự làm ngay

1. **Hopper medium**: triển khai checker tách dữ liệu và đo risk–coverage. Đây là phép thử ngắn nhất cho cơ chế thất bại đã quan sát.
2. **Hopper simple**: cùng động lực nhưng dữ liệu hành vi yếu hơn; kiểm tra liệu verifier chỉ hoạt động trong một mức chất lượng dữ liệu.
3. **Walker2d medium → HalfCheetah medium**: kiểm tra chuyển tác vụ và điểm cạnh tranh cao của GFP.
4. **Ant medium**: stress test support 105D/8D và bộ nhớ; trước hết dựng baseline pure-offline cùng ID, vì chưa có mốc GFP trực tiếp.

**Trạng thái:** chưa có kết quả CAPV hay full run trên 4 tập mới. Báo cáo này định vị paper, nêu giả thuyết và điều kiện để đánh giá; không phải tuyên bố TALP hiện đạt mức công bố.
