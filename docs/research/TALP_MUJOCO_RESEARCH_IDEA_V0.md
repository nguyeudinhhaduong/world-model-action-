# Ý tưởng nghiên cứu sơ bộ: TALP cho Offline Continuous Control

> Trạng thái: bản phác thảo v0, dùng để làm rõ giả thuyết và thiết kế thí nghiệm.
> Đây chưa phải tuyên bố về tính mới, chưa phải kết quả SOTA và chưa đủ bằng chứng
> để đưa ra kết luận khoa học.

## 1. Ý tưởng trong một đoạn

Tôi muốn xây dựng một tác tử offline reinforcement learning có hai xu hướng ra
quyết định bổ sung cho nhau. Nhánh **task policy** học hành vi ổn định từ dữ liệu
đã quan sát, còn nhánh **worldview policy** thử đề xuất hành động khác dựa trên
mô hình giá trị. Thay vì luôn ép hai nhánh đồng thuận hoặc luôn cho nhánh
worldview sửa task policy, mô-đun **TALP** chỉ can thiệp khi quyết định hiện tại
được đánh giá là mong manh: nhiều hành động có giá trị gần nhau, các critic chưa
hoàn toàn chắc chắn, và có bằng chứng rằng một ứng viên tốt hơn hành động task.
Mức can thiệp được điều khiển liên tục bằng hệ số `beta`. Mục tiêu là tận dụng
khả năng suy luận phản thực của critic mà vẫn hạn chế việc policy khai thác sai số
Q ngoài miền dữ liệu.

## 2. Bài toán

Trong offline continuous control, tác tử chỉ được học từ một tập transition cố
định. Hai cực đoan đều có hạn chế:

1. Behavior cloning bám sát dữ liệu nên ổn định, nhưng khó cải thiện vượt khỏi
   policy đã tạo dữ liệu.
2. Tối ưu trực tiếp theo Q có thể tìm hành động được critic chấm cao nhưng không
   được dữ liệu hỗ trợ, dẫn đến overestimation và suy giảm khi triển khai thật.

Câu hỏi nghiên cứu sơ bộ là:

> Có thể cho một nhánh dựa trên worldview điều chỉnh policy bảo thủ một cách có
> điều kiện, dựa trên độ mong manh của quyết định và bằng chứng lợi thế tương đối,
> mà không làm hỏng representation ổn định đã học từ transition thật hay không?

## 3. Giả thuyết trung tâm

Giả thuyết của tôi gồm bốn phần:

1. **Representation nên được neo vào dữ liệu thật.** Shared encoder chỉ nhận
   gradient từ dynamics, reward, termination và critic grounding. Gradient từ
   behavior cloning, worldview và TALP không được phép sửa encoder.
2. **So sánh tương đối đáng tin hơn trị Q tuyệt đối.** Worldview nên tối ưu
   advantage giữa hành động khám phá và hành động task, thay vì tối đa hóa trực
   tiếp một Q có thể trôi offset trong quá trình học.
3. **Can thiệp phải phụ thuộc vào bằng chứng.** Trạng thái mong manh chỉ mở khả
   năng xem xét hành động khác; policy chỉ thực sự trộn hành động khi candidate
   tốt nhất có Q cao hơn task action.
4. **Calibration phải báo cả coverage.** Agreement hoàn hảo trên một tập rỗng
   hoặc trên các gap gần zero không có ý nghĩa. Chỉ các mẫu mà ensemble đồng thuận
   và action gap đủ lớn mới được dùng để hiệu chỉnh dấu; tỷ lệ mẫu hợp lệ phải
   được báo cáo cùng agreement.

## 4. Kiến trúc đề xuất

Luồng xử lý chính:

```text
(o_t, a_{t-1}, r_{t-1})
          |
          v
   shared encoder ------------------------------+
          |                                     |
          | factual losses                      | stop-gradient
          v                                     v
 dynamics / reward / done / critics       task policy
          |                                     |
          +---- EMA encoder + target critics    +---- candidate actions
                                                   |
                                                   v
                                      fragility + TALP direction
                                                   |
                                                   v
                                            worldview policy
                                                   |
                                                   v
                                   adaptive mix with coefficient beta
```

### 4.1 Shared representation và EMA anchor

Encoder nhận observation, previous action và previous reward để tạo latent state
`h_t`. Một encoder EMA tạo target chậm `h_t^ema`. Representation được học bằng:

- dự đoán latent tiếp theo;
- dự đoán reward;
- dự đoán termination;
- TD critic loss trên transition quan sát được.

EMA encoder và target critics không được optimizer cập nhật trực tiếp. Chúng chỉ
được cập nhật sau một optimizer step hữu hạn.

### 4.2 Task policy

Task head tạo hành động chuẩn hóa `a_task` và học bằng behavior cloning:

```text
L_BC = ||a_task - a_data||^2.
```

Đầu vào latent của task head được detach. Vì vậy nhánh task có thể thích nghi mà
không kéo shared representation theo objective bắt chước.

### 4.3 Worldview policy và candidate set

Vì action space liên tục, không thể duyệt toàn bộ hành động. Pilot tạo một tập hữu
hạn gồm:

- task action;
- hành động do worldview head đề xuất;
- các hành động nhiễu quanh task action.

Target critic ensemble chấm các candidate và dùng giá trị bảo thủ là minimum qua
ensemble. Candidate tốt nhất chỉ đóng vai trò tín hiệu rời rạc; gradient không đi
qua thao tác argmax.

### 4.4 Fragility

Một quyết định được xem là mong manh khi:

- hai candidate đứng đầu có Q gần nhau;
- nhiều candidate nằm trong vùng gần tối ưu;
- các target critic bất đồng.

Trong pilot:

```text
ambiguity   = exp(-top_two_margin / epsilon)
uncertainty = tanh(critic_disagreement / scale)
fragility   = 0.50 * ambiguity
            + 0.25 * near_best_fraction
            + 0.25 * uncertainty.
```

Fragility cao làm tăng độ lớn perturbation latent `alpha`, nhưng chưa tự động cho
phép worldview chi phối hành động cuối.

### 4.5 TALP direction

Direction head sinh vector đơn vị `d_t`. Latent được dịch chuyển nhẹ:

```text
h'_t = h_t + alpha_t * d_t.
```

Direction được học để action gap sau perturbation tốt hơn trước perturbation một
margin nhỏ. Trong nhánh loss này, action bị detach để gradient tập trung vào
direction head.

### 4.6 Adaptive policy mixing

Bằng chứng trộn được tính từ mức cải thiện của candidate tốt nhất so với task
action:

```text
evidence = tanh(max(Q_best - Q_task, 0) / epsilon)
beta     = beta_max * fragility * evidence
a_mix    = (1 - beta) * a_task + beta * a_worldview.
```

Cách tách `fragility` và `evidence` mang ý nghĩa quan trọng: không chắc chắn cho
biết nơi cần thận trọng hoặc xem xét lại, nhưng không chắc chắn tự nó không phải
bằng chứng rằng một hành động khác tốt hơn.

## 5. Các objective

Loss tổng hiện tại là:

```text
L = w_bc        L_BC
  + w_dyn       L_dynamics
  + w_reward    L_reward
  + w_done      L_done
  + w_critic    L_TD
  + w_world     L_worldview
  + w_talp      L_sign
  + w_direction L_direction.
```

Worldview dùng softplus trên **relative advantage**:

```text
A_world = min_i Q_i(h', a_world) - min_i Q_i(h', a_task)
L_worldview = T * softplus(-A_world / T)
            + lambda * ||a_world - stopgrad(a_task)||^2.
```

Objective này không thưởng cho policy chỉ vì toàn bộ thang Q tăng lên.

TALP sign calibration chỉ dùng mẫu thỏa cả hai điều kiện:

1. độ lớn target action gap vượt ngưỡng confidence;
2. các thành viên critic ensemble đồng ý về dấu gap.

Ngoài sign agreement, hệ thống luôn báo `calibration_coverage` để phân biệt mô
hình thực sự được hiệu chỉnh với mô hình không có đủ mẫu đáng tin.

## 6. Thiết kế validation

Tập dữ liệu được tách theo episode, không tách ngẫu nhiên từng transition. Điều
này tránh để hai transition liền kề của cùng trajectory xuất hiện ở cả train và
validation.

- Mặc định: 90% episode để train, 10% episode để validation.
- Observation/reward normalization chỉ fit trên train.
- Candidate noise ở validation là deterministic.
- Các mốc giữa đánh giá một số batch cố định để giảm chi phí.
- Mốc cuối đánh giá toàn bộ validation transitions.

Các metric chính cần theo dõi:

- validation total loss và generalization gap;
- behavior-cloning loss;
- TD critic loss và ensemble disagreement;
- relative actor advantage;
- direction improvement;
- calibration agreement **kèm coverage**;
- fragility, evidence và beta;
- episodic return trong environment, tách biệt với offline validation loss.

## 7. Kết quả pilot hiện tại

Trên `mujoco/invertedpendulum/medium-v0`, seed 7, sau 800 optimizer steps:

| Chỉ số | Kết quả |
|---|---:|
| Train transitions | 89.268 |
| Validation transitions | 9.807 |
| Train loss tại batch cuối | 0,1432 |
| Validation loss toàn tập | 0,1472 |
| Generalization gap | +0,0040 |
| Validation BC loss | 0,1244 |
| Validation critic loss | 0,0114 |
| Validation dynamics loss | 0,00264 |
| Validation relative advantage | +0,00242 |
| Validation calibration coverage | 2,43% |
| Validation beta trung bình | 0,0806 |
| Simulator return, 10 episodes | 114,4 ± 6,15 |

Các con số này cho thấy pipeline chạy ổn định và chưa có generalization gap lớn
ở bước 800. Chúng chưa chứng minh TALP cải thiện return. Coverage thấp cho thấy
critic ensemble chỉ coi một phần nhỏ gap là đủ rõ để calibration; đây có thể là
tín hiệu bảo thủ đúng, nhưng cũng có thể cho thấy calibration loss gần như không
hoạt động ở giai đoạn sau. Simulator return từ một seed và 10 episode không đủ để
so sánh phương pháp.

## 8. Đóng góp kỳ vọng cần kiểm chứng

Nếu thực nghiệm ủng hộ giả thuyết, đóng góp có thể được trình bày ở ba mức:

1. Một kiến trúc tách gradient rõ ràng giữa representation grounding và policy
   correction trong offline continuous control.
2. Một cơ chế mixing phân biệt **decision fragility** với **evidence of
   improvement**, thay vì xem uncertainty là lý do trực tiếp để khám phá.
3. Một objective calibration theo dấu action gap có confidence mask và báo cáo
   coverage minh bạch.

Tính mới của từng thành phần và của tổ hợp này vẫn phải được kiểm tra bằng related
work. Kiến trúc hoặc tên TALP tự nó chưa tạo thành đóng góp khoa học.

## 9. Thí nghiệm tối thiểu

### Baseline

- Behavior cloning thuần.
- BC + critic nhưng không có worldview/TALP.
- Hai head nhưng `beta = 0`.
- Fixed beta.
- Fragility-only mixing, không evidence gate.
- Evidence-only mixing, không fragility.
- Actor tối ưu absolute Q để đối chiếu lỗi Q-offset.
- Một offline RL baseline mạnh phù hợp với continuous control.

### Ablation

- Không EMA encoder.
- Không target critic ensemble.
- Cho policy gradient đi vào encoder.
- Không direction loss.
- Không behavior regularizer.
- Calibration không confidence mask.
- Fragility theo Q range cũ so với top-two margin.
- Transition-level split so với episode-level split, chỉ để đo mức leakage.

### Protocol

- Ít nhất 5 training seeds cho kết quả chính.
- Cùng dataset split và evaluation seeds giữa các phương pháp.
- Báo mean, median, confidence interval qua training seeds.
- Báo cả environment return, offline losses, coverage, beta và compute.
- Không chọn hyperparameter trên test episodes.
- Chọn checkpoint bằng validation protocol được cố định trước.

## 10. Điều kiện bác bỏ hoặc thu hẹp ý tưởng

Ý tưởng cần được thu hẹp hoặc bác bỏ nếu một trong các kết quả sau xuất hiện ổn
định qua nhiều seed:

- TALP không vượt BC hoặc offline RL baseline về return.
- Lợi ích biến mất khi cân bằng số optimizer updates và compute.
- Fixed beta hoạt động ngang hoặc tốt hơn adaptive beta.
- Evidence/fragility không tương quan với lỗi lựa chọn hành động hoặc lợi ích thật.
- Calibration agreement cao nhưng coverage gần zero trong phần lớn training.
- Worldview tăng predicted Q nhưng làm giảm simulator return.
- Kết quả chỉ tồn tại trên InvertedPendulum và không chuyển sang task khác.

## 11. Bước tiếp theo

1. Chạy đủ 10.000 bước và lưu checkpoint tốt nhất theo validation metric đã chọn
   trước, không chỉ lấy checkpoint cuối.
2. Chạy 5 seed cho BC, no-TALP, fixed-beta và TALP đầy đủ.
3. Tăng số evaluation episode và dùng cùng seed list cho mọi phương pháp.
4. Kiểm tra tương quan giữa predicted advantage và realized return difference.
5. Thử ít nhất một môi trường có action dimension lớn hơn 1.
6. Định nghĩa rõ TALP về mặt toán học và xác định thành phần nào là đóng góp chính.
7. Rà soát related work trước khi dùng các từ như novel, calibrated hoặc safe.

## 12. Abstract nháp

Offline reinforcement learning phải cân bằng giữa việc bám sát hành vi quan sát
được và khai thác mô hình giá trị để cải thiện policy. Chúng tôi nghiên cứu một
kiến trúc continuous-control sơ bộ, trong đó shared representation được học chỉ
từ các objective gắn với transition thật, còn behavior policy và một worldview
policy hoạt động phía sau biên stop-gradient. Một mô-đun TALP ước lượng độ mong
manh của quyết định từ candidate-action margin và critic disagreement, sau đó
điều chỉnh latent theo một hướng học được. Hành động cuối chỉ trộn worldview khi
đồng thời có độ mong manh cao và bằng chứng lợi thế so với task action. Phương
pháp tối ưu relative action advantage thay vì absolute Q, đồng thời hiệu chỉnh
dấu action gap trên các mẫu mà target critic ensemble đủ đồng thuận và báo cáo
coverage của tập hiệu chỉnh. Pilot trên Minari InvertedPendulum xác nhận pipeline
ổn định và hỗ trợ validation theo episode, nhưng chưa cung cấp bằng chứng rằng
TALP cải thiện return. Các thí nghiệm nhiều seed, baseline offline RL và ablation
được yêu cầu để kiểm tra giả thuyết.
