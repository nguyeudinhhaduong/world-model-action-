# Hướng nghiên cứu v3: mạnh hơn pilot và còn khoảng trống novelty cho ICML

Ngày rà soát: 2026-09-13  
Trạng thái: research proposal; chưa có kết quả SOTA và chưa xác nhận novelty tuyệt đối.

> Cập nhật triển khai: `parallel_world_rl.py` đã có method
> `budgeted_pairwise_sdo`, fixed branch-step cap, decision-aware acquisition,
> versioned repeated evidence, sequential auditor, audited policy transfer và
> evidence ledger. Backbone DreamerV3, nhiều reference epochs, Atari/POBAX và
> theorem hoàn chỉnh vẫn là công việc tiếp theo.

## Quyết định

Không tiếp tục định vị đóng góp chính là “world model học action gaps từ paired
counterfactual rollouts”. [Counterfactual Quotient Models](https://arxiv.org/abs/2608.22092)
(CQM, tháng 8/2026) đã mô hình hóa trực tiếp phần tương lai thay đổi theo action,
khử common-mode từ synchronized counterfactual rollouts, và đưa ra các kết quả về
decision sufficiency, identifiability và regret. Hướng cũ hiện quá gần để làm claim
trung tâm an toàn.

Hướng v3 đề xuất:

> **Một world model tạo prior cho action gaps và chọn các thí nghiệm
> counterfactual cần thực hiện; một sequential auditor phân bổ ngân sách cho các
> cặp action có giá trị quyết định cao; policy chỉ thay đổi khi bằng chứng paired
> đạt ngưỡng đã định trước, dưới một ngân sách false-correction toàn cục.**

Tên mô tả tạm thời: **Budgeted Counterfactual Policy Improvement with World-Model
Priors**. Tên paper tạm thời:

> **Which Counterfactual Should a World Model Test? Budgeted Evidence Acquisition
> for Selective Policy Improvement**

Sức nặng khoa học phải đến từ ba kết quả cùng lúc:

1. thuật toán active query giảm số branch transitions cần để đạt cùng chất lượng
   policy;
2. sequential evidence gate giảm false corrections trong khi giữ hoặc tăng return;
3. backbone mạnh cho kết quả cạnh tranh trên benchmark chuẩn, không chỉ trên một
   MiniGrid task.

## 1. Khoảng trống sau khi đối chiếu prior work

| Công trình | Phần đã được giải quyết | Phần v3 phải khác rõ |
|---|---|---|
| [DreamerV3](https://www.nature.com/articles/s41586-025-08744-2) | RSSM, imagination, actor–critic mạnh trên hơn 150 tasks với cấu hình chung | Không claim backbone; dùng DreamerV3 như nền và kiểm tra lợi ích của evidence acquisition |
| [Action-conditioned World Models](https://proceedings.mlr.press/v235/ma24i.html) | Kiến trúc world model tạo policy gradients tốt hơn ở horizon dài | V3 không dựa vào đường gradient dài qua model; học correction từ audited action comparisons |
| [CQM](https://arxiv.org/abs/2608.22092) | Direct action-effect representation và synchronized paired rollouts | V3 tập trung vào chọn **cặp nào, ở history nào, lấy bao nhiêu mẫu, dừng khi nào** và cách dùng bằng chứng đó để cập nhật policy |
| [Ready Policy One](https://research.google/pubs/ready-policy-one-world-building-through-active-learning/) | Xem MBRL như active learning và dừng thu thập khi batch đủ tốt | Acquisition của v3 tối ưu uncertainty của policy-improvement decision, không phải độ chính xác world model nói chung |
| [Decision-Point Guided SPI](https://arxiv.org/abs/2410.09361) | Chỉ cải thiện ở vùng dữ liệu đủ dày, với high-confidence offline SPI | V3 dùng cloneable simulator, paired interventions và adaptive experiment allocation thay cho count/density trên batch cố định |
| [High Confidence Policy Improvement](https://proceedings.mlr.press/v37/thomas15.html) | Chấp nhận policy bằng performance lower bound | V3 kiểm chứng cục bộ các mass transfers và dùng world structure để tái sử dụng bằng chứng giữa histories/actions |
| [Conformal Policy Control](https://arxiv.org/abs/2603.02196) | Reference policy làm regulator với finite-sample risk control | Không claim conformal regulation; v3 nhắm query-efficient action-gap acquisition và kiểm soát false action corrections |
| [Self-Evolving Agents with Anytime-Valid Certificates](https://arxiv.org/abs/2607.00871) | Anytime-valid admission gates cho agent modifications | Anytime validity tự thân không mới; đóng góp phải là kết hợp riêng cho paired MBRL, allocation theorem và RL evidence |
| [Minimal Value-Equivalent Partial Models](https://proceedings.mlr.press/v232/alver23a.html) | Chỉ mô hình hóa phần cần cho value/planning | V3 phải thắng direct Q/gap critic; nếu không thì không được gán lợi ích cho world dynamics |

Khoảng trống có vẻ khả thi, nhưng vẫn cần literature audit toàn văn trước khi dùng
“first”. Claim an toàn hơn là một phát biểu định lượng và kiểm chứng được:

> Với cùng tổng chi phí simulator, việc phân bổ paired counterfactual queries theo
> giá trị quyết định dự đoán bởi world model đạt return cao hơn và ít false policy
> corrections hơn random, uncertainty-only và occupancy-only acquisition.

## 2. Model v3

```mermaid
flowchart LR
    H[Replay histories] --> B[Strong RSSM belief model]
    B --> P[Reference policy and value]
    B --> G[Gap prior and uncertainty]
    G --> A[Budgeted acquisition score]
    P --> A
    A --> Q[Clone simulator and run paired branches]
    Q --> S[Sequential paired evidence]
    S --> C[Accepted comparison graph]
    C --> T[Trust-region probability transport]
    P --> T
    T --> D[Distill corrected policy]
    D --> R[Real-environment evaluation]
    R --> H
```

### 2.1 Backbone

Thay GRU/A2C nhỏ bằng một backbone có sức cạnh tranh:

- discrete stochastic RSSM như DreamerV3;
- reward và continuation heads dùng symlog/two-hot style loss;
- actor–critic học trong imagination;
- encoder riêng cho symbolic observation và pixel observation;
- giữ cùng backbone cho tất cả ablation.

Không cần scale lên 200M parameters ngay. Bắt đầu 5–20M parameters, nhưng baseline
DreamerV3 phải có implementation chính thức hoặc bản port được kiểm chứng. Pilot
GRU hiện tại vẫn dùng để kiểm tra thuật toán, không dùng làm bằng chứng SOTA.

### 2.2 Reference epochs

Tại đầu mỗi policy-improvement epoch:

1. snapshot encoder, RSSM, policy và value thành `reference_version=k`;
2. mọi query label trong epoch dùng cùng continuation policy `pi_k`;
3. raw histories được re-encode bằng reference snapshot;
4. không trộn labels của hai reference versions nếu không có correction hợp lệ;
5. chỉ promote policy mới sau khi auditor hoàn tất.

Cấu trúc này làm rõ estimand:

`Delta_k(H,a,b) = Q^{pi_k}(H,a) - Q^{pi_k}(H,b)`.

### 2.3 World-model prior

World backbone tạo hai đầu ra riêng:

- factual latent/reward/continue predictions;
- centered action-effect scores `u_phi(H,a)` với
  `sum_a u_phi(H,a)=0` trên action set.

Gap prior là:

`Delta_hat_phi(H,a,b) = u_phi(H,a) - u_phi(H,b)`.

Centered score chỉ là một component kỹ thuật và phải cite/compare với CQM. Novelty
không đặt ở đây. Mục đích của nó là chia sẻ dữ liệu và xếp hạng candidate queries.

### 2.4 Paired branch experiment

Với history `H` và hai action `a,b`:

1. clone toàn bộ simulator state, wrapper counters và RNG state;
2. dùng cùng future exogenous randomness khi môi trường cho phép;
3. ép action đầu tiên là `a` hoặc `b`;
4. tiếp tục bằng cùng frozen `pi_k`;
5. lưu `Y_i = G_i(a)-G_i(b)`, branch length và reference version.

Nếu simulator không cho coupling future noise đúng marginal distribution, chạy
independent branches và báo riêng variance. Common random numbers không được xem
là mặc định luôn giảm variance; covariance phải được đo.

### 2.5 Sequential evidence auditor

Mỗi `(reference_version, history_cluster, a, b)` có một running paired estimator.
Auditor trả một trong ba trạng thái:

- `accept a>b`;
- `accept b>a`;
- `abstain`.

Pilot triển khai empirical-Bernstein confidence sequences cho bounded returns.
Mỗi test nhận một phần của error budget `delta_total` bằng một lịch alpha-spending
được khóa trước. Adaptive stopping chỉ được dùng với interval anytime-valid;
không dùng fixed-sample bootstrap CI để quyết định dừng.

Deep-network ensemble cung cấp **prior/acquisition signal**, không tự được gọi là
confidence certificate. Chỉ paired observations trong auditor quyết định cạnh
được chấp nhận.

### 2.6 Acquisition objective

Với candidate `x=(H,a,b)`, dùng score dạng:

`score(x) = occupancy(H) * source_mass(H,b) * resolution_value(x)
            * predicted_positive_gap(x) / expected_branch_cost(x)`.

Trong đó:

- `occupancy(H)` ước lượng tần suất history/cluster dưới reference policy;
- `source_mass` đo lượng probability có thể chuyển khỏi `b`;
- `resolution_value` cao khi thêm mẫu có khả năng làm interval vượt khỏi 0;
- `expected_branch_cost` dự đoán tổng số transition của hai nhánh.

Acquisition policy dùng mixture:

- 80% decision-aware score;
- 10% uncertainty-only audit;
- 10% uniform random audit.

Tỷ lệ chỉ là cấu hình khởi đầu. Random quota giúp đánh giá selection bias và phát
hiện overconfidence ở các vùng acquisition model không chọn.

So sánh bắt buộc dưới cùng branch-step budget:

1. random pairs;
2. ensemble-disagreement pairs;
3. occupancy-only pairs;
4. predicted-gap-only pairs;
5. proposed cost-normalized resolution value;
6. oracle best allocation trên tabular tasks.

### 2.7 Policy update

Tạo directed graph trên actions. Chỉ cạnh có sequential lower bound dương mới
được dùng. Tìm transport `T` từ reference distribution `p` sang teacher `q`:

`max_T sum_{b,a} T_{ba} L_{ab}`

với các ràng buộc:

- bảo toàn probability mass;
- chỉ chuyển theo cạnh accepted;
- total moved mass không vượt `rho`;
- `KL(q || p)` hoặc per-state TV không vượt trust-region budget;
- tổng estimated lower-bound gain trừ student error phải dương.

Actor học teacher bằng KL một chiều. World model và auditor không nhận gradient từ
distillation loss. Sau update, policy được đánh giá độc lập trước khi trở thành
reference của epoch sau.

## 3. Contribution có thể đủ tầm ICML

### Contribution A: decision-aware experiment allocation

Định nghĩa acquisition objective trực tiếp theo lower-bound policy gain trên mỗi
simulator transition. Chứng minh trong contextual/tabular setting rằng allocator
đạt sample complexity phụ thuộc vào action gaps, source mass và branch cost, rồi
so với uniform allocation.

Đây phải là theorem mới hoặc một specialization tạo bound chặt hơn rõ ràng; chỉ
ghép active learning với world model sẽ bị xem là incremental vì RP1 đã có active
world-model learning.

### Contribution B: adaptive evidence-to-policy operator

Chứng minh rằng, trên event mọi accepted paired interval đều hợp lệ, transport
operator có non-negative local reference advantage. Mở rộng bằng performance
difference hoặc conservative policy-improvement bound, có term rõ cho:

- confidence failure `delta`;
- finite rollout tail;
- history clustering/representation error;
- student distillation error;
- occupancy shift giữa reference và updated policy.

Không gọi đây là guarantee cho neural POMDP nếu các assumptions chưa được kiểm
chứng. Định lý đầy đủ có thể ở finite MDP/generative simulator; neural experiments
đo từng error term.

### Contribution C: evidence benchmark

Phát hành protocol đo một world model theo quyết định nó thay đổi:

- false correction rate;
- accepted correction precision;
- policy gain per 1,000 branch transitions;
- queries-to-certification;
- interval coverage dưới adaptive selection;
- covariance gain của paired rollouts;
- return theo **total** simulator cost.

Nếu thuật toán không thắng direct gap critic, paper có thể vẫn đóng góp benchmark
và negative result, nhưng không nên gọi phương pháp là world-model improvement.

## 4. Kế hoạch để cạnh tranh về kết quả

### Tier 0: môi trường tổng hợp cho theory

Tạo 3 họ MDP/POMDP có cloneable stochastic simulator:

1. large common-mode noise, paired covariance dương;
2. zero covariance;
3. adverse/negative covariance.

Thay đổi number of actions, gap size, horizon và branch cost. Đo scaling law về
queries-to-correct-ranking. Đây là nơi kiểm tra theorem và nêu rõ failure modes.

### Tier 1: BabyAI và memory

Dùng 12 tasks trong
[kế hoạch benchmark](WORLD_MODEL_RL_BENCHMARK_PLAN.md), ít nhất 5 seeds/task và
10 seeds cho KeyCorridorS3R3. Main x-axis là:

`actor environment steps + counterfactual branch steps`.

Không chỉ báo kết quả theo actor steps vì phương pháp sẽ được cấp thêm simulator
access qua branch queries.

### Tier 2: POBAX/POPGym

Chọn 5–6 tasks có aliasing và long memory. Đo false corrections theo memory length
và so với recurrent baselines. Đây là bằng chứng rằng auditor làm việc trên
histories, không chỉ Markov states dễ nhận dạng.

### Tier 3: benchmark chuẩn có backbone mạnh

Ưu tiên một trong hai, không làm cả hai khi compute hạn chế:

- **Atari 100K, đủ 26 games** nếu giữ discrete actions;
- **Visual Control Suite hoặc DMControl** nếu phát triển candidate-action sampler
  cho continuous control.

Atari phù hợp trực tiếp hơn với action-pair mechanism. Dùng ALE state cloning cho
training queries nếu protocol cho phép và báo đây là simulator-assisted setting,
không so ngang với agents không có quyền truy cập đó nếu branch steps không được
tính.

### Baseline mạnh

- DreamerV3 backbone;
- PPO/R2D2 hoặc recurrent model-free baseline cùng compute;
- CQM-style direct effect model;
- direct distributional Q/gap critic với cùng paired data;
- full latent world prediction;
- random, uncertainty-only và occupancy-only acquisition;
- no-auditor probability transport;
- reference-KL-only;
- oracle paired gaps trên subset.

## 5. Metrics và thống kê

### Primary outcomes

1. aggregate human-normalized IQM hoặc task-normalized IQM;
2. return AUC theo total simulator transitions;
3. probability of improvement so với CQM/direct-gap và DreamerV3;
4. branch transitions để đạt cùng return;
5. false correction rate trên held-out audit queries.

### Mechanism outcomes

- action-gap RMSE và sign accuracy;
- accepted-edge precision/recall;
- anytime interval coverage;
- abstention rate;
- correction mass và realized advantage;
- predicted versus realized value of information;
- paired-return covariance;
- student KL/TV error;
- world model compute, query latency và inference cost.

Sử dụng RLiable-style stratified bootstrap cho aggregate benchmark. Training seed
là replication unit; evaluation episodes trong cùng seed không được coi là các
training replicates độc lập.

## 6. Các thay đổi cần làm trong code

File `parallel_world_rl.py` hiện là pilot và cần tách thành modules trước khi scale.
Thứ tự triển khai:

1. sửa gradient bug trong `paired_gap_supervision_loss`;
2. thay Bernoulli query bằng exact branch-step ledger và fixed budget;
3. thêm `reference_version` cho mọi gap label;
4. triển khai replay-equivalent clone/restore test gồm RNG và wrapper state;
5. thêm `PairedQueryBuffer` lưu repeated samples, không chỉ một target/cặp;
6. thêm `SequentialGapAuditor` với alpha-spending khóa trước;
7. thêm candidate pool và acquisition baselines;
8. thêm trust-region transport và student-error check;
9. port thuật toán sang DreamerV3-compatible backbone;
10. xây evaluator đa environment và RLiable report.

Gradient bug cụ thể:

```python
with torch.no_grad():
    continuation = reference_model.target_critic(members["next_hidden"])
```

Vì reference critic đã freeze parameters, cần bỏ `torch.no_grad()` để gradient từ
critic output đi qua `members["next_hidden"]` về world head.

## 7. Thí nghiệm quyết định trước khi tốn compute lớn

### Gate 1: signal sanity

Trên synthetic MDP và KeyCorridor seed 0–2:

- oracle gap update phải giúp policy;
- paired estimator phải có variance thấp hơn independent estimator khi covariance
  dương;
- accepted edges phải có precision trên 90% ở audit set.

Nếu oracle gap không giúp, dừng và sửa policy-update operator.

### Gate 2: world model có cần thiết không?

So world-prior acquisition với direct gap/Q critic cùng data, capacity và compute.
World model phải cải thiện ít nhất một trong hai:

- return tại cùng total simulator budget;
- queries-to-certification tại cùng false correction rate.

Nếu không, đổi framing sang active safe policy improvement và bỏ claim world-model.

### Gate 3: acquisition có giá trị không?

Proposed allocator phải thắng random và uncertainty-only trên ít nhất 4/6
development tasks, rồi xác nhận trên locked test tasks. Nếu chỉ thắng do branch
episodes ngắn hơn, cost normalization chưa đủ và claim bị bác bỏ.

### Gate 4: paper-scale result

Chỉ bắt đầu Atari/Visual Control khi:

- paired confidence coverage đạt target trên held-out queries;
- false correction giảm rõ;
- paired-SDO thắng query-matched control bằng paired CI;
- kết quả nhất quán qua ít nhất 5 seeds và nhiều task families.

## 8. Claim ladder

| Mức | Có thể claim khi | Cách viết |
|---|---|---|
| Pilot | chỉ KeyCorridor có kết quả | simulator-assisted selective policy improvement pilot |
| Thuật toán | active allocator thắng query controls đa task | decision-aware paired experiment allocation improves query efficiency |
| Lý thuyết | theorem và synthetic scaling khớp | gap-dependent allocation under stated finite-MDP assumptions |
| World-model | thắng direct gap/Q cùng paired data | structured world priors improve evidence acquisition |
| SOTA | thắng strong published baselines đúng protocol | state-of-the-art chỉ trên benchmark và budget đã đo |

Không viết “SOTA” dựa trên một environment, một seed, hoặc so sánh khác simulator
access. Không viết “certified neural policy improvement” nếu interval chỉ là
ensemble disagreement hoặc calibration heuristic.

## 9. Rủi ro lớn nhất

1. **Novelty collision:** CQM đã rất gần action-effect representation.
2. **Oracle-access criticism:** cloneable simulator là quyền truy cập mạnh; mọi
   baseline phải có cùng query budget.
3. **Theory–practice gap:** guarantee tabular có thể không chuyển sang neural
   histories; phải báo error decomposition và empirical coverage.
4. **Compute accounting:** branch rollouts có thể đắt hơn lợi ích sample efficiency.
5. **Direct critic wins:** khi đó world dynamics không phải nguyên nhân cải thiện.
6. **Sparse reward:** rollout horizon ngắn có thể tạo quá nhiều zero gaps.
7. **Selection bias:** active query data không đại diện cho occupancy chung.

## 10. Đánh giá khả năng nộp

Bản hiện tại chưa ở mức main-track ICML: backbone yếu, một primary environment,
paired evidence chưa calibrated, ngân sách query chưa bằng nhau và chưa có đối
chiếu với CQM. V3 có đường đi khả thi hơn vì đặt câu hỏi khoa học rõ:

> World-model uncertainty nên được dùng để tưởng tượng mọi thứ, hay để quyết định
> counterfactual nào đáng trả tiền kiểm chứng trước khi sửa policy?

Để thành submission cạnh tranh, cần tối thiểu:

- một theorem có sample-complexity hoặc policy-improvement bound mới;
- một backbone chuẩn;
- CQM/direct-Q/query-matched baselines;
- đa task, 5–10 seeds và thống kê đúng;
- tổng cost accounting;
- một kết quả nổi bật về query efficiency hoặc false correction, không chỉ tăng
  return nhỏ.

ICML đánh giá soundness, significance, originality và presentation riêng. Một tổ
hợp ý tưởng cũ vẫn có thể có originality nếu insight và lý do kết hợp rõ, nhưng
mọi claim phải được hỗ trợ bằng thí nghiệm tái lập hoặc lý thuyết đúng. Xem
[ICML 2026 reviewing criteria](https://icml.cc/Conferences/2026/ReviewerInstructions)
như mốc gần nhất; thời hạn và thể lệ kỳ tiếp theo phải kiểm tra lại khi công bố.

## Nguồn chính

- [ICML 2026 Call for Papers](https://icml.cc/Conferences/2026/CallForPapers)
- [ICML 2026 Reviewer Instructions](https://icml.cc/Conferences/2026/ReviewerInstructions)
- [DreamerV3](https://www.nature.com/articles/s41586-025-08744-2)
- [Counterfactual Quotient Models](https://arxiv.org/abs/2608.22092)
- [Action-conditioned World Models](https://proceedings.mlr.press/v235/ma24i.html)
- [Ready Policy One](https://research.google/pubs/ready-policy-one-world-building-through-active-learning/)
- [Decision-Point Guided Safe Policy Improvement](https://arxiv.org/abs/2410.09361)
- [High Confidence Policy Improvement](https://proceedings.mlr.press/v37/thomas15.html)
- [Conformal Policy Control](https://arxiv.org/abs/2603.02196)
- [Self-Evolving Agents with Anytime-Valid Certificates](https://arxiv.org/abs/2607.00871)
- [Minimal Value-Equivalent Partial Models](https://proceedings.mlr.press/v232/alver23a.html)
- [RLiable / Statistical Precipice](https://arxiv.org/abs/2108.13264)
