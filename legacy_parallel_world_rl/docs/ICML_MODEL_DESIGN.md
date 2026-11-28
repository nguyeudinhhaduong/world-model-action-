# Thiết kế model và định vị nghiên cứu ICML

Ngày: 2026-09-13. Paired-simulator training path, episode bootstrap, exact
greedy transport, reference checkpointing và budget reporting đã được triển
khai sau audit. Calibration độc lập, fixed update scheduling và paper-scale
evaluation vẫn chưa hoàn tất; xem
[log audit v2](../ICML_LOG_AUDIT_AND_V2.md). Đọc cùng
[runbook seed 0](SEED0_RUNBOOK.md) và [phân tích log](../ICML_RESEARCH_DIRECTION.md).

## Quyết định chính

Giữ seed 0 để kiểm tra ban đầu. Không kỳ vọng chạy lại cùng mã và cùng cấu hình sẽ tự tăng điểm. Log cũ là mốc lịch sử, không thay thế baseline chạy cùng protocol mới khi thuật toán được sửa.

Đề xuất một cơ chế trung tâm: **world model học chênh lệch giá trị giữa các action và chỉ chuyển xác suất của policy trên những cặp có bằng chứng cải thiện**. Actor vẫn chạy riêng khi inference. Một world model có thể sai nhiều về giá trị tuyệt đối nhưng hữu ích nếu đo đúng các chênh lệch mà policy update sử dụng.

Tên mô tả model: **Pairwise Decision World Model**; tên này chỉ là nhãn làm việc, chưa kiểm tra tính độc quyền của tên. Tên bài làm việc: **When Should a World Model Correct Its Policy? Learning Action Gaps for Selective Policy Improvement**.

Không dùng “super novel”, “first”, “certified” hoặc “guaranteed improvement” như kết quả đã có. Mục tiêu là xây một claim đủ hẹp, có phương pháp, lý thuyết và phép thử; việc được ICML chấp nhận không thể bảo đảm từ thiết kế.

## 1. Kiến trúc cụ thể

```mermaid
flowchart TD
    H[History: observation, mission, action, reward] --> A[Actor encoder + GRU, trainable]
    A --> P[Actor policy and critic]
    H --> R[Frozen reference encoder + GRU]
    R --> W[3 world heads queried with each action]
    W --> F[Next reference belief, reward, termination]
    F --> Q[Reference-continuation values]
    Q --> G[Pairwise gaps and empirical intervals]
    D[Paired simulator returns, training data] --> W
    C[Separate calibration episodes] --> G
    G --> T[Probability transfer on accepted pairs]
    R --> RP[Frozen reference policy]
    RP --> T
    T --> S[Detached teacher distribution]
    S --> P
```

| Thành phần | Cấu hình khởi đầu đề xuất | Lý do |
|---|---|---|
| Observation encoder | Giữ symbolic embeddings và output 64 của code cũ | Không trộn thay đổi thị giác với đóng góp thuật toán |
| Actor GRU | Hidden 96; action/reward history như cũ | Giữ năng lực actor baseline |
| Actor/critic | Linear 96→7 / 96→1 | Actor không tăng kích thước nhờ world |
| Reference | Copy toàn bộ actor encoder, GRU, policy; đóng băng trong mỗi vòng | Cố định định nghĩa history embedding và continuation policy |
| World ensemble | 3 MLP heads, mỗi head 2 lớp hidden 96, action embedding 12 | Cấu hình pilot; bootstrap theo episode với RNG riêng |
| World outputs | Next reference belief 96, scalar reward, terminal logit | Neo world vào transition thật |
| Reference value estimator | Học return của reference trong representation đóng băng | Không dùng return expert như thể của reference nếu hai policy khác nhau |
| Gap | Hiệu hai world-derived action values trong cùng ensemble member | Nhất quán phản đối xứng và chu trình |
| Actor target | Phân phối từ phép chuyển xác suất được mô tả bên dưới | Đo trực tiếp lợi ích quyết định mà update nhắm đến |

Ba ensemble members dùng chung reference representation nên không được mô tả là ba nguồn bằng chứng độc lập hoàn toàn. Disagreement nhỏ vẫn có thể đi kèm shared bias lớn. Kích thước trên là mặc định thiết kế, chưa phải hyperparameters tối ưu.

Trong pilot, giữ action mask toàn cục giống mọi baseline để so sánh. Với 6 action được giữ lại có 15 cặp không thứ tự; nếu mở đủ 7 action có 21 cặp. Mask toàn cục chỉ loại action không có trong tập train, không bảo đảm conditional support tại history hiện tại.

### Tách gradient

- Actor nhận RL loss từ reward thật, BC replay và distillation loss.
- World nhận factual prediction loss và paired-return gap loss.
- Không truyền gradient từ actor-target loss sang world/reference.
- Reference encoder không cập nhật khi actor hoặc world tối ưu. Freeze parameter thực sự; chỉ `detach()` teacher logits chưa giải quyết shared representation drift.
- Khi thay reference, re-encode raw histories; labels return phụ thuộc reference phải được tái tạo hoặc hiệu chỉnh bằng một phương pháp off-policy có cơ sở. Không dùng nhãn của reference cũ như nhãn của reference mới.

Phiên bản đầu dùng một reference cố định sau 500 offline updates để dễ kiểm tra. Nhiều vòng policy iteration chỉ thêm sau khi biến thể một vòng thể hiện lợi ích.

## 2. World học đối tượng gì?

Gọi H là toàn bộ history, h_ref là biểu diễn GRU của reference, và p = pi_ref(.|H). Định nghĩa:

`Delta_ref(H,a,b) = Q_ref(H,a) - Q_ref(H,b)`.

Hai nhánh chỉ khác action đầu tiên, rồi cùng chạy pi_ref. Không so sánh return của hai continuation policies khác nhau.

Phiên bản world khởi đầu giữ cấu trúc một bước:

`q_m(h,a) = r_m(h,a) + gamma * (1 - d_m(h,a)) * V_ref(f_m(h,a))`.

`Delta_m(h,a,b) = q_m(h,a) - q_m(h,b)`.

V_ref học từ rollout thật của pi_ref; factual expert data vẫn hợp lệ để học dynamics, nhưng return expert không phải target Q_ref đúng một cách tự động. Hidden successor do world dự đoán có thể lệch manifold, nên phải đo gap error trực tiếp và đối chiếu với một direct Q critic dùng cùng dữ liệu.

Giữ q_m là scalar score cho từng action khiến Delta(a,b) = -Delta(b,a) và tổng gap quanh chu trình bằng 0 ở từng member. Tránh dùng pair MLP tùy ý sinh các preference mâu thuẫn mà không có bước giải quyết.

Loss world đề xuất:

`L_W = L_latent + L_reward + 0.2*L_done + lambda_gap*Huber(Delta_m, G_a-G_b)`.

Trong đó targets belief đến từ frozen reference, G_a/G_b là discounted returns của paired simulator branches. Đặt lambda_gap=1 sau chuẩn hóa thang return cho pilot; chỉ chọn lại bằng validation. Loss này vẫn cho phép lệch giá trị chung giữa action: factual reward/dynamics neo world, còn gap loss nhấn mạnh sai số có tác động quyết định.

Ước lượng ensemble mean/std trực tiếp trên Delta_m. So sánh với khoảng dựng riêng cho q(a) và q(b). Sự giảm phương sai của paired estimate chỉ có khi covariance thuận lợi:

`Var(G_a-G_b) = Var(G_a) + Var(G_b) - 2*Cov(G_a,G_b)`.

Đẳng thức này là kiến thức nền, không phải định lý mới. Dùng chung nguồn randomness không bảo đảm covariance luôn dương; phải đo.

## 3. Lấy bằng chứng và khoảng bất định

### Simulator access là một giả định công khai

Minari expert data hiện tại không xác định counterfactual action returns. Proposal chính giả định được restore simulator trong training. Đây là online/simulator-assisted RL có warm start bằng demonstrations, không phải pure offline RL.

Một paired query lưu cùng simulator state, wrapper counters, RNG và reference recurrent memory. Thử a hoặc b, rồi chạy pi_ref. Common random numbers phải giữ đúng marginal dynamics và sampling distribution của từng nhánh; lưu cùng seed thôi chưa đủ xác nhận coupling đúng. Kiểm tra restore bằng replay-equivalence và giữ ID nguồn episode để chia dữ liệu.

Trong POMDP, branch từ một hidden state là sample có điều kiện theo state ấy, chưa phải expectation trên mọi hidden state phù hợp H. Không đưa state ẩn vào actor. Phân tích lịch sử đầy đủ hoặc finite sufficient history riêng; neural h_ref chưa được chứng minh là belief sufficient. Phải có task aliasing để đo lỗi này.

### Hai mức interval phải phân biệt

**Pilot neural:** lấy `s_ab = std_m Delta_m`, dùng calibration riêng để chỉnh bán kính `c*(s_ab + epsilon)`. Đo coverage thực nghiệm trên paired audit episodes độc lập. Đây là empirical interval, không gọi là confidence guarantee. Nếu calibration chỉ so với một realized return difference thì coverage đó là của return sample, không tự thành coverage của expected gap.

**Thí nghiệm lý thuyết hữu hạn:** với reference cố định, các paired samples độc lập qua lần lặp và Y=G_a-G_b nằm trong [-B,B], một khoảng Hoeffding fixed-n có bán kính `B*sqrt(2*log(2/delta)/n)`. Đây là bound chuẩn; dùng delta phù hợp để union-bound trên tập hữu hạn cặp/history/vòng đã định trước. Adaptive stopping cần confidence sequence hoặc protocol khác, không tái dùng fixed-n bound tùy ý.

Nếu bỏ bootstrap và rollout H bước với rewards trong [0,Rmax], tail của gap có độ lớn không quá `gamma^H*Rmax/(1-gamma)` cho bài toán vô hạn chiết khấu. Thêm tail vào interval hoặc giới hạn claim về truncated objective. Với reward có cả dấu âm, cần bound theo reward range tương ứng. Rollout ngắn ở KeyCorridor có thể không thấy reward; interval rộng hoặc loss không có tín hiệu là kết quả cần báo, không tự thu hẹp interval để ép có cạnh.

Termination và time-limit phải nhất quán với objective. Nếu benchmark dùng finite-horizon return tại timeout, reference Q phải cùng objective; nếu bootstrap qua timeout như code hiện tại, phân tích khác với finite-horizon episodic success. Ngoài discounted return phục vụ lý thuyết, vẫn báo undiscounted return/success để so với log cũ.

## 4. Policy update có thể phân tích được

Pairwise logistic loss một mình không kiểm soát việc lấy xác suất từ action thứ ba tốt hơn. Vì vậy thiết kế chính dùng phép chuyển xác suất, thay vì chỉ tăng/giảm hai logits.

Gọi L_ab là lower bound của Delta_ref(H,a,b). T_ba là lượng xác suất chuyển từ source b sang destination a. Chọn T thỏa:

`T_ba >= 0; sum_a T_ba = p_b; q_a = sum_b T_ba`.

Chỉ cho phép a=b hoặc L_ab>0. Đặt L_aa=0. Giới hạn tổng xác suất rời đường chéo:

`sum_(a!=b) T_ba <= rho`, với rho=0.1 là giá trị pilot chưa tune.

Tối đa hóa `sum_ba T_ba * L_ab`. Identity transfer luôn khả thi; không có cạnh đáng tin thì q=p. Với ít action, giải bằng LP nhỏ hoặc greedy chính xác: mỗi source chọn destination có L tốt nhất, xếp source theo lợi ích và phân bổ từ p_b cho đến hết rho. Không dùng xác suất vừa nhận để chuyển lần nữa; đây là mapping từ phân phối p gốc.

Nếu interval độc lập tạo chu trình dương mâu thuẫn thì đánh dấu inconsistent và abstain ở history đó trong pilot; không giả vờ tập interval là coherent. Có thể nghiên cứu projection lên tập potential scores ở phiên bản sau.

Actor học:

`L_actor = L_RL_real + 0.5*L_BC + lambda_distill*KL(stopgrad(q) || pi_theta)`.

Đặt lambda_distill=0.1 để khởi đầu, không suy ra từ hệ số KL cũ rằng scale gradient đã tương đương. Ghi norm gradient riêng và so sánh distillation-only với RL+distillation. Khi không có correction, q=p nên loss giữ reference; phải có baseline dùng cùng reference regularization để tránh gán lợi ích chống forgetting cho world.

KL với target q ở đây là student fitting sau khi target đã được xây bằng bằng chứng. World không bị ép khớp actor như KL hai chiều cũ.

## 5. Phần lý thuyết có thể viết, và phần còn phải đóng góp

Với Q_ref đúng và mọi accepted gap lower bound hợp lệ tại H:

`E_q Q_ref - E_p Q_ref = sum_ba T_ba*Delta_ref(H,a,b) >= sum_ba T_ba*L_ab >= 0`.

Đây là một phép biến đổi đơn giản và điều kiện đủ, chưa phải đóng góp lý thuyết ICML. Với history process đúng và điều kiện đồng thời trên histories mà q có thể đi tới, có thể dùng policy-improvement/performance-difference argument chuẩn. Coverage chỉ trên expert dataset không đủ để suy bảo đảm cho occupancy mới.

Nếu actor student cách q một khoảng TV là epsilon(H), sai số local expected value bị chặn bởi `span_a Q_ref(H,a) * epsilon(H)`. Muốn chặn performance toàn trajectory cần tích hợp theo occupancy thích hợp và hệ số discount. Không chuyển guarantee của q sang actor học bằng SGD mà bỏ qua distillation error, A2C updates hoặc greedy argmax.

Đặc biệt: guarantee cho stochastic q không tự áp dụng cho deterministic argmax actor trong evaluator cũ. Báo cả evaluation stochastic theo policy được phân tích và deterministic để nối mốc log.

**Mục tiêu lý thuyết thực sự đáng đầu tư:** mô tả điều kiện để coupled gap uncertainty cho phép policy improvement với ít queries hơn confidence set của absolute Q, có phụ thuộc covariance/action gap và partial observability. Phải có lớp bài toán, upper bound, và ví dụ phân tách hoặc lower bound phù hợp. Hiện chưa chứng minh mục tiêu này.

## 6. Định vị novelty sau khi đối chiếu tiền lệ

| Tiền lệ | Phần đã có | Phần cần làm rõ trong proposal |
|---|---|---|
| [Value Equivalence](https://arxiv.org/abs/2011.03506), [PAML](https://arxiv.org/abs/2003.00030), [λ-models](https://arxiv.org/abs/2306.17366) | Model phục vụ value/policy và decision-aware loss | Lợi ích cụ thể của paired gap learning đối với phép cập nhật có giới hạn |
| [SPIBB](https://arxiv.org/abs/1712.06924) | Bám baseline khi dữ liệu không đủ | Không claim phát minh abstention hay baseline fallback |
| [Adv-Soft-SPIBB analysis](https://arxiv.org/abs/2208.00724) | Điều kiện advantage quan trọng đối với bảo đảm improvement | Phải so với advantage-constrained update, không chỉ baseline yếu |
| [Decision-Point Guided SPI](https://arxiv.org/abs/2410.09361) | Chỉ cải thiện ở các decision points có đủ dữ liệu | Conditional decision selection đã có tiền lệ; contribution phải vượt việc chọn chỗ sửa |
| [Deep Controlled Learning](https://arxiv.org/abs/2011.15122) | Approximate policy iteration, sequential halving, common random numbers | CRN và chủ động tìm action tốt không mới tự thân |
| [Conformal Policy Control](https://arxiv.org/abs/2603.02196) | Calibration điều tiết thay đổi policy | Không claim conformal gate là điểm mới chính |
| [Counterfactual Transport Flows](https://arxiv.org/abs/2606.09115) | Conservative trajectory refinement từ feedback offline | Proposal dùng action-gap model và simulator branch, phải so ở cấp objective; bài nguồn ghi workshop RLxF @ ICML 2026 |
| [RL with Density Transport](https://arxiv.org/abs/2606.08602) | Transport action density cho flow-matching policies | Từ “transport” không tạo novelty; proposal là phép chuyển mass rời rạc theo gap evidence |

Rà soát này dùng các nguồn sơ cấp và abstract/mô tả phương pháp, chưa là kiểm tra toàn văn toàn bộ literature. Claim “đầu tiên” chưa được xác minh. Các bài 2026 cần tiếp tục đối chiếu trước khi chốt manuscript.

**Claim đề xuất để kiểm nghiệm:** “Learning uncertainty over paired action gaps enables a world model to guide selective policy updates more efficiently than learning independent action-value confidence intervals, at matched simulator access and query budgets.”

Chỉ chuyển câu này thành kết luận khẳng định khi có kết quả. “World” phải vượt direct gap/Q critic cùng data/compute; nếu không, định vị thành selective policy improvement, không gán công lao cho world dynamics.

Ba contribution mục tiêu: (1) paired gap objective và update thống nhất; (2) phân tích query efficiency dưới giả định rõ; (3) bằng chứng đa task về return, sai correction và tổng chi phí. Memory/observation shift là stress tests cho cơ chế, không thêm một loạt module để tăng số contribution.

## 7. Thí nghiệm theo thứ tự quyết định

### Bước 0: mốc seed 0 hiện có

Chạy/re-evaluate bằng [runbook](SEED0_RUNBOOK.md). Mốc cũ: baseline return 0.5605, ours 0.5245. Không sửa code để làm “reproduction”. Khi sửa mask A2C hoặc rollout scheduling, chạy lại baseline và ours trên cùng bản sửa.

### Bước 1: kiểm tra world có đáng dùng không

So sánh policy_only, uncoupled world, KL hai chiều, teacher một chiều và reference-KL-only sau sửa protocol. Thêm oracle paired target làm chẩn đoán với quyền truy cập simulator được ghi rõ. Nếu oracle target không giúp, kiểm tra continuation và student fitting trước khi xây ensemble/calibration.

### Bước 2: các baseline phân biệt cơ chế

| So sánh | Nếu không thắng thì kết luận gì? |
|---|---|
| Paired-gap world vs direct gap/Q critic cùng branch data | Chưa chứng minh cần world dynamics |
| Paired intervals vs independent Q intervals | Chưa chứng minh lợi ích của mô hình hóa covariance |
| Evidence transfer vs one-way full distribution distillation | Chưa chứng minh cần selective update |
| Active queries vs random queries cùng cost | Chưa chứng minh query selection hữu ích |
| Distillation vs reference-KL-only | Lợi ích có thể chỉ là chống forgetting |
| Same data + same actor vs larger policy-only | Loại confound về parameter/compute |

Chạy fixed-query schedule trước. Active query là extension sau: chọn cặp có interval cắt 0, source mass lớn và khả năng improvement đáng kể; giữ quota random exploration để tránh chỉ audit những điểm model đã tin. Sau đó hiệu chỉnh đánh giá theo sampling protocol; active audit không đại diện tự nhiên cho toàn occupancy.

### Bước 3: benchmark giúp claim vượt KeyCorridor

- KeyCorridor: nối mốc pilot, đo success/return.
- Memory/aliasing family: cùng quan sát tức thời nhưng history khác; đo false corrections theo memory demand.
- Một họ task độc lập với stochastic dynamics và simulator restore: đo paired covariance và query efficiency. Chọn theo khả năng triển khai được xác minh sau, không ghi là đã tích hợp.
- Thí nghiệm nuisance chung giữa action để đo common-mode cancellation, kèm task không có covariance thuận lợi để kiểm tra giới hạn. Không chỉ tạo benchmark ưu ái phương pháp.

World latent MSE và actor/world agreement chỉ là diagnostics. Metrics chính: held-out return, success, paired seed-level CI, learning curve theo tổng simulator steps. Metrics cơ chế: accepted-pair error, gap interval coverage, correction mass, empirical advantage, student TV/KL, query count/cost, compute và latency inference.

### Ngân sách phải thực tế

Một paired rollout đến horizon 270 có thể tốn 540 transitions cho một lần lặp. 4.000 branch transitions chỉ đủ khoảng 7 cặp trong trường hợp đó; không đủ để mặc định neural gap đã calibrated. Repeated samples để estimate expected gap còn nhân chi phí lên.

Giữ 500 offline updates và 20.000 transitions cho seed-0 reproduction cũ. Với model mới, nếu tổng budget vẫn 20.000 thì phải trừ branch steps khỏi interaction budget, báo tỷ lệ allocation và chấp nhận khả năng chưa đủ tín hiệu. Không lấy 20.000 actor steps cộng branch miễn phí rồi tuyên bố ngang budget. Có thể làm pilot ngân sách lớn hơn nhưng tất cả baseline phải có cùng tổng budget/quyền truy cập hoặc báo rõ khác biệt.

Để so sánh update scheduling, chọn rollout chunks 128 transitions cho mọi baseline, carry recurrent memory và dùng burn-in khi cần. Không reset episode mỗi chunk. Cùng online transitions sẽ có cùng số actor updates khi lịch cố định; world fitting và branch queries ghi ledger riêng. Demo replay nên lấy số valid transitions cố định/update, thay vì batch số episode có chiều dài khác nhau. Đây là thay đổi triển khai tương lai, chưa có trong file hiện tại.

Sau pilot, dự kiến 5–10 training seeds và khoảng 200 evaluation episodes/checkpoint, điều chỉnh theo variance/cost quan sát được. Đây không phải ngưỡng chấp nhận của ICML. Dùng [nguyên tắc thống kê RL của Agarwal et al.](https://arxiv.org/abs/2108.13264); không coi nhiều episodes của một seed là nhiều training runs.

## 8. Hợp đồng triển khai để làm ở lượt sau

`parallel_world_rl.py` hiện có pilot chạy được qua method `sdo_pilot`:

```text
DecisionOrderWorldPolicy: actor + three independently initialized world heads
ReferencePolicySnapshot: frozen encoder, GRU, critic, and policy after warmup
EvidenceTransfer: bounded one-way probability transport from empirical gap bounds
```

Chạy smoke test:

```bash
python parallel_world_rl.py train --processed-root data/processed --out runs/sdo_smoke --method sdo_pilot --seed 0 --smoke --device cpu
```

Các thành phần vẫn là thiết kế tương lai: `PairedBranchBuffer`, simulator
clone/restore, statistical `GapIntervalEstimator`, và `BudgetLedger`. Vì chưa có
paired counterfactual labels, ensemble disagreement trong pilot là evidence
heuristic; nó không phải finite-sample confidence certificate.

Các kiểm tra cần có khi triển khai: mask rollout/loss trùng nhau; clone/restore replay-equivalent; gap antisymmetry/cycle consistency; T bảo toàn probability và chỉ dùng nguồn p gốc; không có cạnh thì q=p; teacher/world không nhận distillation gradients; labels gắn reference version; simulator cost không vượt ngân sách; greedy evaluation tách khỏi stochastic policy guarantee.

Seed 0 dùng chọn hướng triển khai. Nếu repeatedly tune dựa trên seed 0 và evaluation seeds cũ thì chúng trở thành development set; kết quả xác nhận phải dùng seeds/tasks chưa tham gia chọn cấu hình.
