# TALP/PWD: lộ trình biến log hiện tại thành đóng góp novelty và bằng chứng SOTA

Ngày: 23/09/2026  
Trạng thái: **đề cương nghiên cứu; chưa được phép tuyên bố SOTA hoặc safe improvement**

Tên paper tạm thời:

> **When Agreement Fails: Selective World-Model Intervention for Offline Reinforcement Learning**

Tên phương pháp tạm thời: **Selective Parallel World–Decision (SPWD)**. Tên này chỉ dùng để tổ chức nghiên cứu; không phải bằng chứng rằng thuật ngữ hoặc toàn bộ phương pháp chưa từng xuất hiện.

## 1. Kết luận thẳng từ log

Kết quả tốt nhất hiện có trên cùng checkpoint legacy 10.000 bước, 100 episode và cùng seed đánh giá 1007 là:

| Policy | Return trung bình | Độ lệch chuẩn | Beta trung bình |
|---|---:|---:|---:|
| Task-only | 119,61 | 16,71 | 0 |
| No-TALP | 120,39 | 12,67 | theo gate còn lại |
| Mixed TALP | **121,28** | 13,21 | 0,03870 |

So sánh ghép cặp theo episode:

- Mixed − task-only: **+1,67 điểm**, tương đương **+1,40%**; bootstrap CI 95% theo episode là `[+0,29; +2,91]`.
- Mixed − no-TALP: **+0,89 điểm**; bootstrap CI 95% theo episode xấp xỉ `[+0,75; +1,04]`; 74 thắng, 26 hòa, 0 thua trong 100 cặp episode.

Đây là tín hiệu tốt: trên checkpoint này, can thiệp nhỏ của nhánh TALP có lợi hơn task-only và hơn phiên bản bỏ perturbation. Nhưng khoảng tin cậy trên chỉ đo nhiễu episode **có điều kiện trên một checkpoint huấn luyện**. Nó không đo bất định giữa các seed huấn luyện.

Log pilot 800 bước lại cho thấy điều quan trọng hơn:

| Biến thể | Trung bình 3 seed huấn luyện |
|---|---:|
| Legacy task-only | 124,85 |
| Legacy mixed | 106,13 |
| Transport task-only | 125,12 |
| Transport mixed | 114,67 |
| Transport no-TALP | 119,85 |

Ở một seed transport, gate chấp nhận mức can thiệp lớn nhưng return giảm từ khoảng `128,6` xuống `97,25`. Vì vậy kết luận khoa học mạnh nhất từ toàn bộ log không phải “TALP luôn cải thiện”, mà là:

> **Sự đồng thuận giữa các critic/anchor tương quan không đủ để biết một can thiệp của mô hình thế giới có thực sự tốt. Chất lượng can thiệp thay đổi mạnh theo checkpoint và seed, nên hệ thống cần học lúc nào phải từ chối mô hình thế giới.**

Đây chính là hiện tượng có thể biến thành paper. Kết quả âm không phải thứ phải giấu; nó là bằng chứng động cơ cho bài toán **agreement failure**.

## 2. Vì sao 121,28 chưa phải SOTA

Dataset Minari `mujoco/invertedpendulum/medium-v0` được tạo bởi SAC huấn luyện 10.000 bước; policy sinh dữ liệu giữ thăng bằng khoảng 100 bước. Môi trường cho tối đa 1.000 bước và đặt `reward_threshold = 950`. Vì vậy 121,28 tốt hơn chất lượng dữ liệu mô tả một chút, nhưng còn rất xa mức giải quyết môi trường. [Minari dataset card](https://minari.farama.org/datasets/mujoco/invertedpendulum/medium-v0/)

Quan trọng hơn, chưa có leaderboard chuẩn, được kiểm chứng và dùng rộng rãi cho đúng dataset Minari này. Không được lấy điểm từ D4RL Hopper/Walker/HalfCheetah hoặc từ online RL để gọi là SOTA trên bài toán hiện tại. D4RL nhấn mạnh việc so sánh trong một benchmark và protocol chung; khác dataset hoặc khác ngân sách tương tác là khác bài toán. [D4RL paper](https://arxiv.org/abs/2004.07219)

Do đó:

- **121,28 là kết quả nội bộ tốt nhất hiện tại**, không phải SOTA.
- **+1,67 trên một checkpoint là evidence sơ bộ**, không phải bằng chứng một thuật toán mới tốt hơn baseline.
- Muốn tuyên bố SOTA phải thắng baseline mạnh trên một suite chuẩn, nhiều seed huấn luyện, cùng dữ liệu, cùng ngân sách và protocol khóa trước.

### 2.1 Các kết quả đã công bố hoặc phát hành trên đúng môi trường

Việc tra cứu phải phân biệt ba setting: pure offline, online RL với dữ liệu có sẵn, và policy online dùng để sinh dataset. Chúng có thể dùng làm mốc tham khảo nhưng không được xếp chung thành một leaderboard.

| Nguồn/phương pháp | Dữ liệu và ngân sách | Điểm báo cáo | So trực tiếp với TALP pure-offline? |
|---|---|---:|---|
| TALP legacy mixed hiện tại | Chỉ `mujoco/invertedpendulum/medium-v0`; 1 checkpoint, 100 eval episode | **121,28 ± 13,21 raw return** | Đây là số cần kiểm chứng đa training seed |
| TALP task-only hiện tại | Cùng checkpoint và eval seed | 119,61 ± 16,71 raw return | Có; đây là baseline nội bộ hợp lệ |
| SAC-medium tạo dataset, artifact chính thức của Farama | SAC online 10.000 bước; policy dùng để thu thập medium dataset | **131,00 ± 18,26 raw return** | Không phải thuật toán offline học lại từ dataset, nhưng là mốc raw return hữu ích |
| SAC-expert artifact chính thức của Farama | SAC online 1.000.000 bước | **1000,00 ± 0,00 raw return** | Không; đây là mốc expert/near-ceiling |
| SPEQ O2O, SOPE paper 2026 | Medium dataset **cộng 300.000 online environment steps**, 10 seed | 97,0 ± 5,2 normalized | Không; khác setting vì được tương tác online |
| RLPD, SOPE paper 2026 | Medium dataset cộng 300.000 online steps, 10 seed | **100,0 ± 0,0 normalized** | Không; khác setting |
| Cal-QL, SOPE paper 2026 | 1 triệu offline update rồi 300.000 online steps, 10 seed | **100,0 ± 0,0 normalized** | Không; khác setting |
| SACfD, SOPE paper 2026 | Medium dataset cộng 300.000 online steps, 10 seed | 89,4 ± 26,0 normalized | Không; khác setting |
| SOPE, paper 2026 | Medium dataset cộng 300.000 online steps, 10 seed | 99,3 ± 1,7 normalized | Không; khác setting |

Nguồn cho hai policy tạo dữ liệu là model card chính thức của Farama: [SAC-medium](https://huggingface.co/farama-minari/InvertedPendulum-v5-SAC-medium) và [SAC-expert](https://huggingface.co/farama-minari/InvertedPendulum-v5-SAC-expert). Dataset card xác nhận medium policy được train 10.000 bước, expert policy được train 1.000.000 bước, episode tối đa 1.000 và ngưỡng giải là 950. [Minari medium](https://minari.farama.org/datasets/mujoco/invertedpendulum/medium-v0/), [Minari expert](https://minari.farama.org/datasets/mujoco/invertedpendulum/expert-v0/)

Các số normalized của SPEQ O2O, RLPD, Cal-QL, SACfD và SOPE lấy từ bảng `Medium Dataset` của [SOPE, arXiv:2605.05863v1](https://arxiv.org/html/2605.05863v1). Paper quy ước 0 là random, 100 là expert và ghi rõ tất cả phương pháp được train với 300.000 bước tương tác môi trường online; vì vậy chúng **không phải baseline pure-offline hợp lệ** cho TALP.

[Guided Flow Policy, ICLR 2026](https://arxiv.org/html/2512.03973v2) là một baseline pure-offline hiện đại, dùng 1 triệu gradient step, 8 training seed và 100 episode/seed trên Minari. Tuy nhiên bảng Minari đầy đủ của paper chỉ báo cáo Adroit cùng HalfCheetah/Hopper/Walker2d, **không có `invertedpendulum/medium-v0`**. Do đó không được gán một điểm GFP cho task hiện tại. GFP nên được chạy lại bằng code chính thức trên đúng dataset để tạo baseline so sánh.

### 2.2 Kết luận định lượng sau khi có các mốc ngoài

- TALP `121,28` còn thấp hơn policy SAC-medium tạo dataset `131,00` khoảng **9,72 điểm**, tức khoảng **7,4%** so với mốc 131.
- Mục tiêu gần nhất nên là vượt `131` một cách ổn định qua training seed. Do đó mốc paper-pilot hợp lý được nâng từ `126,5` lên **ít nhất 135 raw return**, với lower CI 95% của chênh lệch so với task-only, no-TALP và policy medium đều dương nếu có thể tái đánh giá policy medium trên cùng eval seeds.
- Mốc **950** là “solved”, còn **1000** là trần episode và kết quả expert artifact; đây không phải mục tiêu bắt buộc để chứng minh novelty, nhưng cho thấy còn khoảng cách rất lớn về hiệu năng tuyệt đối.
- Chưa tìm thấy bảng paper pure-offline đã công bố điểm raw return cho đúng `mujoco/invertedpendulum/medium-v0`. Vì vậy bảng SOTA pure-offline cho task này hiện phải được **tự tái lập** bằng BC, IQL, TD3+BC, ReBRAC, FQL/GFP và MOBILE dưới một protocol chung.

## 3. Ranh giới novelty: phần nào đã có trước

Không thể lấy riêng ý tưởng “mô hình thế giới và quyết định chạy song song” làm novelty. Các hướng kết hợp model-based và model-free đã tồn tại lâu, chẳng hạn I2A dùng dự đoán của mô hình làm ngữ cảnh cho policy; các cơ chế arbitration cũng đã dùng uncertainty để chọn giữa hai controller. [I2A](https://arxiv.org/abs/1707.06203), [value-of-information arbitration](https://arxiv.org/abs/1912.05453)

Những thành phần sau cũng không mới nếu đứng riêng:

| Thành phần | Prior art gần nhất | Hệ quả cho claim |
|---|---|---|
| Fallback về policy nền khi thiếu bằng chứng | SPIBB | Không gọi fallback là novelty; SPIBB còn có bảo đảm trong thiết lập riêng mà code hiện tại chưa có. [SPIBB](https://proceedings.mlr.press/v97/laroche19a.html) |
| Dùng uncertainty/OOD để giảm ảnh hưởng mẫu | UWAC | Không gọi uncertainty weighting là mới. [UWAC](https://proceedings.mlr.press/v139/wu21i.html) |
| Ensemble world model và Bellman inconsistency | MOBILE | Không gọi model disagreement hay Bellman inconsistency là mới. [MOBILE](https://proceedings.mlr.press/v202/sun23q.html) |
| Ước lượng khoảng cho return ngoài policy | Conformal Off-Policy Prediction | Không dùng chữ “conformal guarantee” nếu chưa thỏa giả thiết và chưa chứng minh coverage. [COPP](https://proceedings.mlr.press/v206/zhang23c.html) |
| Baseline offline RL tối giản nhưng mạnh | TD3+BC, IQL, ReBRAC | TALP phải thắng các baseline này, không chỉ thắng phiên bản của chính nó. [TD3+BC](https://arxiv.org/abs/2106.06860), [IQL](https://arxiv.org/abs/2110.06169), [ReBRAC](https://arxiv.org/abs/2305.09836) |

Vì vậy novelty có khả năng bảo vệ phải là **một tổ hợp cơ chế và câu hỏi mới đủ hẹp**, không phải từng viên gạch.

## 4. Claim nghiên cứu đề xuất

### 4.1 Câu hỏi chính

> Khi một policy nhiệm vụ và một mô hình thế giới cùng đánh giá các hành động thay thế trong offline RL, có thể học một quy tắc **can thiệp có chọn lọc** để chỉ dùng đề xuất của mô hình thế giới ở vùng mà sai số factual đã được kiểm chứng, đồng thời từ chối ở vùng có nguy cơ agreement failure hay không?

### 4.2 Đóng góp dự kiến

Đóng góp không phải “hai nhánh chạy song song”. Đóng góp dự kiến gồm ba phần gắn với nhau:

1. **Định nghĩa agreement failure ở mức can thiệp.** Hai critic hoặc hai representation có thể cùng dự đoán `Q(a_world) > Q(a_task)` nhưng rollout thật lại kém hơn. Đo xác suất và mức regret của chính các lần can thiệp, thay vì chỉ log Q-agreement toàn batch.
2. **World model đóng vai trò phản biện có khả năng từ chối.** Nhánh quyết định tạo hành động nền nhanh; nhánh thế giới không mặc nhiên thay thế nó mà tìm bằng chứng chống lại hoặc ủng hộ từng can thiệp. Nếu bằng chứng không đủ, hành động nền được giữ nguyên.
3. **Calibration theo risk–coverage trên dữ liệu tách episode.** Gate được chọn theo tỷ lệ can thiệp và rủi ro dự đoán trên dữ liệu factual cross-fit, sau đó khóa trước test. Mục tiêu không phải can thiệp nhiều nhất mà là giảm `intervention regret` ở một mức coverage xác định.

Claim làm việc có thể viết như sau:

> **SPWD is an intervention-level selective controller that turns a parallel world model into a falsifier of policy deviations, using cross-fitted factual errors and model–value inconsistency to abstain when correlated agreement is unreliable.**

Chưa được dùng chữ “first” cho đến khi hoàn thành systematic literature review về safe policy improvement, selective prediction, model-based offline RL, policy arbitration và uncertainty calibration.

## 5. Kiến trúc mạnh hơn nhưng vẫn giữ ý tưởng hai nhánh song song

```text
                                 +-----------------------------+
observation -------------------->| Nhánh quyết định             |
             |                   | a0 = policy nhiệm vụ         |
             |                   +--------------+--------------+
             |                                  |
             |                                  | đề xuất nền a0
             v                                  v
     +--------------------+          +--------------------------+
     | Nhánh thế giới     |--------->| Bộ phản biện can thiệp   |
     | ensemble dynamics  | rollout  | factual error / support  |
     | reward / done      | và a1    | Bellman inconsistency    |
     +--------------------+          +------------+-------------+
                                                  |
                                  đủ bằng chứng? --+-- không -> a0
                                                  |
                                                 có
                                                  v
                                      a = a0 + beta*(a1-a0)
```

Hai nhánh học song song nhưng không chia sẻ mọi nguồn sai số:

- Nhánh quyết định học `a0 = pi_task(s)` bằng BC hoặc một baseline offline RL mạnh.
- Nhiều world model `M_k` được khởi tạo độc lập và **cross-fit theo episode**. Model chấm một episode không được train trên episode đó.
- Nhánh đề xuất tạo `a1`, nhưng đề xuất chưa có quyền thực thi.
- Bộ phản biện đánh giá đường đi từ `a0` đến `a1` bằng nhiều tín hiệu độc lập tương đối: sai số dynamics factual trên fold giữ lại, model–Bellman inconsistency, khoảng cách support hành vi và độ phân tán của outcome dự đoán.
- Gate chỉ chọn `beta > 0` khi lower confidence score vượt margin. Nếu bất kỳ tín hiệu quan trọng nào không hữu hạn hoặc vượt ngưỡng, hệ thống abstain và trả đúng `a0`.

### 5.1 Điểm số can thiệp

Với hành động nền `a0`, đề xuất `a1` và các điểm trên đường trộn `a(beta)`:

```text
Delta_k(beta) = Q_k(s, a(beta)) - Q_k(s, a0)

U(beta) = w_dyn * dynamics_disagreement
        + w_bellman * model_bellman_inconsistency
        + w_support * behavior_support_distance
        + w_resid * cross_fitted_factual_residual

LCB(beta) = robust_center_k[Delta_k(beta)] - lambda * U(beta)
```

Chọn prefix dài nhất thỏa cả:

```text
LCB(beta_j) > margin
LCB(beta_j) >= LCB(beta_{j-1}) - tolerance
support(a(beta_j) | s) >= support_min
```

Nếu không có điểm nào thỏa, `beta = 0`.

Khác biệt cần kiểm nghiệm so với TALP-Transport hiện tại là gate không chỉ hỏi “các critic có đồng ý không?”, mà hỏi “sự đồng ý này có nằm trong vùng mà lỗi factual và lỗi Bellman đã được kiểm tra ngoài fold hay không?”.

### 5.2 Mệnh đề lý thuyết tối thiểu

Giả sử trên tập can thiệp được chấp nhận, ước lượng paired advantage thỏa

```text
|Delta_hat(s, a1, a0) - Delta_true(s, a1, a0)| <= epsilon
```

với xác suất ít nhất `1-delta`. Nếu gate chỉ chấp nhận khi

```text
Delta_hat > epsilon + margin,
```

thì trên chính tập được chấp nhận,

```text
Delta_true > margin
```

với cùng mức xác suất theo giả thiết. Đây là lập luận đơn giản; novelty không nằm ở bất đẳng thức. Phần khó và có giá trị là xây dựng `epsilon`/LCB cho setting offline liên tục, chỉ ra giả thiết coverage cần thiết, và chứng minh hoặc thực nghiệm rằng risk–coverage dự đoán liên hệ với intervention regret thật.

Không được suy diễn bảo đảm counterfactual trực tiếp từ residual factual nếu hành động đề xuất nằm ngoài support. Conformal calibration trên dữ liệu factual cũng không tự động tạo bảo đảm dưới policy shift. Nếu chưa giải quyết được điểm này, paper phải gọi cơ chế là **empirical selective gate**, không gọi là safety certificate.

## 6. Đại lượng log mới quyết định chất lượng paper

Loss tổng và `gap_sign_agreement` không còn là số chính. Mỗi lần đánh giá cần lưu:

| Nhóm | Đại lượng |
|---|---|
| Hiệu quả | return, episode length, task return, mixed return, paired delta |
| Can thiệp | acceptance/coverage, beta histogram, intervention count, dwell time |
| Rủi ro | intervention regret, worst-decile delta, CVaR delta, catastrophic-drop rate |
| Calibration | predicted LCB bin, empirical delta bin, calibration error, risk–coverage curve |
| Mô hình thế giới | one-step và multi-step held-out error, reward/done error, ensemble spread |
| Support | action likelihood/kNN distance, accepted vs rejected support distance |
| Agreement failure | critic-agree-but-rollout-loses rate, model-agree-but-rollout-loses rate |
| Thống kê | training seed, eval seed, checkpoint selection rule, bootstrap unit |

Hai log quan trọng nhất:

```text
agreement_failure_rate
    = P(rollout_delta < 0 | all_judges_predict_delta > margin)

selective_intervention_regret
    = E[max(0, return_task - return_mixed) | gate_accepts]
```

Trong simulator có thể replay cùng initial seed với policy task và policy can thiệp để tạo cặp episode. Đây vẫn là evaluation online trong simulator, không phải nhãn counterfactual có sẵn trong offline dataset; phải ghi rõ ranh giới này.

## 7. Protocol để tiến đến SOTA

### 7.1 Ba tầng tuyên bố

| Tầng | Điều kiện | Câu được phép nói |
|---|---|---|
| Cơ chế hoạt động | Mixed thắng task và no-TALP qua nhiều seed; risk giảm khi coverage giảm | “Selective gate improves this architecture.” |
| Cạnh tranh | SPWD ngang hoặc hơn IQL/TD3+BC/ReBRAC/MOBILE trên suite chung | “Competitive with strong baselines.” |
| SOTA | CI của metric tổng hợp vượt phương pháp công bố tốt nhất trong setting hoàn toàn tương đương | “State of the art on the specified benchmark/protocol.” |

Không có một mốc return cố định như 130 hay 950 tự động biến kết quả thành SOTA. SOTA là quan hệ so sánh đúng protocol.

### 7.1.1 Mốc số cụ thể cho InvertedPendulum hiện tại

Với `task-only = 119,61` và `no-TALP = 120,39`, có thể dùng các mốc nội bộ sau để quyết định có tiếp tục đầu tư hay không. Đây là **mốc quản lý thí nghiệm**, không phải định nghĩa SOTA:

| Mức | Return mục tiêu | Ý nghĩa |
|---|---:|---|
| Hiện tại | 121,28 | +1,40% so với task; đủ làm tín hiệu pilot |
| Qua cổng pilot nội bộ | **>= 126,5** | khoảng +5% so với cả task và no-TALP, nhưng vẫn dưới SAC-medium 131 |
| Đủ để chấm nghiêm túc với pipeline khác | **>= 135** | vượt mốc SAC-medium 131 khoảng 3%; vẫn phải có CI qua seed |
| Kết quả mạnh trên task này | **>= 145** | cao hơn SAC-medium khoảng 10,7% và hơn task-only khoảng 21% |
| Rất mạnh về raw return | **>= 200** | cải thiện lớn so với policy sinh dữ liệu khoảng 100 bước, nhưng vẫn chưa tự động là SOTA |
| Giải được môi trường | **>= 950** | đạt `reward_threshold` chính thức; vẫn phải so protocol để tuyên bố SOTA |
| Gần trần | 990–1000 | gần giới hạn episode 1.000 bước |

Một kết quả chỉ được coi là **vượt yêu cầu để chấm với pipeline khác** khi đồng thời thỏa:

1. Mean qua ít nhất 5 seed huấn luyện đạt `>= 135`; mục tiêu mạnh hơn là `>= 145`.
2. Lower bound CI 95% của `SPWD - task-only` và `SPWD - no-TALP` đều lớn hơn 0, dùng training seed làm đơn vị độc lập.
3. Thắng task-only ở ít nhất 4/5 seed pilot; với bảng chính nên thắng ít nhất 8/10 seed.
4. Worst-decile return không thấp hơn task-only quá 2%.
5. Kết quả không chỉ có trên InvertedPendulum mà lặp lại trên ít nhất 3 môi trường.

Sau khi chạy IQL, TD3+BC, ReBRAC và MOBILE, bỏ các mốc tuyệt đối trên khỏi tiêu chí SOTA và dùng:

```text
SOTA candidate = score(SPWD) > score(baseline mạnh nhất)
                 và lower_CI95(delta qua seed) > 0
```

Để claim có sức nặng, nên đặt mục tiêu cao hơn baseline mạnh nhất ít nhất 3–5% về IQM/normalized score, hoặc ngang return nhưng giảm rõ tail risk, variance hay compute. Một gain 1% vẫn có thể đứng đầu bảng về mặt số học, nhưng thường quá mong manh để tạo đóng góp mạnh nếu không có lợi ích khác.

### 7.2 Baseline bắt buộc

- BC/task-only với cùng encoder và ngân sách tham số.
- TD3+BC.
- IQL.
- ReBRAC.
- Một model-based offline RL mạnh như MOBILE.
- TALP legacy, no-TALP, transport endpoint, transport prefix.
- Oracle ablation chỉ để đo headroom; không đưa vào so sánh công bằng nếu dùng return tương lai.

ReBRAC cho thấy các chi tiết implementation nhỏ có thể biến một baseline tối giản thành rất mạnh trên hàng chục dataset, nên nếu không có baseline được tune công bằng thì phần gain nhỏ của TALP chưa thuyết phục. [ReBRAC](https://arxiv.org/abs/2305.09836)

### 7.3 Benchmark

InvertedPendulum thích hợp để debug nhưng quá nhỏ và dễ bão hòa. Paper nên có:

1. Toàn bộ nhóm Minari MuJoCo medium có thể khôi phục môi trường, không chỉ InvertedPendulum.
2. Ít nhất ba dạng dataset: medium, replay/mixed và expert nếu tồn tại với protocol tương thích.
3. Một suite offline RL chuẩn như D4RL locomotion để so với bảng kết quả công bố.
4. Một nhóm distribution shift hoặc corruption để kiểm tra đúng claim “biết lúc không nên tin mô hình thế giới”.

### 7.4 Seed và thống kê

- Ít nhất 10 seed huấn luyện cho kết quả chính nếu chi phí cho phép; 5 seed chỉ là mức tối thiểu thực dụng.
- Mỗi checkpoint dùng cùng tập 100 eval seed cho mọi policy mode để ghép cặp.
- Unit độc lập chính là **training seed**, không phải 100 episode của cùng checkpoint.
- Báo mean, median, IQM, optimality gap, performance profile và stratified bootstrap CI 95%.
- Khóa hyperparameter bằng validation/OPE trước khi mở test seed.
- Báo mọi seed, kể cả seed thất bại.

NeurIPS 2021 chỉ ra rằng point estimate từ ít run có thể dẫn đến kết luận sai, và khuyến nghị interval estimates, performance profiles cùng IQM. [Agarwal et al., 2021](https://proceedings.neurips.cc/paper_files/paper/2021/file/f514cec81cb148559cf475e7426eed5e-Paper.pdf)

### 7.5 Tiêu chí go/no-go khóa trước

**Go từ pilot sang paper-scale** khi đồng thời đạt:

- Lower CI 95% của `mixed - task` qua training seed lớn hơn 0.
- Lower CI 95% của `mixed - no_talp` qua training seed lớn hơn 0.
- `agreement_failure_rate` giảm ít nhất 30% so với transport prefix hiện tại ở cùng hoặc cao hơn 70% coverage của nó.
- Worst-decile return không kém task-only quá 2%.
- Kết quả giữ được trên ít nhất 3 môi trường, không chỉ InvertedPendulum.

**No-go hoặc đổi giả thuyết** nếu:

- Gain chỉ xuất hiện ở một checkpoint hoặc biến mất khi tune baseline.
- Gate đạt return cao chỉ bằng cách gần như luôn abstain.
- World-model score không dự đoán được intervention regret tốt hơn critic disagreement đơn giản.
- Cross-fit và tách seed làm mất toàn bộ hiệu ứng.

## 8. Ma trận ablation tối thiểu

| ID | Decision | World model | Gate | Mục đích |
|---|---|---|---|---|
| A | task | không | không | baseline nền |
| B | task + proposal | không | critic agreement | tái hiện legacy |
| C | task + proposal | latent heads | prefix agreement | transport hiện tại |
| D | task + proposal | ensemble dynamics | disagreement | giá trị riêng của world model |
| E | task + proposal | ensemble dynamics | Bellman inconsistency | so với MOBILE-style score |
| F | task + proposal | cross-fit ensemble | selective LCB | SPWD đầy đủ |
| G | như F | không cross-fit | selective LCB | đo leakage/correlation |
| H | như F | cross-fit | random gate cùng coverage | gate có thông tin hay chỉ giảm beta |
| I | như F | cross-fit | oracle rollout gate | headroom tối đa, không phải baseline hợp lệ |

Mỗi ablation phải giữ cùng số bước train, capacity gần tương đương, tập seed và quy tắc chọn checkpoint.

## 9. Câu chuyện paper mạnh nhất nếu kết quả đúng giả thuyết

1. **Observation:** critic agreement có thể rất cao nhưng return giảm ở một số seed; log hiện tại cung cấp ví dụ thực tế.
2. **Diagnosis:** EMA và ensemble dùng chung dữ liệu nên sai số tương quan; agreement không phải correctness.
3. **Method:** kiến trúc world–decision song song, trong đó world model phản biện can thiệp bằng lỗi factual cross-fit và model–value inconsistency; gate có quyền abstain.
4. **Evaluation:** risk–coverage và intervention regret cho thấy phương pháp không chỉ tăng mean return mà còn giảm các can thiệp có hại.
5. **Scope:** empirical improvement trong offline continuous control; không tuyên bố safety ngoài giả thiết.

Nếu mean return không thành SOTA nhưng agreement-failure analysis tổng quát và selective gate giảm tail risk nhất quán, paper vẫn có thể có giá trị dưới dạng **diagnostic + robust intervention**. Đây là câu chuyện khoa học mạnh hơn việc cố ép một con số 121,28 thành SOTA.

## 10. Việc cần làm tiếp theo

1. Giữ nguyên checkpoint và log hiện tại làm `evidence_v0`; không tune tiếp trên 100 eval seed đã xem.
2. Bổ sung logger ở mức can thiệp và script tổng hợp qua training seed.
3. Cài baseline task-only, IQL, TD3+BC, ReBRAC trước khi thêm cơ chế phức tạp.
4. Huấn luyện ensemble dynamics theo episode folds; không chia transition ngẫu nhiên gây leakage chuỗi.
5. Thêm model–Bellman inconsistency, behavior support và risk–coverage calibration.
6. Chạy pilot 5 seed trên 3 môi trường; áp dụng go/no-go đã khóa.
7. Chỉ sau khi qua go/no-go mới chạy benchmark 10 seed và viết claim SOTA.

## 11. Đánh giá hiện tại

- **Ý tưởng nền “mô hình thế giới + quyết định song song”:** hợp lý nhưng không mới nếu đứng riêng.
- **TALP hiện tại:** có tín hiệu dương nhỏ trên một checkpoint và bằng chứng bất ổn rõ ràng qua seed.
- **Ứng viên novelty mạnh nhất:** phát hiện agreement failure và selective intervention dựa trên cross-fitted factual error + model–value inconsistency, với world model làm phản biện chứ không mặc nhiên làm planner.
- **Mức bằng chứng:** pilot/early evidence.
- **Trạng thái SOTA:** chưa.
- **Khả năng thành paper:** có, nếu cơ chế dự đoán đúng lúc can thiệp sẽ hại và hiệu ứng lặp lại trên suite đa môi trường, đa seed.
