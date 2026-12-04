# TALP-Transport: đề xuất trong latent, kiểm tra trong không gian hành động

Ngày: 23/09/2026. Trạng thái: **giả thuyết nghiên cứu + implementation thử nghiệm; chưa chứng minh cải thiện policy**.

Tài liệu này nối tiếp `TALP_MUJOCO_RESEARCH_IDEA_V0.md`, không thay thế lịch sử ý tưởng ban đầu. Phần cuối có kết quả pilot thật, bao gồm kết quả âm. Tên TALP-Transport là tên làm việc cho cơ chế truyền ảnh hưởng của perturbation sang hành động, **không phải optimal transport**.

## 1. Kết luận trước khi nói về novelty

Bản v1.2 đã có một pipeline train/validation/evaluation dùng được, nhưng return 121.28 trên 100 episode mà người dùng cung cấp chưa có đối chứng task-only của cùng checkpoint. Loss thấp, agreement gần 1 và `dir_gain > 0` chưa đủ chứng minh TALP giúp điều khiển.

Hướng mới được triển khai ở đây có câu hỏi cụ thể:

> Một điều chỉnh latent có tạo ra hành động tốt hơn khi được đánh giá trên biểu diễn của trạng thái thực, hay chỉ làm critic dễ đánh giá cao hơn? Kiểm tra các đoạn liên tiếp của đường trộn có hữu ích hơn chỉ kiểm tra điểm cuối không?

Pilot bên dưới **chưa xác nhận** lợi ích của kiểm tra đường đi so với điểm cuối; ở một seed, gate vẫn chấp nhận hành động làm return giảm mạnh. Vì vậy không gọi phương pháp này là safe policy improvement, calibrated uncertainty, hoặc một đóng góp đã đủ điều kiện đăng hội nghị.

## 2. Nghiên cứu liên quan và phần không được nhận là mới

Đây là rà soát nguồn gốc có chọn lọc, không phải systematic review chứng minh không có prior art.

| Nguồn | Điều đã có tiền lệ | Ranh giới với thử nghiệm này |
|---|---|---|
| [SPIBB — Laroche et al., ICML 2019](https://proceedings.mlr.press/v97/laroche19a.html) | Giữ gần policy nền khi thiếu bằng chứng để cải thiện an toàn trong thiết lập của bài | Fallback sang policy nền không mới; gate neural ở đây không thừa hưởng định lý SPIBB |
| [TD3+BC — Fujimoto & Gu, 2021](https://arxiv.org/abs/2106.06860) | BC regularization và chuẩn hóa giúp tạo baseline offline RL đơn giản | Không nhận BC penalty hoặc normalization là đóng góp |
| [IQL — Kostrikov et al., 2021](https://arxiv.org/abs/2110.06169) | Học value trong dữ liệu bằng expectile và trích policy bằng advantage-weighted BC | TALP vẫn truy vấn Q của hành động ngoài dữ liệu, nên còn rủi ro ngoại suy |
| [EDAC — An et al., 2021](https://arxiv.org/abs/2110.01548) | Ensemble Q và đa dạng hóa gradient để khai thác bất định trong offline RL | Hai critic hiện tại không được bootstrap/diversify như một thiết kế uncertainty chuyên biệt |
| [ReBRAC — Tarasov et al., 2023](https://arxiv.org/abs/2305.09836) | Các lựa chọn triển khai/regularization có thể làm baseline mạnh hơn đáng kể | Cần baseline mạnh, không chỉ so với phiên bản TALP cũ |
| [LION — trang tác giả](https://pswazinna.github.io/LION/) | Điều chỉnh lúc chạy mức độ gần hành vi đã thấy theo lựa chọn người dùng | Điều khiển độ lệch khỏi policy nền cũng không phải ý tưởng mới |
| [Strategically Conservative Q-Learning — Shimizu et al., 2024](https://arxiv.org/abs/2406.04534) | Phân biệt vùng OOD khó/dễ ước lượng thay vì bi quan đồng đều | Kiểm tra local action path ở đây không thay cho một mô hình support/OOD |

Ứng viên đóng góp hẹp hơn là **kết hợp perturbation chỉ dùng để đề xuất với objective action-gap trên trạng thái không bị perturb, và gate dùng paired increments trên đường trộn thực thi**. Chưa xác nhận tổ hợp này là mới; phải đọc sâu các công trình về policy interpolation, line search, trust-region và representation robustness trước khi viết claim “first”.

## 3. Những vấn đề xác định trực tiếp từ code cũ

1. **Latent-score exploitation.** Direction loss tăng `Q(h + alpha*d, a_explore) - Q(h + alpha*d, a_task)`. Nó có thể tăng chỉ vì dịch đầu vào critic. Môi trường không chuyển sang `h + alpha*d`, nên đây không trực tiếp là lợi ích của hành động thực.
2. **Gate chứng minh cho nhầm hành động.** `mix_evidence` lấy advantage của best candidate, nhưng hành động thực thi trộn task với proposal khác best candidate. Q tốt cho candidate A không chứng minh proposal B hay mixture C tốt.
3. **Hiệu giữa hai minimum không phải minimum của paired differences.** `min_i Q_i(a) - min_i Q_i(b)` có thể dùng hai critic khác nhau. Khi hỏi mọi critic có đồng ý cải thiện không, cần `min_i[Q_i(a)-Q_i(b)]`.
4. **Agreement không độc lập.** Code v1.2 dùng cùng target critics ở hai nhánh; tên `online_gap` chỉ biểu diễn nhánh latent online, không phải ensemble online độc lập. EMA cũng không phải nhãn phản thực tế đúng.
5. **Không suy luận chất lượng từ dấu total loss.** Actor objective `-Q` âm có thể hoàn toàn hợp lệ. Việc đổi sang softplus advantage là thay đổi objective, không phải sửa một lỗi chỉ vì loss âm.
6. **Validation không phải simulator return.** Critic/dynamics target thay đổi trong quá trình train. `val_loss - train_batch_loss` còn so pre-update/stochastic với post-update/deterministic; đã đổi tên hiển thị thành `delta_batch`, không coi là ước lượng generalization gap chính xác.

## 4. Thiết kế đã triển khai

```text
obs, prev_action, prev_reward
       |                       EMA encoder
   online encoder                  |
       | h                         | h_bar
       +--> task action a0         |
       +--> latent perturbation --> bounded proposal a1
                                      |
       h và h_bar KHÔNG perturb ------+--> paired critic path checks
                                             |
                                    beta = accepted prefix
                                             |
                                  executed action a(beta)
```

### 4.1 Proposal có giới hạn độ lệch

Giữ `h = f(o, a_prev, r_prev)`, `h_bar = EMA(f)(...)` và `a0 = task(stopgrad(h))`.
TALP tạo `h' = stopgrad(h) + alpha*d`, với hướng d chuẩn hóa và alpha theo fragility hiện có.
Proposal thô vẫn phối hợp worldview action và candidate tốt nhất. Sau đó chiếu độ lệch về quả cầu RMS bán kính `action_radius` trong không gian action chuẩn hóa [-1,1].

Đây chỉ là **giới hạn khoảng cách với task action**, không chứng minh nằm trong support của dataset. Đặc biệt trong action 1D, chiếu cứng có thể triệt tiêu gradient khi proposal nằm ngoài bán kính; cần theo dõi và thử smooth constraint trong một thí nghiệm riêng, không thay sau khi nhìn test return.

### 4.2 Actor và direction được chấm trên trạng thái gốc

Với mỗi target critic i và representation z thuộc {h, h_bar}:

`g_i,z(a) = Qbar_i(stopgrad(z), a) - Qbar_i(stopgrad(z), stopgrad(a0))`.

Endpoint huấn luyện là `a_end = a0 + beta_max*(a1-a0)`.
Actor tối ưu `T * softplus(-min_i,z g_i,z(a_end)/T)` cộng regularizer gần task.

Direction loss so sánh action tạo từ perturbation với action tạo khi alpha=0, sử dụng cùng candidate signal và cùng critic/state. Decoder worldview trong riêng nhánh direction được dùng với weights detached, nên loss này chỉ cập nhật direction head. Actor loss chung vẫn có thể cập nhật worldview và direction. Tất cả policy objectives không cập nhật shared encoder hoặc online critic.

Legacy sign calibration được thay bằng consistency loss Smooth-L1 giữa paired gaps tại h và h_bar. Đây là consistency heuristic, không phải calibration có bảo đảm thống kê. Schema log vẫn giữ khóa `talp_sign` để tương thích, nhưng với transport nó chứa consistency loss; khóa `factual_consistency_loss` ghi rõ cùng đại lượng.

### 4.3 Prefix gate trên hành động được thực thi

Lấy grid `beta_j = j * beta_max / J`, j=0..J, mặc định J=4. Xét `a_j = a0 + beta_j*(a1-a0)`.

Đo increment cho **cùng một critic**:

`D_i,z,j = Qbar_i(z, a_j) - Qbar_i(z, a_(j-1))`.

Chấp nhận cạnh j khi mọi increment hữu hạn và `min_i,z D_i,z,j > path_margin * (beta_j-beta_(j-1))`. Chọn prefix liên tiếp dài nhất bắt đầu từ a0. Một cạnh không đạt sẽ chặn các cạnh sau; nếu cạnh đầu thất bại thì beta=0.

Ví dụ Q dọc grid là `[0, -1, 3]`: endpoint có vẻ tốt, nhưng prefix gate không vượt qua cạnh đầu đi xuống. Lưu ý môi trường chỉ thực thi điểm được chọn, không đi qua các điểm trung gian; do đó từ chối một “thung lũng” có thể **quá bảo thủ**, không tự động đúng hơn endpoint gate. Đây chính là điều cần kiểm chứng bằng ablation.

Trong transport, fragility điều khiển alpha; beta do prefix gate quyết định, **không còn** bằng fragility nhân evidence. `mix_evidence` còn được ghi để chẩn đoán legacy candidate, không được diễn giải là bằng chứng cho beta mới.

### 4.4 Mệnh đề nhỏ, không được nâng thành safety theorem

Với một critic cố định, nếu mọi cạnh 1..k vượt ngưỡng m*DeltaBeta thì cộng telescoping cho ta:

`Qbar_i(z,a_k) - Qbar_i(z,a0) > m*beta_k`.

Điều này chỉ đúng cho điểm grid của critic đó. Nó không bảo đảm Q thật, return thật, các điểm liên tục giữa grid, hay trạng thái chưa thấy. Nếu bổ sung một giả định ngoài code rằng sai số Q ở cả hai đầu không quá epsilon thì true gap ít nhất estimated gap trừ 2*epsilon. Code **không biết epsilon**, nên không có chứng nhận true improvement. Mệnh đề telescoping là tính chất sơ cấp, tự nó không phải đóng góp lý thuyết mới.

## 5. Các ablation và cách dùng

Training mặc định vẫn là `legacy`; phải chọn rõ `--method transport`. Checkpoint schema-2 cũ thiếu `method` được nạp về legacy, không bị diễn giải lại bằng thuật toán mới.

```powershell
python code/nghien_cuu_talp_mujoco.py selftest
python code/nghien_cuu_talp_mujoco.py train --method transport --steps 10000 --out logs/runs_talp_transport/model.pt
python code/nghien_cuu_talp_mujoco.py compare --checkpoint logs/runs_talp_transport/model.pt --episodes 100 --out logs/runs_talp_transport/comparison.json
```

`compare` dùng cùng danh sách environment seeds cho:

- `task`: beta=0; cùng encoder/task head của checkpoint, **không phải BC được train độc lập**.
- `mixed`: transport prefix gate.
- `fixed`: beta luôn beta_max, bỏ gate.
- `endpoint`: chọn điểm grid xa nhất có paired gap tốt so với a0, không yêu cầu prefix.
- `no_talp`: alpha=0, giữ candidate/decoder/gate. Đây là inference ablation; muốn xác định đóng góp khi học phải train lại không TALP.

Previous action trong input bước sau luôn là action thật đã thực thi. Bootstrap CI95 trong output được tính trên paired episode-return differences, chỉ phản ánh bất định episode của **một checkpoint**, không thay thế nhiều training seeds. Val không được sử dụng để chọn beta, không dùng rollout test để early-stop.

Chạy lại pilot cố định, thư mục mới để không ghi đè:

```powershell
python code/talp_transport_experiment.py --steps 800 --episodes 20 --seeds 7 17 27 --out logs/runs_talp_transport_pilot_repeat
```

## 6. Kết quả pilot thực tế

CPU, Torch 2.7.1+cpu, Minari 0.5.3, Gymnasium 1.2.3, MuJoCo 3.2.3. Cùng dataset 99,075 transitions, holdout 10% theo episode, hidden=128, batch=256, 800 optimizer steps, seed train 7/17/27. Mỗi policy được eval 20 episodes, seeds 1007..1026. Không tuning sau khi thấy return. Split khác nhau theo training seed, nhưng hai phương pháp trong cùng seed dùng cùng split.

| Policy | Seed 7 | Seed 17 | Seed 27 | Mean qua 3 seed |
|---|---:|---:|---:|---:|
| Legacy task-only | 136.85 | 128.55 | 109.15 | 124.85 |
| Legacy mixed | 117.30 | 91.75 | 109.35 | 106.13 |
| Transport task-only | 137.65 | 128.60 | 109.10 | 125.12 |
| Transport mixed | 137.65 | 97.25 | 109.10 | 114.67 |
| Transport fixed | 144.35 | 97.25 | 101.15 | 114.25 |
| Transport endpoint | 137.65 | 97.25 | 109.10 | 114.67 |
| Transport no-TALP | 137.65 | 112.80 | 109.10 | 119.85 |

Bằng chứng đầy đủ: `runs_talp_transport_pilot/report.json`, checkpoint và `.eval.json` theo từng seed. Pilot này chạy trước các chỉnh sửa chỉ về validation aggregation, kiểm tra lỗi và fallback NaN; không đổi công thức/action với dữ liệu hữu hạn. Không dùng pilot 800 steps để so trực tiếp với checkpoint Kaggle 10,000 steps đã báo return 121.28.

Diễn giải trung thực:

- Transport mixed cao hơn legacy mixed trong pilot (+8.53 mean), nhưng **thấp hơn task-only cùng checkpoint 10.45**. Chưa có kết luận vượt BC.
- Seed 7 gate đóng hoàn toàn trong rollout; kết quả bằng task-only không chứng minh TALP tạo cải thiện.
- Seed 17 gate mở beta=0.35 nhưng return giảm 31.35 so với task-only. Đây là ví dụ thực nghiệm cho việc các critic tương quan có thể cùng sai.
- Prefix và endpoint bằng nhau ở cả ba seed: pilot chưa chứng minh thành phần prefix có ích.
- No-TALP tốt hơn mixed ở seed 17; không có bằng chứng perturbation đã giúp ở pilot này.
- Chỉ ba seed, một task dễ, 800 steps: đây là kiểm tra giả thuyết và tìm lỗi, không phải benchmark xuất bản.

## 7. Hướng tiếp theo nếu muốn thành paper

Không thêm nhiều module chỉ để tăng độ phức tạp. Nút thắt hiện tại là **độ tin cậy của counterfactual action gaps**, không phải thiếu loss hoặc thiếu tên phương pháp.

1. Xác nhận phenomenon: cùng-state Q gap dương nhưng paired rollout delta âm xảy ra bao nhiêu, và có tương quan với representation disagreement/support distance không?
2. Train độc lập BC, TD3+BC, IQL hoặc ReBRAC với cùng dữ liệu/split/budget hợp lý. Thêm task-only là ablation, không gắn nhãn nó là baseline BC đầy đủ.
3. Train ablations riêng: không perturbation, không consistency, một anchor, endpoint gate, fixed mix, không action-radius. Chọn hyperparameters trên validation/protocol tách biệt, dùng eval seeds mới cho test cuối.
4. Chạy nhiều task và tối thiểu 5 training seeds nếu ngân sách cho phép; báo mean/std theo seed, paired deltas, fallback rate và compute cost.
5. Chỉ nghiên cứu confidence calibration khi có cơ chế kiểm chứng sai số phù hợp. Không gọi min ensemble là lower confidence bound có coverage nếu không chứng minh/đo coverage đó.

Tiêu chí dừng: nếu lợi ích chỉ do beta gần 0 hoặc prefix không hơn endpoint/task-only trên nhiều task, không tiếp tục bán câu chuyện “latent perturbation cải thiện policy”. Có thể viết negative-result/diagnostic study nếu xác định được failure mode có tính tổng quát, nhưng cần thêm thí nghiệm độc lập.

## 8. Audit code trong lượt này

Đã thêm test về gate từ chối thung lũng, critic bất đồng, NaN fallback, paired offset invariance, gradient isolation, giới hạn action, deterministic batch invariance và RNG không bị val thay đổi. Đã sửa aggregation agreement theo số mẫu confident, extrema val, phục hồi train/eval mode khi lỗi, abort khi gradient nonfinite lặp lại, và giữ full validation khi bước cuối bị skip.

Các diagnostic standard deviation vẫn được ghi rõ là trung bình có trọng số của batch standard deviations, không phải pooled population std. Checkpoint chỉ lưu cuối run; chưa có resume/early stopping. Không coi unit tests là bằng chứng RL effectiveness.

Kết quả kiểm tra cuối trên CPU: **20/20 selftests PASS**; smoke dữ liệu thật 10/10 optimizer steps, không skip, full val 217 transitions; nạp thành công checkpoint v1.2 sang mode legacy. Kiểm tra lại checkpoint transport seed 17 sau sửa audit cho return hai episode đầu giống hệt kết quả pilot. Chưa chạy CUDA hoặc trực tiếp trong kernel Kaggle. Log smoke và đối chứng cuối nằm ở `runs_talp_transport_audit/`.
