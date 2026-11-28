# Kế hoạch benchmark cho paper World Model RL

Ngày lập kế hoạch: 2026-09-13  
Phạm vi hiện tại: **Pairwise Decision World Model / selective policy improvement**

> Cập nhật định hướng: sau khi đối chiếu các công trình tháng 8/2026, xem
> [hướng nghiên cứu v3 cho ICML](ICML_SOTA_NOVELTY_V3.md). Kế hoạch benchmark
> trong tài liệu này vẫn dùng được, nhưng action-gap representation không còn là
> novelty trung tâm an toàn.

## 1. Kết luận thực dụng

Một kết quả chỉ trên `BabyAI-KeyCorridorS3R3-v0` phù hợp để trình bày như pilot,
nhưng chưa đủ mạnh cho claim tổng quát về world-model RL. Gói thí nghiệm tối thiểu
có sức thuyết phục nên gồm:

1. **12 tác vụ BabyAI/MiniGrid** để kiểm tra độ khó, sparse reward và memory;
2. **5–6 tác vụ POMDP** từ POBAX để kiểm tra partial observability có kiểm soát;
3. **5–10 training seeds**, cùng ngân sách và cùng evaluation seeds;
4. các baseline có cùng kiến trúc, cùng quyền truy cập simulator và cùng compute;
5. đánh giá trực tiếp **action-gap quality**, bên cạnh return và success rate.

Nếu nhắm workshop, CoLLAs hoặc TMLR với một claim hẹp, BabyAI cộng POBAX có thể
đủ nếu thí nghiệm sâu. Nếu nhắm ICML, NeurIPS hoặc ICLR và muốn claim vượt khỏi
symbolic gridworld, nên bổ sung **Atari 100K đủ 26 games** sau khi phương pháp đã
ổn định trên hai nhóm đầu.

## 2. Benchmark chính: BabyAI/MiniGrid

### Danh sách đề xuất

| Nhóm | Environment |
|---|---|
| KeyCorridor tăng độ khó | `KeyCorridorS3R1`, `S3R2`, `S3R3`, `S4R3`, `S5R3`, `S6R3` |
| Nhiễu và vật cản | `ObstructedMaze-1Dl`, `ObstructedMaze-2Dlh`, `ObstructedMaze-2Dlhb` |
| Memory và ngoại suy | `MemoryS11`, `MemoryS13Random`, `MemoryS17Random` |
| Mở rộng tùy chọn | `UnlockPickup`, `BlockedUnlockPickup` |

Nhóm này kiểm tra ba claim cụ thể: sample efficiency theo độ khó, sparse-reward
exploration và khả năng dùng history khi observation hiện tại không đủ.

### Protocol

- Train riêng trên từng environment; chưa dùng multitask training trong bảng chính.
- Khóa một bộ hyperparameter chung sau khi tune trên validation tasks.
- Vẽ learning curve tại `20k`, `50k`, `100k`, `250k`, `500k` environment steps.
- Chạy **10 seeds cho S3R3**, ít nhất **5 seeds cho các environment còn lại**.
- Đánh giá 500 episodes cho mỗi checkpoint bằng matched environment seeds.
- Tính mọi bước của nhánh counterfactual trong tổng simulator-interaction budget.
- Công bố cả mean, median/IQM, interval và toàn bộ seed failures.

Mốc kiểm tra nội bộ hợp lý cho S3R3 là success rate ít nhất 90%, mean return ít
nhất 0.80, và paired return delta của `pairwise_sdo` so với
`pairwise_query_control` có CI 95% nằm trên 0. Đây là tiêu chí go/no-go nội bộ,
không phải ngưỡng chính thức của benchmark.

## 3. Benchmark POMDP có kiểm soát

Ưu tiên **POBAX** và chọn 5–6 tác vụ đại diện cho:

- state aliasing;
- delayed observations;
- localization hoặc mapping;
- object tracking;
- long-term memory;
- noisy hoặc missing observations.

Nếu tích hợp POBAX khó, dùng **POPGym** làm phương án thay thế. POPGym cung cấp
nhiều environment có yêu cầu memory rõ và tập baseline memory model phù hợp để
so sánh recurrent representation.

Các mô hình phải so sánh trên cùng observation, capacity và budget:

1. feedforward policy;
2. GRU policy;
3. GRU cộng uncoupled world head;
4. naive actor–world KL;
5. SDO không có paired simulator labels;
6. query-matched control;
7. pairwise SDO.

Nếu phương pháp chỉ thắng trên KeyCorridor nhưng không cải thiện các POMDP khác,
paper nên giới hạn claim vào sparse-reward navigation thay vì world-model RL nói
chung.

## 4. Benchmark ngoài gridworld

### Atari 100K

Atari 100K là lựa chọn ưu tiên khi cần chứng minh phương pháp hoạt động với pixel
observations và discrete actions. ALE có cơ chế clone/restore state, phù hợp với
paired first-action queries.

- Dùng 5 games để debug implementation.
- Bảng kết quả chính dùng đủ 26 games của protocol Atari 100K.
- Báo cáo human-normalized IQM, median, mean, optimality gap, probability of
  improvement và stratified-bootstrap CI 95%.
- So sánh với các kết quả world-model mạnh theo đúng protocol và frame budget;
  không trộn số liệu từ protocol khác nhau.

### DeepMind Control Suite

Chỉ thêm DMControl nếu paper có claim về continuous control hoặc dynamics shift.
Một tập nhỏ có thể gồm:

- `cartpole-swingup`;
- `walker-walk`, `walker-run`;
- `cheetah-run`;
- `hopper-hop`;
- `finger-spin`.

Đánh giá ngoại suy theo gravity, body mass, friction và actuator strength. Code
hiện tại liệt kê action bằng `torch.arange(action_dim)`, nên chưa áp dụng được cho
continuous actions. Cần thiết kế cách chọn cặp action, chẳng hạn sampled candidate
sets quanh action của reference policy, trước khi chạy DMControl.

### D4RL hoặc offline RL

Chỉ dùng D4RL nếu paper chuyển trọng tâm sang **offline model-based RL**. Khi đó
cần benchmark chuẩn trên MuJoCo/AntMaze, đối chiếu các phương pháp offline MBRL,
và đo uncertainty dưới dataset shift. Expert-only BabyAI demonstrations hiện tại
không đủ để xác nhận thứ hạng counterfactual của các action ngoài support.

## 5. Baseline bắt buộc

| Baseline | Câu hỏi kiểm chứng |
|---|---|
| BC-only | Offline demonstrations tự thân đạt mức nào? |
| Recurrent PPO/A2C | World head có thật sự cần thiết? |
| BC → recurrent PPO/A2C | Lợi ích có chỉ đến từ pretraining? |
| Uncoupled world head | Auxiliary prediction loss có đủ không? |
| Naive actor–world KL | Selective update có tốt hơn coupling trực tiếp? |
| Uncertainty-gated KL | Lợi ích đến từ gate hay từ action-gap objective? |
| SDO không paired queries | Ensemble factual data tự thân có đủ không? |
| `pairwise_query_control` | Cùng quyền query nhưng không dùng gap loss |
| `pairwise_sdo` | Phương pháp đầy đủ |
| Oracle gap, trên subset | Upper bound khi biết action ordering đúng |

Khi mở rộng Atari hoặc continuous control, nên thêm một implementation chuẩn của
DreamerV3 hoặc một baseline world-model mạnh tương ứng. Với BabyAI, GoBI/RIDE là
đối chứng exploration hữu ích. Một value-equivalent model là đối chứng gần với
claim “decision-equivalent”.

## 6. Chỉ số cần báo cáo

### Policy performance

- success rate;
- mean return và return IQM;
- steps-to-success;
- area under the learning curve;
- simulator interactions để đạt 80%, 90% và 95% success;
- wall-clock, GPU type, peak memory và tổng environment/counterfactual steps.

### World-model quality

- one-step reward RMSE, done BCE/Brier và latent error;
- multi-step prediction tại horizon 1, 5, 10, 25, 50;
- action-gap RMSE;
- pairwise sign accuracy;
- precision của các gap được nhận là positive;
- coverage và calibration của empirical lower bounds;
- tương quan giữa uncertainty và absolute action-gap error.

Một world model có one-step loss tốt chưa chắc giúp policy. Vì vậy action-gap
metrics và downstream return phải xuất hiện cùng nhau trong bảng hoặc figure.

### Thống kê

- Training seed là đơn vị lặp độc lập.
- Dùng paired environment seeds giữa các method.
- Báo 95% bootstrap confidence intervals và paired deltas.
- Với nhiều environment, dùng RLiable: IQM, optimality gap và probability of
  improvement.
- Không chọn checkpoint hoặc hyperparameter bằng test return.

## 7. Ablation cho causal story

Các ablation cần tách đúng nguồn cải thiện:

1. cùng paired-query access nhưng bỏ gap loss;
2. gap loss nhưng bỏ probability transport;
3. transport nhưng bỏ uncertainty filtering;
4. một world head so với ensemble;
5. shared data so với episode bootstrap;
6. frozen reference so với moving reference;
7. sweep `gap_weight`, `sdo_rho`, `sdo_beta`;
8. sweep query rate và rollout horizon dưới cùng total interaction budget.

## 8. Việc phải sửa trước khi chạy chiến dịch lớn

### Gradient qua predicted next hidden

Trong `paired_gap_supervision_loss`, đoạn sau chặn gradient từ continuation value
về `members["next_hidden"]`:

```python
with torch.no_grad():
    continuation = reference_model.target_critic(members["next_hidden"])
```

Các parameter của reference model đã được freeze. Nên bỏ `torch.no_grad()` ở phép
tính này để gradient đi qua input của frozen critic vào world next-hidden output.

### Công bằng về paired-query budget

Bernoulli sampling theo `gap_query_rate` tạo số query và branch steps khác nhau
giữa method/seed. Bảng chính nên dùng fixed quota theo seed hoặc dừng từng run tại
cùng tổng branch-step budget. Báo riêng:

- main environment steps;
- counterfactual branch steps;
- paired queries;
- optimizer updates;
- demonstration replay transitions.

### Auxiliary benchmark chưa nối vào training

Code đã tạo Memory và CartPole data nhưng evaluator hiện ghi rõ
`observation_shift=False` và `physics_shift=False`. `VectorObservationEncoder` cũng
chưa được nối vào training loop riêng. Không dùng hai nhóm dữ liệu phụ làm bằng
chứng cho observation/dynamics generalization trước khi có trainer, checkpoint và
evaluation protocol tương ứng.

## 9. Trình tự chạy đề xuất

### Phase 1 — kiểm tra implementation

- 12 BabyAI tasks × 2 seeds;
- budget nhỏ;
- kiểm tra gradient, exact budget, checkpoint và metric output.

### Phase 2 — chọn thiết kế

- 6 BabyAI tasks đại diện × 5 seeds;
- tune chỉ bằng validation;
- chốt architecture, query rate, horizon và SDO parameters.

### Phase 3 — bảng BabyAI chính

- khóa toàn bộ hyperparameter;
- 12 tasks × 5–10 seeds;
- chạy learning curves và toàn bộ ablation cốt lõi.

### Phase 4 — POMDP generalization

- 5–6 POBAX tasks × ít nhất 5 seeds;
- dùng cùng protocol thống kê;
- thêm memory baselines phù hợp.

### Phase 5 — mở rộng quy mô

- port sang Atari 100K;
- debug trên 5 games;
- chỉ chạy đủ 26 games khi paired SDO đã nhất quán ở Phase 3–4.

## 10. Ma trận claim và bằng chứng

| Claim dự kiến | Bằng chứng tối thiểu |
|---|---|
| Pairwise action-gap supervision cải thiện policy | `pairwise_sdo` thắng query-matched control với paired CI |
| Selective transport quan trọng | thắng gap-loss-only và ungated transport |
| Hiệu quả trong sparse reward | nhiều KeyCorridor/ObstructedMaze tasks và learning-curve AUC |
| Hoạt động dưới partial observability | nhiều POBAX/POPGym tasks, thắng GRU controls |
| Tổng quát ngoài symbolic grid | Atari 100K đủ protocol |
| Thích nghi dynamics shift | DMControl parameter shifts với continuous-action extension |

## 11. Tài liệu tham khảo cho thiết kế benchmark

- [Go Beyond Imagination: Maximizing Episodic Reachability with World Models (GoBI)](https://arxiv.org/abs/2308.13661)
- [POBAX: A Benchmark for General Memory-Based Control](https://arxiv.org/abs/2508.00046)
- [POPGym: Benchmarking Partially Observable Reinforcement Learning](https://arxiv.org/abs/2303.01859)
- [Mastering Diverse Control Tasks through World Models (DreamerV3)](https://doi.org/10.1038/s41586-025-08744-2)
- [Deep Reinforcement Learning at the Edge of the Statistical Precipice (RLiable)](https://arxiv.org/abs/2108.13264)
- [TD-MPC2: Scalable, Robust World Models for Continuous Control](https://arxiv.org/abs/2310.16828)
- [Learning Equilibrium Models (LEQ)](https://arxiv.org/abs/2407.00699)
- [Bayes-Adaptive Offline Model-Based Reinforcement Learning](https://arxiv.org/abs/2410.11234)
- [Minimal Value-Equivalent Partial Models](https://proceedings.mlr.press/v232/alver23a.html)
- [MiniGrid BabyAI KeyCorridor documentation](https://minigrid.farama.org/environments/babyai/KeyCorridor/)
