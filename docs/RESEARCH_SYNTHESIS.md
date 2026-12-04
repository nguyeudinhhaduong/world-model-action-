# Tổng hợp Nghiên cứu CAR-RL (*Counterfactual Action Ranking in Offline RL*)

*Tổng hợp & chắt lọc từ toàn bộ báo cáo giai đoạn 09–12/2026 (bản gốc từng ngày được lưu tại [archive/historical_docs/reports/](../archive/historical_docs/reports/)).*

---

## 1. Ý tưởng gốc & Bài toán nghiên cứu

### Động lực & Thế tiến thoái lưỡng nan của Offline RL
Trong **Offline Continuous Control** (học từ dữ liệu thu sẵn trên **Minari**, đánh giá trên **MuJoCo**: `Hopper`, `Walker2d`, `HalfCheetah`, `Ant`), agent không được tương tác thật trong quá trình train:
- **Behavior Cloning (BC)** bám sát dữ liệu nên ổn định, ít sập, nhưng bị giới hạn bởi chất lượng dữ liệu gốc.
- **Tối ưu trực tiếp theo Q / World Model** dễ chọn hành động ngoài phân phối dữ liệu (**OOD overestimation**), dẫn đến ngã hoặc sụp return khi chạy thật.

Hướng tiếp cận của dự án là giữ một **policy tham chiếu ổn định** (`BC head0`) làm mặc định $a_0$, còn nhánh **World Model + Critic** chỉ thực hiện **sửa hành động có điều kiện (selective action repair)** trong ngân sách can thiệp tối đa 10% độ dài trajectory (`p10`).

### Phép phân rã sai số trung tâm (CAR-RL)
Tại cùng một trạng thái MuJoCo $s$ với horizon còn lại $\tau$ và tập 16 ứng viên đã khóa $\{a_0, a_1, \dots, a_{C-1}\}$ (với $a_0 = \pi_0(s)$ là BC `head0`), mọi dự đoán chênh lệch lợi thế $\Delta Q = Q(s, a) - Q(s, a_0)$ phân rã chính xác thành:

$$\Delta Q_{\text{model}} - \Delta Q_{\text{oracle}} = \underbrace{(\Delta Q_{\text{model}} - \Delta Q_{\text{realTail}})}_{\text{1-step world model error}} + \underbrace{(\Delta Q_{\text{realTail}} - \Delta Q_{\text{oracle}})}_{\text{tail critic error}}$$

Với biến thể `duration` ($Q_{\text{raw}} = \mu_{\text{raw}} L + v_s U$), sai số quy đổi raw return của phần đuôi tách tiếp thành $\varepsilon_A = \mu_{\text{raw}} \varepsilon_L + v_s \varepsilon_U$ (sai số thời gian sống sót vs. sai số centered return).

---

## 2. Bằng chứng thực nghiệm đã kiểm chứng

### Tổng quan các cột mốc

| Giai đoạn | Triển khai & Kiểm chứng | Kết luận chính | Lưu trữ |
|---|---|---|---|
| **Parallel World RL** | Pipeline BabyAI KeyCorridor, BC + dự báo offline, A2C online, SDO | Audit seed 0 (20 resets): SDO `0,6427` vs policy-only `0,4810`; CI bootstrap theo episode chứa 0 | [archive/parallel_world_rl/](../archive/parallel_world_rl/) |
| **TALP-10 PRO v2.2** | Sửa data leakage cũ (train-only scaler, episode-group split), thêm FQE | Pilot 4 medium × 3 seed: CI `guard vs task` chứa 0; Paired Bellman defect thua random trên HalfCheetah | [archive/legacy_talp10/](../archive/legacy_talp10/) |
| **TALP-C11 v6 (GPU)** | Runner Kaggle standalone 1 file (`talp_c11_kaggle.py`), duration critic `Q=μL+U`, 8 seed × 100 reset | **24.000 rollouts** trên 5 dataset hoàn tất + khớp audit SHA-256 (`raw_seed_analysis.json`) | [archive/c11_v6_baseline/](../archive/c11_v6_baseline/) |
| **Pilot Factual-TD** | Hiệu chỉnh score gate trên offline validation group-heldout (checkpoint v6) | **2.240 rollouts** trên `hopper-medium` & `hopper-expert`; không vượt cả `task` & `bc_ensemble` → **NO-GO cho full** | [archive/c11_v6_baseline/](../archive/c11_v6_baseline/) |

### Kết quả GPU v6 (24.000 rollouts development)
Chênh lệch **raw return**, ghép cặp theo reset trong cùng training seed, khoảng 95% lấy từ bootstrap của **8 training-seed means** (`501–508`):

| Dataset | Proposal − BC head0 | Guard − Proposal | Guard − BC ensemble |
|---|---:|---:|---:|
| `Hopper-simple` | −1,0 [−5,8; 3,3] | −10,4 [−34,1; 4,7] | −14,9 [−35,1; 2,4] |
| `Hopper-medium` | **+315,7 [141,5; 517,0]** (8/8 seed) | −12,1 [−88,1; 63,5] | +273,5 [−139,0; 618,5] |
| `Hopper-expert` | −135,2 [−253,5; −24,1] | −256,7 [−506,5; −65,5] | −497,4 [−796,3; −228,0] |
| `Walker2d-simple` | −0,7 [−12,7; 11,3] | −11,7 [−36,0; 4,7] | −12,5 [−47,9; 11,9] |
| `Walker2d-medium` | +12,9 [−19,9; 47,0] | −37,1 [−55,0; −20,0] | −72,1 [−94,8; −49,4] |

### Kết quả Pilot Factual-TD (2.240 rollouts — NO-GO)

| Dataset | Gate − Task | Gate − BC ensemble | Gate − Proposal | Gate − Random-half |
|---|---:|---:|---:|---:|
| `Hopper-medium` | +416,2 [199,6; 643,1] | +358,3 [−93,7; 767,7] | +4,3 [−38,5; 36,7] | +281,8 [112,0; 445,3] |
| `Hopper-expert` | −114,9 [−289,6; 13,4] | −131,6 [−332,6; 47,3] | +72,6 [19,5; 126,6] | +1,0 [−87,5; 108,7] |

> [!WARNING]
> **Nhiễu do chưa khớp coverage:** Trên `Hopper-expert`, tỷ lệ edit thực tế của `calibrated_p10` là **8,26%** so với `random-half` **4,59%**. Do đó đối chứng random cũ gộp lẫn hiệu ứng mức can thiệp; cần dùng `random_matched_uniform_p10` và `random_matched_norm_p10` trong [src/matched_random.py](../src/matched_random.py).

![So sánh paired raw return của C11 guard và gate hiệu chỉnh, cùng khoảng bootstrap 95% theo training seed](figures/c11-paired-returns.png)

---

## 3. Cơ chế đã bác bỏ & Bài học cốt lõi (Không lặp lại)

1. **≥ 9 biến thể selection tại inference đã thất bại** (`TALP-Transport gate`, `Closure mixed`, `Held-out verifier`, `Crossfit-weighted BC`, `Realized error budget`, `Closed-loop done head`, `Paired Bellman defect symmetric penalty`, `MC init` trong C11). Mọi cơ chế mới thuộc họ này phải giải thích cơ chế khác biệt rõ ràng và thắng `random_matched` cùng actual coverage.
2. **Nút thắt đo được là Value/Tail Ranking, không phải 1-step World RMSE**: Oracle sơ bộ v4 (12 states) và residual transport (34 states) cho thấy sai số tail critic áp đảo sai số world model 1 bước (56–146 lần trên Walker/Ant).
3. **Bellman loss nhỏ & Factual MSE nhỏ ≠ Action Ranking đúng**: Factual TD không đánh giá đúng counterfactual advantage ngoài support dữ liệu.
4. **Baseline yếu tạo headroom giả**: Luôn so với cả `BC head0` mạnh và `BC ensemble` mạnh; đặt tên `p10` không bảo đảm actual coverage khớp nhau.

---

## 4. Định vị Prior Art gần nhất

| Công trình | Tiền lệ đã có | Khoảng trống cần chứng minh cho CAR-RL |
|---|---|---|
| [Decoupling Policy Extraction (2026)](https://arxiv.org/abs/2608.20909) · [Offline RL Without OPE](https://arxiv.org/abs/2106.08909) | Reranking ứng viên quanh behavior policy, random control | Phân rã lỗi `1-step world` vs `tail critic` theo stage & duration covariance trên paired counterfactual bank |
| [ARMOR (NeurIPS 2023)](https://papers.neurips.cc/paper_files/paper/2023/hash/0429ececfb199efc93182990169e73bb-Abstract-Conference.html) · [BCOL (NeurIPS 2023)](https://papers.nips.cc/paper_files/paper/2023/hash/121db870b0470dd63bb5bc59c724275a-Abstract-Conference.html) | Relative robust improvement và counterfactual edit budget | Guard C11 là heuristic inference, không gán guarantee của ARMOR/BCOL; ưu tiên chẩn đoán vì sao ranking sai |
| [MOBILE (ICML 2023)](https://proceedings.mlr.press/v202/sun23q.html) · [Bellman Calibration](https://arxiv.org/abs/2512.23694) | Model-Bellman inconsistency & calibration | Kiểm riêng sai số *paired advantage* ngoài support thay vì factual TD MSE |
| [Successor Features](https://arxiv.org/abs/1606.05312) · [Reward Centering](https://arxiv.org/abs/2405.09999) · [Cal-QL](https://arxiv.org/abs/2303.05479) | Return decomposition & reward centering | Duration critic $Q = \mu L + U$ là parameterization tương đương objective gốc, cần đo xem có giúp ranking hay không |
| [Value Learning Bottleneck (NeurIPS 2024)](https://proceedings.neurips.cc/paper_files/paper/2024/hash/8ffb4e3118280a66b192b6f06e0e2596-Abstract-Conference.html) · [RankQ (2026)](https://arxiv.org/abs/2605.11151) | Phân tách bottleneck value/extraction & action ranking | Tiên đoán định lượng regret và false-positive edit rate giữa miền có/không cải thiện (`hopper-medium` vs `hopper-expert`) |
| [FQL (ICML 2025)](https://proceedings.mlr.press/v267/park25f.html) · [GFP (ICLR 2026)](https://proceedings.iclr.cc/paper_files/paper/2026/hash/33f131b806a93d376cf0ce1a456464bb-Abstract-Conference.html) | SOTA offline RL mạnh trên Minari | Baseline xác nhận bắt buộc ở vòng cuối nếu phát triển method (cùng corpus, protocol và compute) |

---

## 5. Hướng đi tiếp theo (Pipeline mới)

Ưu tiên #1 đang triển khai trong [PREREG_CAR_RL_V6_ORACLE_DIAGNOSTIC_20261204.md](prereg/PREREG_CAR_RL_V6_ORACLE_DIAGNOSTIC_20261204.md):
1. Chạy [src/oracle_probe_v6.py](../src/oracle_probe_v6.py) (qua [kaggle/run_oracle_probe_v6.py](../kaggle/run_oracle_probe_v6.py)) trên bộ checkpoint v6 (`hopper-medium`, `hopper-expert`, `walker2d-medium`) tại panel development mới `16_810_000–16_810_019`, phân tầng theo `early (t=20)`, `mid (t=150)`, `late (t=350)`.
2. Tách rõ **bank headroom** khỏi **selector regret**, đo tương quan $(\text{world\_err}, \text{tail\_err})$ và $(\mu \varepsilon_L, v_s \varepsilon_U)$, và so với `random_matched_uniform_p10` / `random_matched_norm_p10`.
3. **Cổng quyết định**:
   - **Analysis Paper** *(ưu tiên hiện tại)*: Nếu chứng minh tái lập nguyên nhân thất bại xếp hạng phản thực và sự đối nghịch `hopper-medium` vs `hopper-expert` sau khi đã khóa bank & coverage.
   - **Method Paper**: Chỉ mở nhánh thuật toán mới (thuần offline, không dùng nhãn oracle để train) nếu phát hiện tín hiệu thắng chắc chắn `BC ensemble`, `proposal`, `direct-Q` và `random_matched_*`, sau đó mới đánh giá trên test panel `2_810_000+` cùng `FQL`/`GFP`.
