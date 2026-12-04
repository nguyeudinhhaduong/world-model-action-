# Tiền đăng ký: Chẩn đoán Locked-Bank Oracle trên checkpoint C11 v6 và Matched-Random Control — 04/12/2026

Trạng thái: LOCKED (04/12/2026, trước khi chạy probe trên checkpoint v6)
Liên kết ledger: Panel Registry block `16_810_000–16_810_019` ([EXPERIMENT_LEDGER.md](../EXPERIMENT_LEDGER.md))

## 1. Câu hỏi và loại nghiên cứu

- **Loại**: `analysis` (chẩn đoán trên development panel; tuyệt đối không dùng nhãn oracle để train hay tune; không chạm test panel `2_810_000+`).
- **Câu hỏi**: Trên các checkpoint **TALP-C11 v6** đã huấn luyện (8 training seed `501–508`), với cùng một trạng thái MuJoCo và cùng tập 16 hành động ứng viên đã khóa (`candidate bank` gồm `a_0 = BC head0`, đường nội suy tới proposal và nhiễu), thành phần nào khiến bộ chọn (selector) chọn sai hành động có lợi thế thực âm hoặc thua chính `proposal` / `BC`: lỗi dự đoán 1 bước của World Model hay lỗi ước lượng giá trị phần đuôi (Tail Critic, tách theo `duration` $\mu \varepsilon_L + \varepsilon_U$)?
- **Vì sao không trùng các dòng `REJECTED` trong ledger**: Vòng này **không** đề xuất hay đặt tên lại một heuristic penalty/gate mới như các dòng #1, #2, #4–#7, #14, #17. Đây là phép đo chẩn đoán đối xứng (1-step world error vs. tail critic error) kèm đối chứng random **khớp mức can thiệp thực tế và chuẩn nhiễu hành động** (`random_matched_uniform_p10`, `random_matched_norm_p10`) để tách riêng năng lực xếp hạng của selector khỏi hiệu ứng tần suất edit.

## 2. Giả thuyết bác bỏ được (Falsifiable Hypothesis H)

Trên bộ checkpoint v6 (`hopper-medium`, `hopper-expert`, `walker2d-medium`; tùy chọn mở rộng `halfcheetah-medium` / `ant-medium` nếu đủ runtime):

- **H1a (Thống trị của Tail Critic Error)**: Sai số lợi thế ghép cặp phần đuôi $|\Delta Q_{\text{realTail}} - \Delta Q_{\text{oracle}}|$ lớn hơn rõ rệt sai số dự đoán 1 bước của World Model $|\Delta Q_{\text{model}} - \Delta Q_{\text{realTail}}|$ trên các ứng viên không thuộc baseline (`k = 1..C-1`).
- **H1b (Cấu trúc sai số Duration vs. Centered-Return)**: Hai thành phần sai số quy đổi raw return $\mu \varepsilon_L$ (sai số độ dài sống sót) và $\varepsilon_U$ (sai số centered return) có tương quan/hiệp phương sai đáng đo được và ảnh hưởng trực tiếp tới tỷ lệ sai dấu (`sign error rate`) của paired advantage.
- **H1c (Giải thích tương phản `hopper-medium` vs. `hopper-expert`)**: Tỷ lệ chọn sai dấu (`false-positive edit rate`), `bank headroom` và `selector regret` phân biệt được hai kết quả closed-loop trái chiều giữa `hopper-medium` (nơi `proposal_p10` thắng `BC head0`) và `hopper-expert` (nơi `guard_p10` và `proposal_p10` đều thua `BC`).
- **Bác bỏ H1 nếu**: Khi giữ cố định cùng `candidate bank` và ghép cặp cùng `training seed`: (i) sai số tail critic không vượt sai số world 1 bước, hoặc (ii) các chỉ số ranking/regret/sign-error và headroom của bank không phân biệt được chiều thắng/thua giữa `hopper-medium` và `hopper-expert`, hoặc (iii) trong closed-loop, các selector hiện có không khác biệt đáng kể so với `random_matched_uniform_p10` / `random_matched_norm_p10` sau khi đã khớp tỷ lệ edit và độ lớn nhiễu hành động.

## 3. Giải thích thay thế và control

| Giải thích thay thế | Control loại trừ | Mode / Thiết lập |
|---|---|---|
| Bank vốn không có hành động tốt hơn BC (`bank thiếu headroom`) | Báo `bank_headroom = max(0, max_k ΔQ_oracle)` và `positive_candidate_fraction` tách riêng với `regret` của selector | Tất cả stage `early/mid/late` |
| Sai lệch do so khác tần suất edit (`8.26%` vs `4.59%` ở pilot trước) | `random_matched_uniform_p10` và `random_matched_norm_p10` từ **cùng candidate bank**, khớp tỷ lệ edit và chuẩn $L_2$ perturbation | Closed-loop cùng panel `16_810_000+` |
| Do `proposal` tự nó đủ tốt hoặc vượt khỏi bank | Khóa `proposal` (`beta = 1.0`, chỉ số `k = 4`) trong cùng bank và so với `direct_q`, `model_mean`, `guard`, `world_critic_joint` | So cùng bank trên mọi snapshot |
| Do world × critic dispersion chỉ đo spread theo world | `world_critic_joint` (joint mean - kappa * std trên toàn bộ `E × 2` tổ hợp world × critic) | Control trong cùng probe |
| Lệch theo giai đoạn trajectory (sớm vs gần ngã) | Phân tầng theo 3 mốc cố định trước khi xem oracle: `early (t=20)`, `mid (t=150)`, `late (t=350)` | Snapshot phân tầng trên các episode còn sống |

## 4. Prior art gần nhất

| Nguồn | Cơ chế đã có | Khác biệt / Phạm vi kiểm chứng của vòng này |
|---|---|---|
| [Decoupling Policy Extraction (2026)](https://arxiv.org/abs/2608.20909) | Reranking ứng viên từ frozen BC, random candidate control | Phân rã định lượng `1-step world error` vs `tail critic error` ($\Delta Q_{\text{model}} - \Delta Q_{\text{realTail}} + \Delta Q_{\text{realTail}} - \Delta Q_{\text{oracle}}$) theo stage và duration components |
| [Value Learning Bottleneck (Park et al., NeurIPS 2024)](https://proceedings.neurips.cc/paper_files/paper/2024/hash/8ffb4e3118280a66b192b6f06e0e2596-Abstract-Conference.html) | Phân tích bottleneck giữa value, extraction, generalization | Tập trung cụ thể vào **paired counterfactual ranking error** quanh frozen BC và tương quan $\mu \varepsilon_L + \varepsilon_U$ dưới ngân sách edit |
| [MOBILE (ICML 2023)](https://proceedings.mlr.press/v202/sun23q.html) / [BCOL (NeurIPS 2023)](https://proceedings.nips.cc/paper_files/paper/2023/file/121db870b0470dd63bb5bc59c724275a-Paper-Conference.pdf) | Model-Bellman uncertainty và counterfactual budget | Không claim novelty heuristic guard; kiểm tra xem uncertainty hiện hành có dự đoán đúng thứ hạng phản thực không |

Mức novelty hiện tại: **analysis diagnostic** (không claim method mới ở vòng này).

## 5. Thiết kế

- **Code & Runner**:
  - Frozen source v6: `src/car_rl/talp_c11_kaggle.py` (không sửa đổi code huấn luyện/checkpoint; kiểm khớp SHA-256 `talp_c11_source.py` khi nạp checkpoint).
  - Pure-NumPy metrics & matched-random core: `src/car_rl/ranking_metrics.py`, `src/car_rl/matched_random.py`.
  - Probe & Kaggle wrapper: `src/car_rl/oracle_probe_v6.py`, `kaggle/run_oracle_probe_v6.py`.
- **Dataset ưu tiên**: `hopper-medium`, `hopper-expert`, `walker2d-medium` (tùy chọn bổ sung `halfcheetah-medium` / `ant-medium` nếu sẵn checkpoint v6 và đủ thời gian).
- **Training seeds**: 8 seed từ checkpoint v6 (`501, 502, 503, 504, 505, 506, 507, 508`). Đơn vị thống kê là **training seed**.
- **Reset panel**: **`16_810_000–16_810_019`** (20 development resets mới, đăng ký trong `EXPERIMENT_LEDGER.md`; mặc định probe nhanh `5` resets × `3` stages = `15` snapshot/seed, cấu hình mở rộng tới `20` resets; tuyệt đối không chạm test panel `2_810_000+`).
- **Stage cố định trước khi xem oracle**: `t = 20` (`early`), `t = 150` (`mid`), `t = 350` (`late`) (ghi rõ lý do nếu episode đã kết thúc trước `t` thì bỏ qua snapshot đó thay vì thay bằng state khác).
- **Kiểm tra khôi phục vật lý**: Bắt buộc chạy replay bitwise check (`restore` + `step(a_0)` lặp lại 2 lần khớp tuyệt đối observation, reward, terminated, truncated) trước khi thu thập branch.
- **Selectors được chấm trên cùng candidate bank đã khóa**:
  - `direct_q` (critic mean)
  - `proposal` (ứng viên cố định tại `proposal_index = 4`, $\beta = 1.0$)
  - `model_mean` (mean paired world+tail score)
  - `guard` (`mean - kappa * std` theo world members)
  - `world_critic_joint` (joint `mean - kappa * std` trên tất cả `E × 2` world × critic members)
  - `random_bank` (kỳ vọng giải tích trên `1..C-1` và 1 lượt bốc mẫu seeded)
  - `oracle_best` (trần trên của bank)
- **Closed-loop controls (tùy chọn `--run-closed-loop-matched-random`)**: `task`, `bc_ensemble`, `proposal_p10`, `guard_p10`, `random_matched_uniform_p10`, `random_matched_norm_p10` trên cùng reset panel `16_810_000+`.
- **Nơi chạy**: Kaggle GPU/CPU (checkpoint v6 + Minari corpus nằm trên Kaggle; local chạy unit test + `--dry-run-plan`).
- **Output dir mới**: `/kaggle/working/car_rl_oracle_probe_v6/` (hoặc `experiments/logs/car_rl_oracle_probe_v6_20261204/`).

## 6. Phân tích đã định trước

- **Primary metric (diagnostic)**: Mean **true paired advantage** $\Delta Q_{\text{oracle}}(s, a_{\text{sel}})$ trên các snapshot sống, tổng hợp theo trung bình **từng training seed** rồi tính bootstrap CI 95% (20.000 resamples).
- **Secondary metrics**:
  - `bank_headroom`, `positive_candidate_fraction`, `regret`, `false_positive_rate`, `sign_error_rate`, `spearman_rho`, `edit_rate`.
  - Phân rã sai số ghép cặp: `world_err = ΔQ_model - ΔQ_realTail` và `tail_err = ΔQ_realTail - ΔQ_oracle` (báo signed mean, MAE, RMSE, `error_covariance`, `error_pearson_r`, `tail_to_world_rmse_ratio`).
  - Phân rã `duration`: `μ ε_L` và `ε_U` (báo signed mean, RMSE, covariance, correlation).
  - Audit khớp coverage cho closed-loop controls (`coverage_matched`, `norm_matched`, chênh edit rate và tỷ số chuẩn $L_2$).

## 7. Quy tắc quyết định

- **Đi theo hướng Analysis Paper (GO Analysis)** nếu: (1) replay khôi phục physics pass bitwise; (2) hiện tượng phân rã lỗi (ví dụ tỷ số `tail_rmse / world_rmse` hoặc sai dấu lợi thế & regret) tái lập ổn định trên nhiều dataset và phân tầng stage, đồng thời giải thích được tương phản giữa `hopper-medium` và `hopper-expert`.
- **Mở nhánh Method Candidate mới (chỉ sau Analysis)** nếu: chẩn đoán chỉ ra một biến quan sát được thuần từ dữ liệu offline (không dùng oracle label) có thể cải thiện dự báo thứ hạng và vượt các đối chứng `BC ensemble`, `direct_q`, `proposal` và `random_matched_*` ở cùng mức can thiệp — khi đó lập preregistration riêng trước khi thử trên test panel mới.
- **KILL claim Method** nếu: cả `bank_headroom` lẫn selector ranking đều cho thấy lỗi không xuất phát từ xếp hạng có thể sửa được bằng dữ liệu offline, hoặc mọi selector không vượt được `random_matched_*` sau khi ghép coverage & perturbation scale → ghi nhận kết quả âm định lượng làm đóng góp phân tích, không xoay tên penalty cũ.

## 8. Sửa đổi sau khi xem dữ liệu

(Trống — khóa trước khi chạy probe v6.)
