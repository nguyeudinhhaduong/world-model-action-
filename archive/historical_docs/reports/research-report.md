# Báo cáo nghiên cứu CAR-RL (World Model Action)

*Cập nhật ngày 28/11/2026 (cấu trúc đường dẫn cập nhật ngày 04/12/2026).*

TALP-C11 đã có pipeline từ dữ liệu Minari tới đánh giá action selection trên MuJoCo, kèm source snapshot và raw returns theo seed. Kết quả mạnh nhất là proposal trên Hopper-medium so với BC head0. Bằng chứng hiện có chưa đủ để xác nhận world-model guard cải thiện ổn định so với proposal trực tiếp và BC ensemble. Hướng nghiên cứu khả thi nhất (CAR-RL) là đo được khi nào và vì sao mô hình xếp sai action trong cùng candidate bank.

## Tiến độ và bằng chứng

| Giai đoạn | Đã triển khai và kiểm tra | Kết quả thực nghiệm |
|---|---|---|
| Parallel World RL | Pipeline lưu episode và split của BabyAI KeyCorridor, BC và dự báo offline, recurrent A2C online và đối chứng policy-only, coupling và SDO. | Audit seed 0 trên 20 reset ghép cặp cho return SDO 0,6427 và policy-only 0,4810. Khoảng bootstrap theo episode cho delta chứa 0 và chỉ phản ánh một checkpoint mỗi mode. [Audit và mã legacy](../archive/legacy_parallel_world_rl/runs/kaggle_v2_smoke/package/ICML_LOG_AUDIT_AND_V2.md) |
| TALP-10 PRO | Sửa preprocessing dùng toàn corpus ở runner cũ. Fit scaler và prior trên train, chia theo nhóm episode, lưu raw returns và thêm FQE. | Pilot 4 tập medium × 3 seed có CI chứa 0 ở cả 4 tập cho guard so với task. Paired Bellman defect thua random trên HalfCheetah ở cùng 7 edit tại so sánh được báo cáo. [Ledger](research/EXPERIMENT_LEDGER.md) · [Báo cáo Bellman defect](research/TALP10_PAIRED_BELLMAN_DEFECT_20261006.md) |
| TALP-C11 | Đóng gói runner Kaggle một file, hỗ trợ folder và ZIP, checkpoint/resume, BC head0 và ensemble, world ensemble, critic theo horizon và các đối chứng inference. | Vòng CPU v4 ghi 6.120 rollout và oracle 192 nhánh từ 12 state. Vòng GPU v6 có đủ 24.000 rollout trên 5 dataset. [Báo cáo v4](research/TALP_C11_RESEARCH_20261006.md) · [Manifest v6](../experiments/runs/kaggle_run_c11_20261103/user_outputs/talp_c11_v6/manifest.json) |
| Hiệu chỉnh factual TD | Dùng checkpoint v6 đã huấn luyện, fit trên transition offline với holdout theo nhóm episode. | Pilot GPU chạy 2.240 rollout. Tiêu chí đã khóa yêu cầu tốt hơn cả task và ensemble ở hai dataset. Kết quả dẫn đến **NO-GO cho full**. [Báo cáo pilot](research/TALP_C11_CALIBRATION_RESULTS_20261103.md) · [Audit JSON](../experiments/runs/kaggle_c11_calibration_pilot/audit_results.json) |

Lần kiểm tra ngày 28/11 tính lại hai bảng thống kê trực tiếp từ episode arrays và xác minh hash hai checkpoint pilot. Suite TALP có **87 test đạt**, Parallel World RL có **19 self-test đạt**, và script quickstart hoàn thành **24 rollout** CPU trên Hopper-medium. Các kiểm tra này xác minh đường chạy và khả năng kiểm lại số liệu. Trạng thái cuối của phiên Kaggle **10 dataset** riêng chưa xác minh được. Báo cáo dùng bản **5 dataset** đã có manifest hoàn tất và JSON đầy đủ. [Audit GPU](research/TALP_C11_KAGGLE_NOVELTY_20261103.md) · [Kaggle quickstart](../kaggle/README.md)

## Kết quả GPU v6

Chênh lệch bên dưới tính bằng raw return. Mỗi episode được ghép theo reset trong cùng training seed. Khoảng 95% lấy từ bootstrap của **8 trung bình theo training seed**, có điều kiện trên panel đã dùng. Đây là so sánh development sau khi xem log. [Phân tích từ raw JSON](../experiments/runs/kaggle_run_c11_20261103/raw_seed_analysis.json)

| Dataset | Proposal − BC head0 | Guard − Proposal | Guard − BC ensemble |
|---|---:|---:|---:|
| Hopper-simple | −1,0 [−5,8; 3,3] | −10,4 [−34,1; 4,7] | −14,9 [−35,1; 2,4] |
| Hopper-medium | +315,7 [141,5; 517,0] | −12,1 [−88,1; 63,5] | +273,5 [−139,0; 618,5] |
| Hopper-expert | −135,2 [−253,5; −24,1] | −256,7 [−506,5; −65,5] | −497,4 [−796,3; −228,0] |
| Walker2d-simple | −0,7 [−12,7; 11,3] | −11,7 [−36,0; 4,7] | −12,5 [−47,9; 11,9] |
| Walker2d-medium | +12,9 [−19,9; 47,0] | −37,1 [−55,0; −20,0] | −72,1 [−94,8; −49,4] |

Proposal trên Hopper-medium cao hơn BC head0 ở 8/8 seed. So với ensemble, delta của proposal là +285,6 và CI [−140,9; 658,5]. Guard dùng bank khác proposal trực tiếp và tạo trajectory khác, nên chênh lệch đo hiệu ứng của cả selector, gồm candidate search và quy tắc chấm. [Audit GPU](research/TALP_C11_KAGGLE_NOVELTY_20261103.md)

Pilot factual-TD cho gate hiệu chỉnh so với proposal **+4,3** [−38,5; 36,7] trên medium và **+72,6** [19,5; 126,6] trên expert. Trên expert, gate vẫn thấp hơn BC ensemble **−131,6** [−332,6; 47,3]. Tỷ lệ edit của gate trên expert là 8,26%, còn random-half đạt 4,59%. So sánh với random-half do đó gộp cả hiệu ứng mức can thiệp. [Audit pilot](../experiments/runs/kaggle_c11_calibration_pilot/audit_results.json)

## Định vị với nghiên cứu liên quan

| Nghiên cứu | Hàm ý cho TALP / CAR-RL |
|---|---|
| [Offline RL Without Off-Policy Evaluation](https://arxiv.org/abs/2106.08909) · [Decoupling Policy Extraction](https://arxiv.org/abs/2608.20909) | Cải thiện một bước từ critic của behavior policy và reranking trên candidate từ behavior policy đã có tiền lệ. Đối chứng trực tiếp là Q-reranker trên cùng candidate bank. |
| [ARMOR](https://papers.neurips.cc/paper_files/paper/2023/hash/0429ececfb199efc93182990169e73bb-Abstract-Conference.html) · [BCOL](https://papers.nips.cc/paper_files/paper/2023/hash/121db870b0470dd63bb5bc59c724275a-Abstract-Conference.html) | Robust improvement tương đối và ngân sách hành động lệch behavior đều đã được nghiên cứu. Guard C11 là heuristic inference. Các bảo đảm từ ARMOR và BCOL thuộc thiết lập riêng của từng paper. |
| [MOBILE](https://proceedings.mlr.press/v202/sun23q.html) · [Bellman Calibration for V-Learning](https://arxiv.org/abs/2512.23694) | Bellman inconsistency đã được dùng để định lượng uncertainty và hiệu chỉnh Bellman đã có tiền lệ. Cần kiểm tra riêng sai số advantage giữa hai action, nhất là khi proposal nằm ngoài support của dữ liệu dùng để fit. |
| [Successor Features](https://arxiv.org/abs/1606.05312) · [Reward Centering](https://arxiv.org/abs/2405.09999) · [Cal-QL](https://arxiv.org/abs/2303.05479) | Return decomposition, reward centering và hiệu chỉnh giá trị bằng tham chiếu đã có. Duration critic C11 có thể được đánh giá như một parameterization của cùng return gốc. |
| [Is Value Learning Really the Main Bottleneck in Offline RL?](https://proceedings.neurips.cc/paper_files/paper/2024/hash/8ffb4e3118280a66b192b6f06e0e2596-Abstract-Conference.html) · [RankQ](https://arxiv.org/abs/2605.11151) | Bottleneck giữa value, policy extraction và generalization đã được nghiên cứu, cùng với loss xếp hạng action. Đóng góp tiềm năng nằm ở phép phân rã lỗi trên action phản thực ghép cặp và dự đoán kiểm tra được về regret của selector. |
| [FQL](https://proceedings.mlr.press/v267/park25f.html) · [GFP](https://proceedings.iclr.cc/paper_files/paper/2026/hash/33f131b806a93d376cf0ce1a456464bb-Abstract-Conference.html) | Hai đối chứng mạnh cho vòng xác nhận. So sánh định lượng cần cùng phiên bản dữ liệu và simulator, cùng protocol chấm điểm, và công bố budget train/inference. |

Đến ngày 28/11, đối chiếu các nguồn sơ cấp trên cho thấy phần lớn thành phần thuật toán đã có tiền lệ. Mã và audit là kết quả kỹ thuật đã kiểm chứng. Kết quả điều khiển vẫn ở mức exploratory. Một bài phân tích có triển vọng nếu hiệu ứng về rank error tái lập trên nhiều state và nhiều miền, đồng thời vượt các giải thích từ candidate support và tần suất edit.

## Tiềm năng nghiên cứu

**Câu hỏi.** Với một BC policy cố định và cùng các action ứng viên, thành phần nào khiến selector chọn action có return thấp hơn action BC? Pilot oracle v4 thấy sai số advantage của tail critic lớn hơn phần world model một bước ở 12 state đã xem. Hướng tiếp theo là kiểm tra liệu hiện tượng này có lặp lại trên checkpoint v6, phân tầng theo support và trạng thái sớm/giữa/muộn. [Oracle v4](../experiments/logs/c11_locked_candidate_oracle_20261006/) · [Mã probe](../src/car_rl/probe_talp_c11.py)

```mermaid
flowchart TD
    S["Cùng snapshot MuJoCo, cùng horizon τ"] --> A["Khóa candidate bank có a₀ từ BC head0"]
    A --> M["World model một bước<br/>cộng tail critic"]
    A --> R["Simulator thật một bước<br/>cộng cùng tail critic"]
    A --> O["Simulator thật một bước<br/>sau đó BC head0 tới hết horizon"]
    M --> DM["Δ_model"]
    R --> DR["Δ_realTail"]
    O --> DO["Δ_oracle"]
    DM --> W["Lỗi world một bước<br/>Δ_model − Δ_realTail"]
    DR --> W
    DR --> T["Lỗi tail critic<br/>Δ_realTail − Δ_oracle"]
    DO --> T
    DO --> Z["True advantage, action regret<br/>và tỷ lệ edit gây hại"]
```

Mỗi Δ là chênh lệch action ứng viên a so với action BC a₀ tại cùng state. Tổng lỗi ghép cặp Δ_model − Δ_oracle bằng tổng của hai thành phần trên. Chúng có thể cùng chiều hoặc triệt tiêu nhau. Báo cáo signed error và covariance bên cạnh rank error và regret sẽ cho biết điều đó. Oracle đo tác động của **một edit rồi trở về BC**. Để kiểm nhiều edit liên tiếp cần thêm đánh giá closed-loop vì policy thay action sẽ thăm các state khác.

| Thử nghiệm | Thiết kế và tiêu chí |
|---|---|
| Tái kiểm oracle | Dùng checkpoint có hash khớp. Lấy reset development mới từ registry, ưu tiên Hopper-medium/expert rồi Walker2d-medium và một miền khác. Đóng băng stage lấy state và candidate bank trước khi xem oracle. Replay action BC để kiểm khôi phục physics, wrapper và RNG. |
| So selector | Đo true paired advantage của action được chọn làm chỉ số chính. Báo thêm headroom của bank, regret với action tốt nhất trong bank, tỷ lệ sai dấu, coverage và thời gian suy luận. So direct-Q, proposal, guard và random cùng bank. Với closed-loop, ghép lịch và số edit thực tế gần nhất có thể, rồi báo phần sai lệch còn lại. |
| Quyết định phát triển method | Trước hết phân biệt bank thiếu action tốt với selector bỏ lỡ action tốt. Nếu hiệu ứng ranking tái lập, thử cơ chế fit từ offline data có thể cải thiện true advantage và closed-loop return so với selector đơn giản và BC. Dùng oracle để chẩn đoán. Giữ một panel xác nhận riêng và khóa protocol trước khi đánh giá cùng FQL/GFP. |

Hướng phân tích đáng ưu tiên hiện tại. Nó tận dụng được checkpoint và bộ đối chứng đã có, đồng thời đặt ra một kết quả có thể bác bỏ. Nếu lỗi tail không dự báo regret sau khi giữ cố định candidate support và coverage, kết quả đó sẽ loại được một giả thuyết cụ thể trước khi đầu tư train một selector mới.

## Tái kiểm và phạm vi dữ liệu

```powershell
python -X utf8 experiments/runs/kaggle_run_c11_20261103/analyze_raw.py
python -X utf8 docs/figures/plot_c11_paired_returns.py
```

Script tạo hình dùng Matplotlib và dữ liệu phân tích đã lưu của hai run. Audit pilot đầy đủ dùng lệnh `python -X utf8 experiments/runs/kaggle_c11_calibration_pilot/audit_pilot.py` và cần các checkpoint `hopper-medium.pt`, `hopper-expert.pt` từ bản chạy Kaggle nguồn đặt vào thư mục `experiments/runs/kaggle_run_c11_20261103/user_outputs/talp_c11_v6/`. Git lưu JSON rollout, hash và source snapshot để đối chiếu, còn trọng số được giữ ở bản lưu của lần chạy. [Kaggle v6](https://www.kaggle.com/code/duong125/fork-of-world-model) · [Kaggle pilot](https://www.kaggle.com/code/duong125/talp-c11-calibration-pilot-20261103-827e97)
