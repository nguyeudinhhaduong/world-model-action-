# TALP-C11: kết quả Kaggle và hướng novelty RL

Ngày phân tích: 03/11/2026. Trạng thái: **exploratory, chưa đủ để nộp bài method cạnh tranh tại venue RL hàng đầu**. Các so sánh bên dưới được chọn sau khi đã xem log; không gọi là kiểm định xác nhận.

## 1. Hai lần chạy độc lập

- Notebook người dùng [fork-of-world-model](https://www.kaggle.com/code/duong125/fork-of-world-model) đã **COMPLETE**. Manifest và source snapshot cho thấy cấu hình full 5 dataset (`hopper-simple`, `hopper-medium`, `hopper-expert`, `walker2d-simple`, `walker2d-medium`), 8 training seed 501–508, 100 reset/seed/mode, CUDA, torch 2.10.0+cu128, Gymnasium 1.2.3, MuJoCo 3.2.3. Evaluation tự ghi `development_validation`. Source snapshot SHA-256 `eb9beaa2a3679ffb4252e9bef6e196a0a5b2e60c2efb0ca845d14a8c818e67be`; so với file hiện hành, thay đổi trong source là danh sách dataset 5 thay vì 10.
- Notebook [talp-c11-full-20261103-79a20f](https://www.kaggle.com/code/duong125/talp-c11-full-20261103-79a20f) là một phiên **khác**, 10 dataset theo source gốc. Snapshot theo dõi và trạng thái hiện tại nằm trong `../kaggle_run_c11_20261103/monitor_snapshot.json`. Không gộp kết quả hai notebook trước khi đối chiếu provenance và định nghĩa thiết kế replication.

Thông báo pip về `kaggle-environments`/`dopamine-rl` là cảnh báo xung đột dependency; phiên 5 dataset đã hoàn tất train/evaluate. Điều đó không chứng minh các package khác trong cùng image hoạt động bình thường. Không thay đổi phiên bản simulator cho thí nghiệm này.

Nguồn gốc dữ liệu: [manifest](../kaggle_run_c11_20261103/user_outputs/talp_c11_v6/manifest.json), [source snapshot](../kaggle_run_c11_20261103/user_outputs/talp_c11_v6/talp_c11_source.py), [log người dùng](../kaggle_run_c11_20261103/user_pasted_log.txt), [raw JSON](../kaggle_run_c11_20261103/user_outputs/talp_c11_v6/), [kết quả phân tích](../kaggle_run_c11_20261103/raw_seed_analysis.json). Log đã đối chiếu toàn bộ 30 mode/dataset với JSON, sai lệch tối đa 0,000489 raw do làm tròn.

## 2. So sánh từ raw returns

Mỗi ô là mean difference raw return và khoảng bootstrap 95% trên 8 **training-seed means**, có ghép cặp theo reset trong cùng seed. Hai policy cùng reset panel; CI có điều kiện trên panel đó, không thể coi 800 episodes là 800 lần huấn luyện độc lập. Các CI không điều chỉnh nhiều so sánh; đây là phân tích đã xem dữ liệu.

| Dataset | Proposal − task | Guard − task | Guard − proposal | Guard − BC ensemble |
|---|---:|---:|---:|---:|
| Hopper-simple | −1,0 [−5,8; 3,3] | −11,4 [−34,7; 4,2] | −10,4 [−34,1; 4,7] | −14,9 [−35,1; 2,4] |
| Hopper-medium | +315,7 [141,5; 517,0] | +303,7 [150,5; 454,7] | −12,1 [−88,1; 63,5] | +273,5 [−139,0; 618,5] |
| Hopper-expert | −135,2 [−253,5; −24,1] | −391,9 [−656,3; −156,4] | −256,7 [−506,5; −65,5] | −497,4 [−796,3; −228,0] |
| Walker2d-simple | −0,7 [−12,7; 11,3] | −12,5 [−46,0; 12,4] | −11,7 [−36,0; 4,7] | −12,5 [−47,9; 11,9] |
| Walker2d-medium | +12,9 [−19,9; 47,0] | −24,2 [−60,3; 17,9] | −37,1 [−55,0; −20,0] | −72,1 [−94,8; −49,4] |

Hopper-medium proposal > task ở 8/8 seed; guard > task 7/8. Nhưng proposal so BC ensemble có delta +285,6, CI [−140,9; 658,5], 5/8 seed; guard so proposal không cho thấy thêm lợi ích ở panel này. Trên Hopper-expert guard < proposal ở 7/8 seed và < ensemble ở 8/8 seed. Trên Walker2d-medium guard < proposal ở 8/8 và < ensemble ở 8/8. Điều này đặt câu hỏi trực tiếp về đóng góp incremental của selector, không kết luận selector là nguyên nhân duy nhất: các mode tạo trajectory và số edit thực tế khác nhau.

Trên Hopper-medium guard − random = +736,6 [476,5; 1002,7]; song tỷ lệ edit tổng hợp khoảng 9,00% vs 8,91%, số edit mỗi episode không khớp, và random dùng candidate khác. Không gọi đây là matched-coverage causal control. Hopper-simple guard − random = +17,9 [1,7; 37,2], nhưng cả hai gần task và khoảng hẹp không sửa được vấn đề nhiều so sánh.

`proposal_p10` chạy proposal trực tiếp; `guard_p10` tối ưu qua một candidate bank gồm baseline, điểm trên đường tới proposal và nhiễu, bằng predicted paired world-member score. Vì vậy guard–proposal là so sánh hữu ích về toàn bộ selector, **không cô lập** penalty uncertainty khỏi candidate search hay tác động của trajectory shift.

Tái lập: `python talp_mujoco/kaggle_run_c11_20261103/analyze_raw.py`. Script xác minh shape, finite, training seed và reset panel; lưu per-seed deltas, edit rate, termination rate và SHA-256 từng JSON. Không suy CI từ console text.

## 3. Định vị prior art — đã kiểm 03/11/2026

| Phần có thể định claim | Nguồn sơ cấp và mức đọc | Trùng/khác và control |
|---|---|---|
| Frozen behavior proposal + Q reranking | [Decoupling Policy Extraction for Offline RL](https://arxiv.org/html/2608.20909), preprint 2026, abstract + method | Đã đề xuất actor học behavior, critic rerank candidates. Đổi sang frozen BC hoặc inference-time selection không đủ mới; cần reranker này cùng candidate/compute. |
| Số lần lệch behavior | [BCOL](https://papers.nips.cc/paper_files/paper/2023/hash/121db870b0470dd63bb5bc59c724275a-Abstract-Conference.html), NeurIPS 2023, abstract + formulation | Đã có counterfactual budget và dynamic programming; prefix edit budget không đủ novelty. So với budget-aware Bellman baseline, không chỉ random. |
| Relative pessimism so policy tham chiếu | [ARMOR](https://papers.neurips.cc/paper_files/paper/2023/hash/0429ececfb199efc93182990169e73bb-Abstract-Conference.html), NeurIPS 2023, abstract | Đã có relative robust policy improvement; so với relative-pessimism baseline. Không gán guarantee ARMOR cho ensemble heuristic C11. |
| Model–Bellman error | [MOBILE](https://proceedings.mlr.press/v202/sun23q.html), ICML 2023, abstract + method | Đã xét model-Bellman inconsistency. Reweight Bellman/ensemble penalty không đủ mới; đối chứng model-only, tail-only và simple uncertainty. |
| Học ranking action | [RankQ](https://arxiv.org/html/2605.11151), preprint 2026, abstract + method | Đã dùng self-supervised action ranking trong offline-to-online RL; ranking loss/advantage ranking tự thân không mới. So với ranking control; khác biệt về frozen-policy paired counterfactual và coverage phải đo. |
| Bottleneck value/extraction/generalization | [Is Value Learning Really the Main Bottleneck?](https://proceedings.neurips.cc/paper_files/paper/2024/hash/8ffb4e3118280a66b192b6f06e0e2596-Abstract-Conference.html), NeurIPS 2024, abstract + method | Phân tách ba bottleneck và test-time extraction đã có. Không claim phát hiện chung “offline RL có bottleneck critic” là mới; cần tiên đoán định lượng về paired counterfactual và intervention. |
| Mạnh trên Minari | [Guided Flow Policy](https://proceedings.iclr.cc/paper_files/paper/2026/hash/33f131b806a93d376cf0ce1a456464bb-Abstract-Conference.html), ICLR 2026, abstract | Baseline hiện đại, cần chạy lại cùng corpus/protocol và báo compute; không so số khác suite trực tiếp. |

Danh sách này là tìm kiếm có giới hạn, không chứng minh tính mới toàn diện. Một ý tưởng kết hợp các thành phần trên chỉ là **novelty candidate** cho đến khi đọc sâu, tìm thêm tác phẩm gần và chạy đối chứng.

## 4. Câu hỏi nên theo: sai thứ hạng paired counterfactual đến từ đâu?

**Giả thuyết có thể bác bỏ H:** ở những trạng thái mà candidate bank có action thực sự cải thiện policy BC, lựa chọn dựa trên model một bước + tail critic có thể xếp sai action vì sai số *tương đối giữa hai action*, và phần sai đó thay đổi theo tail value, dynamics và state distribution. Tỷ lệ xếp sai/dấu lợi thế dự đoán khác biệt giữa Hopper-medium và expert, và dự đoán được regret của selector. Đây là hypothesis, không phải kết luận từ bảng 5 dataset.

Giữ BC cố định là π₀, tại cùng state, horizon còn lại τ, candidate a và a₀=π₀(s). Oracle simulator chỉ để **chẩn đoán**:

`A_true(s,a)=Q^π₀_τ(s,a)−Q^π₀_τ(s,a₀)`.

Chọn action a một lần rồi tiếp tục π₀; đây là estimand một edit, không đồng nhất với lợi ích của policy can thiệp lặp lại. Tại mỗi action, dự đoán `Q_model` bằng model transition/reward + tail critic; tính `Q_realTail` bằng transition/reward simulator thực + **cùng** tail critic; tính `Q_branch` bằng rollout simulator thực rồi π₀ đến hết horizon. Với mọi đại lượng lấy hiệu a trừ a₀:

`ΔQ_model − ΔQ_branch = (ΔQ_model − ΔQ_realTail) + (ΔQ_realTail − ΔQ_branch)`.

Đây là identity chẩn đoán, không phải theorem mới; hai thành phần có thể tương quan và khử nhau, nên report signed error, absolute error, covariance và ranking/regret, không cộng RMSE như đóng góp nhân quả. Existing [`probe_talp_c11.py`](../code/probe_talp_c11.py) đã thực hiện ý tưởng oracle gần tương tự trên panel nhỏ, source/checkpoint pilot cũ; phải mở rộng và tái kiểm trước khi dùng. Không gọi oracle data là pure-offline training.

**Method candidate, chỉ sau diagnostic:** học estimate của paired advantage bằng critic frozen-policy với trọng số hướng tới dữ liệu thực và thời điểm có nguy cơ sai dấu; fit trọng số/uncertainty từ cross-fitted transitions trong offline train/validation, không dùng nhãn oracle để train. Gate sử dụng score này trên cùng candidate bank. Điều cần mới là một loss hoặc calibration xây dựng từ dữ liệu có thể quan sát, có dự đoán và thực nghiệm phân biệt model-error/tail-error với single-critic ranking hoặc standard pessimism; đặt tên hay thêm uncertainty không đủ. Factual TD residual không nhận diện được lợi thế action phản thực ngoài support: gate là heuristic trừ khi có giả định và bằng chứng coverage rõ ràng.

Lý do toán cho mục tiêu ranking: nếu với mọi action trong bank `|Q_hat(s,a)−Q^π₀(s,a)|≤ε`, action tối đa Q_hat có regret một bước không quá `2ε`. Đây là bound sơ cấp có điều kiện, không giải quyết việc ước lượng ε ngoài support, không bảo đảm repeated edits, và không phải theorem novelty. Performance-difference identity cho repeated repairs dùng advantage của π₀ trên state distribution của policy repair; một oracle single edit tại state của π₀ không đủ chứng minh gain closed-loop.

## 5. Vòng thí nghiệm tiếp theo — đề xuất, chưa đăng ký xác nhận

1. **Đóng băng bank và checkpoint:** ưu tiên Hopper-medium và Hopper-expert đã có tín hiệu trái chiều, thêm Walker2d-medium và ít nhất một domain khác (HalfCheetah/Ant) để kiểm generalization. Dùng checkpoint nguồn và data hash khớp, 8 seed đã có; tách reset/state development mới sau khi đối chiếu panel registry. Mỗi state lấy cùng baseline, proposal, path và random candidates; chọn thời điểm sớm/giữa/muộn trước khi nhìn oracle.
2. **Oracle diagnostic:** branch tất cả candidates từ snapshot MuJoCo (đủ native state, wrappers và RNG), so một action rồi π₀; replay reference và kiểm reward/obs/done bitwise trước. Bảo lưu raw action/state IDs, predicted components, actual returns/lengths/termination, trajectory và source hashes. Budget đo wall-time thực tế trước khi tăng quy mô; không dùng panel final.
3. **Primary đã định trước cho vòng dev:** mean true paired advantage của action selector chọn trên các state chung, có baseline action trong bank; report per-training-seed và từng task. Đồng primary phụ trợ: tỉ lệ edit có true advantage âm, regret so oracle và tỉ lệ abstain/coverage. Không chọn primary sau khi thấy kết quả.
4. **Controls:** direct proposal; random candidate cùng bank, schedule và coverage gần nhất; direct-Q; world-only, tail-only, member-mean và existing guard; standard BCOL/relative pessimism khi có implementation tương đương. Tách same-bank/same-compute selector control với best practical baseline. Báo edit counts, candidate distance và actual runtime; chung lịch edit không bảo đảm matched edits sau divergence.
5. **Decision:** chỉ phát triển method nếu failure được tái lập, đo được nhân tố chi phối ngoài state/coverage, và mechanism mới cải thiện cả selected true advantage lẫn closed-loop return so simple selectors, strong head0/ensemble, bằng dữ liệu train không dùng oracle. Nếu không, giữ kết quả âm/analysis; không xoay tên penalty cũ.
6. **Nếu tín hiệu còn sống:** preregister protocol và panel hoàn toàn mới sau audit registry; rerun strong modern baselines (ít nhất GFP/FQL/TD3+BC hoặc tương đương), cùng Minari split/data/reward/eval và transparent compute. Mở rộng benchmark/task và seed, kèm effect sizes, per-seed CIs, per-task failures, IQM/performance profile và inference cost. Xem [rliable](https://proceedings.neurips.cc/paper_files/paper/2021/hash/f514cec81cb148559cf475e7426eed5e-Abstract.html) về uncertainty. Không tự nhận test cũ là unseen.

Đích ICML/ICLR/NeurIPS là mục tiêu khoa học tham khảo; xếp hạng A/A* phụ thuộc hệ xếp hạng và năm, chưa được người dùng xác định. Không hứa acceptance. Một diagnosis đẹp nhưng không có hiện tượng tái lập rộng, control đối kháng hoặc đóng góp thực nghiệm/theory vượt prior art cũng chưa đủ cho venue hàng đầu.
