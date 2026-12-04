# TALP-10 PRO: leakage audit, phương pháp và lộ trình paper

**Cập nhật sau cleanup:** code hiện hành là PRO v2.2; runner cũ được giữ trong [legacy archive](../archives/legacy_talp_before_pro_cleanup_20261005.zip). Kết quả 4 dataset × 3 seed và phạm vi subset nằm trong [báo cáo pilot mới](TALP10_PRO_FOUR_DATA_3SEED_20261005.md). Các kết quả v2.1 bên dưới giữ vai trò bằng chứng lịch sử, không gộp với protocol mới.

Ngày 05/10/2026. Trọng tâm là TALP-10 MuJoCo trong `code/talp10_kaggle.py`, nghiên cứu hướng A ngày 25/09 và bản phân tích 29/09. Không có Git repository tại workspace; dùng SHA256 của source/data/config/package versions để truy vết. Venue, hạn nộp và GPU còn chưa được xác nhận. Máy hiện tại là CPU, không có CUDA.

## Quyết định nghiên cứu

**Chưa nên nộp với claim “TALP cải thiện chung/SOTA/safe policy improvement”.** Có leakage preprocessing trong runner TALP-10 cũ, còn bằng chứng hiệu quả chủ yếu là kết quả Hopper-medium được cung cấp trong tài liệu. Chưa có raw episode returns của lần Kaggle cũ để kiểm tra độc lập. Pilot mới không đủ xác nhận phương pháp cải thiện chung.

Hướng đáng tiếp tục là **nghiên cứu điều kiện để sửa action lúc suy luận có ích hoặc gây hại**: tách continuation policy, mục tiêu horizon/discount, xác suất termination và tần suất can thiệp. Chỉ cần một đóng góp trung tâm có đối chứng phân biệt được các giải thích này. Việc ghép BC, world ensemble và critic, thêm time features hay một gate không tự tạo novelty.

Bản PRO đã được hiện thực tại [talp10_pro.py](../code/talp10_pro.py). Source bản cũ được bảo toàn trong legacy archive. PRO là prototype thí nghiệm chặt chẽ hơn, **chưa phải model có hiệu quả tốt hơn đã được chứng minh**.

## Leakage: điều đã kiểm tra trên dữ liệu thật

Đã đọc toàn bộ **11.473 episode, 9.995.635 transition, 10 dataset**; kiểm tra T+1 observations, biên episode, số hữu hạn, SHA256 nội dung episode, trạng thái reset, collection seed, split cũ của 8 seed và split PRO. Kết quả máy đọc được: [audit.json](../logs/paper_pro_20261005/audit/audit.json); danh sách episode/split/hash nằm ở `../logs/paper_pro_20261005/audit/splits/`.

| Vấn đề | Kết luận | Ý nghĩa |
|---|---|---|
| Episode trùng nguyên vẹn trong mỗi dataset | 0 ở cả 10 tập | Không tìm thấy dạng trùng này; không phải kiểm tra near-duplicate |
| Trùng content/reset seed/initial state qua train–validation của split cũ | 0 ở toàn bộ 10 × 8 split | Tách episode cũ thực sự tránh overlap danh tính đã kiểm tra |
| Chuẩn hóa observation, reward và RTG | **Leakage xác nhận** | `load_data` tính mean/std/scale trước `split_seeds`, nên validation ảnh hưởng preprocessing của train |
| Tỷ lệ termination trong loss | **Leakage xác nhận** | `train_all` lấy `D.done.mean()` toàn corpus để tính `pos_weight` |
| Collection seed trùng reset panel online cũ hoặc PRO | 0 | Chỉ xác nhận không trùng seed; chưa so trực tiếp mọi observation online với toàn bộ transition offline |
| Test performance được xem rồi dùng để sửa thiết kế | Nguy cơ selection contamination | Các kết quả cũ đã xem phải được ghi là exploratory; confirmation dùng panel mới sau khi khóa thiết kế |
| Return-to-go làm nhãn train | Không tự tạo leakage | Nhãn chỉ lấy tương lai của chính episode train; không được đưa realized RTG/test reward vào input inference |
| `tau = T_max - t` | Hợp lệ | Đây là thời gian còn lại do giới hạn môi trường đã biết; không phải thời gian đến lần ngã thực tế |
| Oracle clone simulator | Không tìm thấy đi vào training TALP-10 | Chỉ được dùng chẩn đoán. Nếu dùng để train proposal/critic/gate thì phải khai báo simulator-aided learning |

Không thể suy từ lỗi preprocessing rằng toàn bộ tăng điểm cũ là giả. Cần chạy lại matched control. Chênh lệch thống kê dưới đây là **all-data so với train-only của split PRO**, không phải ước lượng độ phóng đại performance của split cũ:

| Dataset | Lệch mean lớn nhất / train std | Lệch std tương đối lớn nhất |
|---|---:|---:|
| Hopper-medium | 0,00074 | 0,074% |
| HalfCheetah-medium | 0,00937 | 1,44% |
| HalfCheetah-expert | 0,00649 | 4,82% |
| Ant-medium | 0,00891 | 13,04% |

Một phát hiện khác: các mức chất lượng của cùng môi trường dùng chung reset. Hopper-simple/medium chung 1.327 initial state; medium/expert chung 1.086. Walker-simple/medium chung 1.017; các cặp có expert chung 1.000. Ba mức HalfCheetah chung 1.000 initial state mỗi cặp. **Không có episode hoàn chỉnh giống nhau giữa các cặp này.** Đây không phải leakage nếu train/evaluate riêng từng dataset. Nhưng nếu pool dữ liệu hoặc claim chuyển miền độc lập, phải group theo nguồn reset trên các mức chất lượng. Không coi 10 dataset là 10 môi trường độc lập: chúng thuộc 4 họ môi trường.

PRO group các episode có chung full-content, initial state hoặc reset seed; gán bucket bằng hash cố định độc lập training seed. Kiểm thử xác nhận cùng reset ở các quality level trong trường hợp cấu trúc group tương ứng nhận cùng split. Nếu sau này có corpus với quan hệ group khác giữa các dataset, cần union **toàn bộ corpus được pool** trước khi split; grouping riêng từng file không bảo đảm điều đó.

## Rà soát toán học và sửa đổi đã có trong PRO

Ký hiệu: observation `s:[S,B,d]`, action `a:[S,B,m]`, `tau:[S,B]`; S là số seed, K=3 đầu BC, E=4 world member. `a0` là trung bình K action BC. Action chuẩn hóa về [-1,1] bằng bounds đã khai báo; observation/reward/RTG scales chỉ fit từ train. Cùng split cho các training seed để đo biến thiên khởi tạo/minibatch với dữ liệu cố định.

**1. Weighted BCE không trực tiếp cho xác suất termination đúng prior.** Nếu posterior thật là p và positive weight là w, nghiệm population của weighted BCE là

`q = w*p / (1-p+w*p)`, nên `logit(p) = logit(q) - log(w)`.

Ví dụ p=0,01, w=99 thì q=0,5. Bản cũ dùng trực tiếp `sigmoid(logit)` trong hệ số sống `1-q`. PRO v2.1 dùng weight từ **train** và trừ `log(w)` trước khi tính xác suất. Có ablation `termination_loss=unweighted`. Đồng nhất thức này chỉ loại bỏ prior tilt của loss trong điều kiện population/realizable; không chứng minh neural network đã calibrated hoặc đúng ở OOD state. Log có Brier, baseline hằng theo tỷ lệ train, số positive và mean predicted probability trên positive/negative.

**2. MC behavior return không đồng nhất với continuation của task policy.** Giá trị hồi quy từ `G_t` trong dữ liệu mô tả policy tạo dữ liệu, có thể là policy phụ thuộc lịch sử hoặc hỗn hợp; nó không tự trở thành `V_task`. Khi repair một action rồi quay về BC, target phù hợp hơn là Q của BC đã khóa. PRO default dùng finite-horizon FQE:

`y = r/vs + gamma*(1-terminated)*mean_j Qtarget_j(s_next, a0(s_next), tau-1)`.

`Q(s,a,0)=0`; V trong score được lấy bằng `mean_j Q_j(s,a0(s),tau)`. Gamma mặc định 1 để khớp episodic undiscounted return. `value_mode=behavior_mc` giữ cách hồi quy MC làm ablation; `value_gamma=0.99` kiểm tra discount với các yếu tố khác giữ cố định. RMSE MC không được gọi là error của task-value trong mode FQE; PRO báo Bellman residual, vốn cũng **không chứng minh Q đúng**.

Tại horizon cuối, future value bằng 0. Natural termination chặn bootstrap. Truncation đúng T_max được xử lý bởi tau=0; early truncation không có termination bị từ chối để tránh âm thầm gán sai partial-episode target. Cả 10 corpus thực tế không có early truncation dạng này.

**3. Proposal phải nhận cùng thông tin thời gian với score.** Bản cũ worldview-TA chỉ nhận observation dù objective dùng tau. PRO proposal nhận `[s,tau/T,log(1+tau)/log(1+T)]`; ablation `proposal_time=false` giữ đầu state-only. Không gọi thay đổi này là novelty: time-awareness đã có prior art.

**4. Gate xét lợi ích ghép cặp so với BC.** Với cùng world member e:

`J_e(a)=rhat_e + gamma*(1-phat_done_e)*V_task(shat_next_e,tau-1)`;

`delta_e(c)=J_e(a_c)-J_e(a0)`;

`proxy(c)=mean_e delta_e(c)-kappa*std_e delta_e(c)-margin`.

Giữ a0 nếu không có proxy dương. Lấy hiệu **trước** dispersion penalty để common member offset có thể triệt tiêu. `guard_*` còn áp prefix budget: sau n bước sống, số edit không quá `floor(edit_budget*n)`. Candidate luôn chứa a0; path residual và random candidates giống nhau giữa các selector trong cùng model. Radius quanh BC chỉ là ràng buộc local, không chứng minh action nằm trong data support.

Gate hiện tại là heuristic. Ensemble không phải calibrated confidence interval, không xử lý đầy đủ selection bias khi chọn max trong 16 candidate, và uncertainty của value được mean trước world dispersion. Với giả thiết một bound đồng thời `|estimated_delta(c)-true_delta(c)| <= epsilon(c)`, gate `estimated_delta-epsilon>0` bảo đảm lợi ích **một lần sửa rồi tiếp tục policy tham chiếu** dương. PRO chưa có bound đó. Với nhiều lần sửa, state distribution và continuation thay đổi; không suy ra safe policy improvement từ mean−std. Không gọi heuristic thành định lý mới.

**5. Giao thức tách development và confirmation.** Offline split khoảng 90/5/5 theo group, không điều chỉnh bằng nhìn performance. Online validation reset 1.810.000…; online test 2.810.000…; panel ghép cặp giữa mode/seed, không trùng collection seed đã kiểm tra. Default `train` chỉ evaluate validation. `test` yêu cầu frozen protocol và checkpoint khớp SHA256 config/source/data/metadata/package versions, từ chối smoke và ghi đè result. Guard checksum không thể bảo đảm người nghiên cứu chưa đọc test bằng một đường khác; cần ghi đầy đủ lịch sử exploratory.

JSON lưu return **không làm tròn** từng episode, lengths, termination/truncation, edits, paired delta theo seed, bootstrap CI theo training seed và p05 episode delta. CI này conditional trên reset panel cố định; p05 là mô tả lower tail, không phải CVaR hay một CI. Chưa có crossed bootstrap cho cả training seed và reset panel.

## Prior art gần nhất và claim phải thu hẹp

Tìm kiếm theo kiến trúc lẫn cơ chế, gồm ghi chú cũ và paper tới 05/10/2026. Các kết luận dưới đây là đối chiếu nguồn, chưa reproduce baseline. Phần “khác cần thử” là suy luận nghiên cứu của báo cáo.

| Nguồn sơ cấp và mức đọc | Cơ chế đã có | Khác cần kiểm chứng bằng thí nghiệm |
|---|---|---|
| [Pardo et al., Time Limits, ICML 2018](https://proceedings.mlr.press/v80/pardo18a/pardo18a.pdf); phần time-awareness/TD target | Remaining time và phân biệt finite/indefinite horizon | Tau/gamma=1 không mới; cần phân tích repair trên offline policy |
| [Fujimoto & Gu, TD3+BC, 2021](https://arxiv.org/html/2106.06860); objective/normalization/experiments | Q objective + BC penalty, scale Q bằng minibatch | Residual BC regularization không mới; chạy baseline chính thức cùng điều kiện |
| [Argenson & Dulac-Arnold, MBOP](https://arxiv.org/html/2008.05556); methods/Algorithms 1–2 | BC prior, world ensemble, terminal value, planning khi inference | Dùng one-step paired repair và coverage controls cần so trực tiếp |
| [Yu et al., MOPO](https://arxiv.org/html/2005.13239); objective/pessimism | Phạt uncertainty để tránh khai thác model | Không coi ensemble penalty là đóng góp riêng |
| [Laroche et al., SPIBB, ICML 2019](https://proceedings.mlr.press/v97/laroche19a/laroche19a.pdf); assumptions/baseline constraints | Bootstrap baseline khi support yếu | PRO không kế thừa guarantee của SPIBB |
| [Sharma et al., DPRL, AISTATS 2025](https://proceedings.mlr.press/v258/sharma25a.html); **abstract/proceedings**; PDF chưa đọc được | Chỉ cải thiện tại decision point và defer khi thiếu confidence | “Can thiệp có chọn lọc + giữ baseline” đã có; cần đọc proof/continuous-action scope kỹ trước claim |
| [Park et al., Value Learning Bottleneck, 2024](https://arxiv.org/html/2406.09329); policy extraction/generalization experiments | Tách learning value, extraction và generalization | Oracle/coverage/horizon cần chỉ ra kết quả mới ngoài phân tích này |
| [Hu et al., Discount Factor, ICML 2022](https://proceedings.mlr.press/v162/hu22d.html); **abstract** | Discount có vai trò regularization trong offline RL | Chưa đủ để nói công trình đó không xét cơ chế termination của TALP |
| [Park et al., FQL, 2025](https://arxiv.org/html/2502.02538); method/Algorithm 1 | Flow BC, distilled one-step policy, value optimization | FQL là strong competitor, không phải số tham khảo để tuyên bố thắng |
| [Guided Flow Policy, arXiv v2](https://arxiv.org/html/2512.03973v2); method và appendix Minari | Value-aware flow regularization; 1M update, 8 seed, 100 episode, D4RL references | TALP budget/split khác; chỉ dùng bảng literature reference. Final ICLR PDF tìm được nhưng fetch bị browser challenge, không dùng nó để xác minh chi tiết mới |
| [Deb et al., ITPO/DWM, arXiv v2 2026](https://arxiv.org/html/2603.22430); differentiable world model/MPC sections | Adapt policy qua imagined rollout lúc inference | Rất gần cơ chế; không claim “đầu tiên” về sửa policy bằng world model |
| [Decoupling Policy Extraction, 2026](https://arxiv.org/html/2608.20909); sections 2/4 | BC đề xuất, critic rerank; nêu tăng candidate có thể tăng ranking error | Ngay cả “candidate selection có rủi ro” cũng không tự là novelty |
| [A2PR](https://arxiv.org/html/2405.19909); objective/sections 4.1–4.2 | Positive advantage và adaptive constraint | Gate theo advantage đã có; so cơ chế mới bằng removal/control |
| [PAR, 2026](https://arxiv.org/html/2602.07441); method sections | Thay action kém bằng action actor có value tốt trong training | Phân biệt training sample replacement với inference repair |
| [DIVO](https://arxiv.org/html/2511.08922); binary weighting/objective | Advantage-selective diffusion behavior optimization | Selective high-value proposals không phải novelty độc lập |

Một bài [classification constraints](https://www.mdpi.com/2076-3417/15/22/12197) xuất hiện trong tìm kiếm với nội dung action pairing; không đọc được full page. Đây là **khoảng trống prior-art cần giải quyết**, không dùng snippet làm căn cứ cho một technical claim. Không có bằng chứng từ tìm kiếm này để nhận “first” hoặc xếp hạng SOTA.

## Thí nghiệm thực sự đã chạy

`test_talp10_pro.py`: **14 test passed**. Bao gồm train-only scaler, group identity, T+1/boundary, sampler chỉ train, thay đổi toàn bộ heldout features/labels nhưng state_dict huấn luyện giữ nguyên bit-for-bit, zero-horizon, weighted-logit identity, paired gate, prefix budget, frozen-protocol rejection và paired seed CI.

Smoke v2: Hopper-simple, 2 seed, 4 update mỗi phase, 2 episode/mode; tất cả 10 mode chạy được. Source của smoke trước v2.1, không xem score đó là evidence hiệu quả.

Pilot v2.1: **toàn bộ corpus** Hopper-medium/HalfCheetah-medium, 3 training seed 501/502/503, network 64×2, batch 64, task/world/value/proposal = 1.000/500/500/200 update, 10 validation episode/seed. Cấu hình [pilot_cpu.json](pro_configs/pilot_cpu.json); raw metrics/checkpoints ở [pilot_cpu_corrected/](../logs/paper_pro_20261005/pilot_cpu_corrected/). Chỉ train/simulator validation, **không chạy final test**. Mọi mode dùng chung checkpoint/BC nên đối chứng selector nội bộ có ý nghĩa, nhưng BC còn yếu và không đại diện mô hình đã hội tụ.

| Dataset | task | wvta_p10 | planq_p10 | plan_p10 | guard_p10 | Delta guard_p10 [CI95 seed] |
|---|---:|---:|---:|---:|---:|---|
| Hopper-medium | 17,252 | 18,271 | 18,244 | 19,167 | 18,994 | +1,742 [-0,259; 4,431] |
| HalfCheetah-medium | 3,155 | 2,884 | 3,188 | 3,061 | 2,939 | −0,216 [-0,861; 0,487] |

Điểm là normalized, không so trực tiếp với các kết quả Kaggle cũ có BC mạnh. Gate chưa thắng đáng tin cậy: CI guard_p10 cắt 0 ở cả hai tập, không vượt direct plan trên Hopper và gây giảm mean ở HalfCheetah. Guard_all cũng không đạt cải thiện chung; không chọn riêng mode tốt sau khi xem bảng này làm primary claim.

Bảng đầy đủ: [pilot_summary.csv](../logs/paper_pro_20261005/figures/pilot_summary.csv). Biểu đồ tương tác: [pilot_effects.html](../logs/paper_pro_20261005/figures/pilot_effects.html); dữ liệu và CI đã nhúng, HTML tải Vega libraries khi mở. Matplotlib local thiếu `transforms.py`, nên exporter dùng Altair/Vega-Lite; chưa tạo bản PDF.

Đối chứng pilot trước đó dùng unweighted termination (`pilot_cpu/`, source snapshot kèm trong `sources/`). Trên HalfCheetah-medium, Brier từ khoảng 0,00029 giảm xuống khoảng 8e−9 sau logit correction; corpus không có positive termination, nên điều này không đo được khả năng nhận diện sự kiện hiếm. Hopper chỉ có **3 positive trong validation sample**: Brier v2.1 khoảng 0,000363 so với predictor hằng 0,000366, chưa đủ để khẳng định calibration tốt. Task FQE Bellman residual còn cao, đặc biệt HalfCheetah; đó là lý do cần kiểm tra convergence trước paper run.

**Claim ledger:** leakage/scaler/grouping là audited; logit correction và horizon boundary là derived + tested; FQE/proposal/gate là implemented + pilot-tested; “giảm rủi ro”, “tăng điểm chung”, “novel paired gate” và “state-of-the-art” chưa supported. Hiệu quả mạnh Hopper-medium trong báo cáo 29/09 vẫn là kết quả exploratory do tác giả cung cấp, chưa independently reproduced.

## Hợp đồng thí nghiệm để thành paper

Primary hypothesis: **sau khi kiểm soát continuation-policy mismatch và probability distortion, tăng coverage sửa action vẫn có thể gây hại; một selector chỉ có ý nghĩa nếu thắng simpler controls dưới cùng dữ liệu/candidate/budget**. H1 bị thu hẹp hoặc bác bỏ nếu policy-aligned value không khác MC control, nếu random sửa cùng coverage có kết quả tương tự, hoặc world gate không thắng direct proposal/Q selector.

| Ưu tiên | Phép thử | Control bắt buộc | Quyết định |
|---|---|---|---|
| P0 | Chạy lại bản cũ với cùng split/norm train-only; chỉ thay preprocessing | Identical initialization/update/loss; full-corpus scaler là historical control | Định lượng ảnh hưởng leakage; chưa implement runner historical control trong PRO |
| P1 | Task FQE vs behavior MC; gamma 1 vs .99; state-only vs time-aware proposal | Cùng train/validation, seeds, capacity/candidate set, declared total optimizer budget | Loại bỏ explanation “chỉ train lâu hơn/khác data” |
| P1 | Termination weighted raw / corrected / unweighted | Cùng train-only weight; Brier/NLL và class-conditional recall trên toàn validation episodes | Tách mathematical prior tilt khỏi actual rare-event calibration; raw weighted historical branch chưa có trong PRO |
| P1 | Coverage 0/.01/.05/.10/.20/1 và C=5/16/64 | Fixed scheduled random, direct proposal, Q selection, model selection | Đo return/termination/actual edits/latency; finite grid chỉ chọn trên validation |
| P2 | Frozen multi-seed confirmation đủ 10 tập | BC1, BC ensemble, direct proposal, Q/world selector, guard; thêm TD3+BC/ReBRAC và FQL chính thức | 8 seeds × 100 episodes, cùng split và model selection budget |
| P2 | Oracle single-edit diagnostics trên development states riêng | Lưu/restore state + reference continuation, cùng action set | Đo selected true advantage, rank correlation, false-positive edit; chỉ diagnostics, không bổ sung training labels |
| P2 | Cross-quality/transfer | Group reset toàn pooled corpus; split/source manifests | Không báo các quality level chung reset như independent transfer |

PRO có sẵn các ablation configs; baseline chính thức, coverage-matched adaptive random control, full oracle integration, crossing seed/reset CI và figure generation **chưa chạy/chưa implement**. Fixed schedule giống nhau là cùng **cơ hội** sửa, không bảo đảm cùng actual edit coverage của guard. Candidate bộ random phụ thuộc proposal đang so; khi so khác model/checkpoint, phải khóa candidate bank trên cùng diagnostic states mới cô lập được selector.

Chọn giới hạn tăng termination và practical effect trước confirmation. Gợi ý để thảo luận: primary guard_p10 phải thắng task và strong simple selector với paired CI, không tăng terminal rate quá tolerance đã khai báo trên Hopper/Walker, và không giảm HalfCheetah ngoài noninferiority margin. Đây là tiêu chí nghiên cứu cần thống nhất, không phải điều kiện acceptance của venue. 8 seeds/100 episodes là protocol đề xuất, không phải bảo đảm đủ statistical power.

Tách hai bảng baseline: (1) re-run matched data/compute, (2) literature values của GFP/FQL và ghi rõ khác budget/split. PRO giữ lại khoảng 10% offline data làm validation/test, còn protocol literature có thể dùng toàn bộ offline corpus; không gọi điểm cao hơn ở bảng (2) là thắng kiểm soát. BC1 là head0 của cùng ensemble training, chưa phải external standalone BC matched compute. PRO hiện dùng Adam LR cố định, khác cosine task schedule của runner cũ; so v1/v2 phải kiểm soát thêm điều này.

## Bố cục manuscript đề xuất

Tên tạm: **When Offline Action Repair Helps: Continuation Policy, Survival Calibration, and Intervention Frequency**.

1. Đặt vấn đề từ hành vi quan sát: cùng controller, sparse repair và dense selection có kết quả khác; report cả kết quả âm.
2. Related work tập trung MBOP/ITPO/decoupled extraction, finite horizon, SPIBB/DPRL và advantage-based constraints. Không claim kiến trúc hai nhánh mới.
3. Audit equations và training/inference mismatch; giải thích weighted-logit identity như correction tiêu chuẩn.
4. Controlled study: value targets × survival estimation × coverage; figure return–termination–coverage và selected true advantage trên diagnostic oracle riêng.
5. Phương pháp tối giản nếu survives controls: paired advantage abstention + explicit budget. Nếu gate không vượt simpler selector, bỏ claim method và viết paper phân tích có kết quả âm tái lập.
6. Limitations: offline support, continuation drift sau nhiều repair, correlated ensemble, 4 environment families, tuning contamination cũ, unmatched reference scores.

Reviewer có thể hỏi “gamma=1 đã biết”, “BC yếu tạo headroom giả”, “gate chỉ giảm coverage”, “oracle đã hướng thiết kế”, “10 tập cùng reset có độc lập không”. Mỗi câu cần một control/figure như bảng trên. **Chưa đủ evidence để nói sẵn sàng main-track**; target venue còn chưa được xác nhận, nên không đoán deadline/rank hoặc khả năng acceptance.

## Lệnh chạy kế tiếp

Chạy từ thư mục `talp_mujoco/`:

```powershell
python code/talp10_protocol.py
python -m pytest code/test_talp10_pro.py -q
python code/talp10_pro.py train --smoke --device cpu --out logs/pro_smoke_new
python code/talp10_pro.py train --config research/pro_configs/pilot_cpu.json --device cpu --out logs/pro_pilot_new
```

Khi đã chọn xong cấu hình trên validation, freeze/training/confirmation trên **cùng môi trường package versions**:

```powershell
python code/talp10_pro.py freeze --config research/pro_configs/confirmatory.json --out logs/pro_confirm
python code/talp10_pro.py train --config research/pro_configs/confirmatory.json --frozen logs/pro_confirm/frozen_protocol.json --device cuda --out logs/pro_confirm
python code/talp10_pro.py test --config research/pro_configs/confirmatory.json --frozen logs/pro_confirm/frozen_protocol.json --checkpoint logs/pro_confirm/hopper-medium.pt --device cuda --out logs/pro_confirm_test
```

Lệnh full GPU và final test ở trên **chưa chạy**. Final test nhận một checkpoint/dataset mỗi lệnh; lặp cho các tập còn lại. Runner không tự tải dữ liệu, không cài pip, không publish. Hướng dẫn Kaggle và artifact package ở [TALP10_PRO_RUNBOOK_20261005.md](TALP10_PRO_RUNBOOK_20261005.md).
