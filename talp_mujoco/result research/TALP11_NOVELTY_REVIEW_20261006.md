# TALP11: cái gì mới và có nên nghiên cứu tiếp?

**Đánh giá ngày06/10/2026: C11 hiện chưa đủ novelty/evidence cho một paper method
mạnh. Nên nghiên cứu tiếp theo hướng kiểm tra lỗi xếp hạng có điều kiện theo
survival/duration; chưa nên chạy một bảng lớn rồi gọi decomposition hiện tại là
đóng góp mới.** V5 audit sửa correctness/protocol, chưa tạo ra evidence về method.

Đọc cùng [audit và thay đổi code](TALP11_KAGGLE_AUDIT_20261006.md),
[experiment ledger](../research/EXPERIMENT_LEDGER.md) và
[báo cáo C11 trước audit](../research/TALP_C11_RESEARCH_20261006.md).

## 1. C11 thực sự thêm gì so với TALP10?

| Thành phần | Khác biệt thực tế | Phân loại đóng góp |
|---|---|---|
| Duration critic | Học L = discounted alive duration và U = centered return; reconstruct Q | Candidate parameterization; prior-art overlap cao |
| MC warm-start | Khởi tạo bằng behavior MC rồi quay lại frozen-task FQE | Optimization control, không phải value target mới |
| Head0 continuation | Reference chính là head0, report thêm ensemble | Protocol/baseline choice; không tự là algorithm novelty |
| Capacity controls | Plain/potential/double_raw bên cạnh duration | Experimental design |
| Standalone Kaggle | Onefile, no argv/local imports, fingerprint và resume | Infrastructure |
| 8 seed và clipping riêng | Sửa protocol và independence giữa training replicas | Correctness/infrastructure |

Train-only normalization, finite-horizon task FQE, termination logit correction,
time-aware proposal, paired guard và prefix budget đã có ở PRO. Không liệt kê
lại chúng thành đóng góp riêng của C11. Nhiều phase train hơn cũng cần control
cùng compute trước khi gán improvement cho cơ chế.

## 2. Prior art gần nhất, đã mở lại nguồn sơ cấp

Tìm theo phương trình/objective, không chỉ tên TALP. Mức đọc dưới đây không có
nghĩa đã reproduce mọi công trình; search không chứng minh “chưa ai làm”.

| Nguồn, mức đọc | Quan hệ với C11 / claim dễ trùng | Khác biệt phải chứng minh |
|---|---|---|
| [Successor Features](https://arxiv.org/html/1606.05312v2), method equations | Linear reward-feature decomposition Q=ψᵀw; duration và centered reward là một basis hữu hạn | Task-specific conditioning/ranking gain ngoài SF-style control |
| [Reward Centering](https://arxiv.org/html/2405.09999), method/abstract | Center reward để cải thiện conditioning đã có | Centering control cùng target và capacity |
| [Episodic Differential TD](https://arxiv.org/html/2605.04368v1), abstract + method | Đã xét centering trong episodic setting và policy invariance | Reconstruct objective gốc là requirement, chưa thành novelty |
| [Time Limits](https://proceedings.mlr.press/v80/pardo18a.html), proceedings/abstract | Time-aware finite-horizon value | Câu hỏi quyết định cụ thể ngoài thêm τ |
| [Decoupling Policy Extraction](https://arxiv.org/html/2608.20909), proposal/reranking/diagnostics sections | Frozen BC proposals, critic ranking, random candidate control, candidate-budget trade-off | Cơ chế/phenomenon đặc thù có predictive evidence |
| [RankQ](https://arxiv.org/html/2605.11151), ranking objective + experiments | TD cộng pairwise action ranking đã có, trong offline-to-online | Pure-offline supervision và ranking mechanism thực sự khác |
| [ARMOR](https://arxiv.org/abs/2211.04538), abstract | Relative policy improvement so với arbitrary baseline | Assumptions và guarantee mới; không lấy mean−std làm bound |
| [DPRL](https://proceedings.mlr.press/v258/sharma25a.html), proceedings/abstract | Decision-point selection và defer khi support yếu | Confidence/support mechanism cụ thể ngoài abstention |
| [BCOL, NeurIPS2023](https://proceedings.neurips.cc/paper_files/paper/2023/file/121db870b0470dd63bb5bc59c724275a-Paper-Conference.pdf), §2–3 | Counterfactual budget; value/policy có budget state; dynamic programming quyết định khi nào lệch behavior | **Budget-aware critic không phải novelty tự thân** |

BCOL là nguồn bổ sung quan trọng chưa có trong ledger cũ. C11 dùng frozen learned
BC/head0 và prefix fraction; BCOL có formulation riêng. Khác reference/prefix
constraint chưa đủ cho “new budgeted offline RL”. Phải so baseline đã có budget
Bellman update và chỉ ra contribution vượt một adaptation hữu hạn tiêu chuẩn.

Các nguồn GFP/FQL/TD3+BC được kiểm về benchmark và objective trong audit. Không
gộp literature scores với rerun, không nói C11 thắng SOTA từ pilot khác data/budget.
MVE/STEVE/MOPO vẫn là required controls nếu mở rộng horizon hoặc dùng ensemble
uncertainty; không coi việc tăng số world/critic combinations là mới.

## 3. Evidence hiện có đang nói gì?

Raw v4 development-validation tính lại cho mean4 medium **+1,27 normalized** so
head0, CI seed **[−3,06;8,53]**. Tất cả4 task CI so head0 chứa0. Walker có signal
so random/direct-Q, nhưng duration guard thấp hơn ensemble BC **4,66 điểm**, cả3
seed đều thua. HalfCheetah và Ant duration guard thua random; coverage khác nên
chưa cô lập lỗi selector, nhưng rõ ràng chưa đủ bằng chứng thắng simpler controls.

MC sửa scale mà chưa sửa ranking ổn định; duration chọn sau khi xem validation.
Locked-bank oracle trước chỉ12 states và chưa kiểm riêng duration/capacity.
HalfCheetah pilot BC rất yếu; full-support control cùng small-model budget cũng
chưa giải quyết được. “Q gần MC”, “Bellman loss nhỏ” và “world RMSE nhỏ” không
chứng minh chọn action đúng. Các số này là v4 exploratory, **không phải v5 efficacy**.

Claim ledger hiện hợp lý:

- `audited/tested`: preprocessing isolation, horizon/termination identities,
  8-seed protocol, companion-seed invariance trên CPU test, notebook execution.
- `derived`: Q=μL+U giữ original-return Bellman target; live duration boundary.
- `exploratory`: signal duration trên Walker so critic/control yếu hơn.
- `overlapping`: reward decomposition, centering, finite horizon, reranking, budget.
- `unsupported`: safe improvement, general ranking improvement, novelty method,
  SOTA và khả năng hoàn tất full benchmark trên một Kaggle session.

## 4. Hướng nên nghiên cứu: survival-sensitive ranking, trước khi thêm module

**Giả thuyết H:** phần sai quyết định của action repair tập trung ở việc ước lượng
chênh lệch survival/duration và centered reward có tương quan; calibration của Q
riêng lẻ không dự đoán tốt sign/regret của paired advantage. Duration representation
chỉ hữu ích nếu cải thiện đại lượng quyết định này dưới cùng candidate bank.

Với a0 là frozen reference và U ở raw reward units:

\[
A^\pi_\tau(s,a)=\mu\,[L^\pi_\tau(s,a)-L^\pi_\tau(s,a_0)]
                  +[U^\pi_\tau(s,a)-U^\pi_\tau(s,a_0)].
\]

Nếu εL, εU là lỗi **paired differences**, lỗi advantage là μεL+εU. Tương quan
giữa hai lỗi có thể làm error giảm hoặc tăng. Đây là phép phân tích đại số tiêu
chuẩn, **chưa phải theorem mới**. Câu hỏi có thể mới nằm ở dự đoán và thực nghiệm
phân biệt: khi nào duration calibration làm ranking tốt hơn/tệ hơn, và vì sao
counterfactual ranking không đi cùng factual Bellman fit.

Một candidate sau chẩn đoán là gate dùng paired score trên tất cả world×critic
members, với joint dispersion của `μΔL+ΔU`, thay vì chỉ world spread sau mean
critic. **Đây chỉ là control/candidate**, vì ensemble propagation và covariance
đều có prior art. Muốn nâng thành method cần bổ sung learning signal hoặc risk
criterion khác có chứng cứ; đổi `std` thành covariance, min hoặc tên mới không đủ.

Một điểm toán học cần giữ đúng: với **true** finite-horizon baseline advantage,
performance-difference identity cho `return(repair)−return(base)` bằng expected
sum của baseline advantages dọc trajectory repair. Nếu mỗi executed action có
true advantage không âm tại mọi state thực sự gặp, repeated repair vẫn cải thiện
expected return. Vì vậy frozen-baseline continuation không tự là lỗi toán học.
Vấn đề C11 là estimated ranking không được bảo đảm đúng trên states/actions đó;
single-edit diagnostic và ensemble agreement chưa xác lập điều kiện đồng thời
này. Identity tiêu chuẩn cũng không phải novelty của TALP.

Offline heldout Bellman error không tự cho true counterfactual advantage labels.
Không áp conformal/CI guarantee ngoài support mà thiếu exchangeability/coverage
assumptions. Nếu dùng simulator branch labels để train/tune selector, phải gọi
đúng là simulator-assisted, không nhận claim thuần offline. Oracle chỉ dành
diagnostic trên development; confirmation panel tiếp tục giữ riêng.

## 5. Vòng thử tiếp theo cụ thể — DRAFT, chưa frozen/chưa chạy

1. **Baseline trước:** full-corpus BC/head0/ensemble trên4 medium; logging học theo
   budget, checkpoint cuối và offline action-error diagnostics. Không chọn head
   tốt nhất bằng final reward. Cần FQL/GFP official matched reruns và simple
   TD3+BC/ReBRAC khi làm paper comparison. Batch/model/split/budget phải report.
2. **Khóa support để xét critic:** freeze reference và một candidate bank dùng
   chung; plain/duration/double_raw có cùng critic update budget. Proposal khác
   theo critic sẽ là vòng end-to-end riêng, tránh lẫn proposal gain với ranking.
3. **Diagnostic nhỏ:** 4 tasks×3 development training seeds×2 states/seed,
   16 actions/state =384 actions. Chọn states trước khi đọc advantage, gồm time
   sớm/muộn; lưu native MuJoCo state/wrappers/RNG và replay reference. Có thể đo
   một action rồi BC, và một action rồi fixed repair policy để tách continuation
   estimands. Không mặc định labels một-edit giải thích đầy đủ closed-loop return.
4. **Primary diagnostic:** selected true paired advantage và false-positive edit
   rate; report duration error, centered-return error, covariance, rank rho và
   selection regret. Controls: plain, duration, double_raw, direct-Q, random từ
   bank và τ-aware centering/potential. Log raw branches cả kết quả âm.
5. **Ablation quyết định:** world-only spread hiện tại vs full world×critic scalar
   spread vs duration-component joint spread; loss-weight/capacity control cùng
   compute. Nếu scalar-spread hoặc double_raw giải thích gain, bỏ claim duration
   mechanism. Cần actual edit-count/perturbation controls cho closed-loop policy;
   shared schedule chỉ khớp opportunity.
6. **Decision rule trước run:** chỉ tiếp tục method nếu duration cải thiện ranking
   so plain/capacity control trên nhiều task, và end-to-end thắng frozen strong BC
   cùng random/simple selector. Nếu gain chỉ Walker so MC critic yếu, hoặc mất
   khi khóa bank/capacity, dừng claim method; giữ analysis finding nếu tái lập.
7. **Sau development mới confirmation:** exact source/config/data/package hashes,
   8 training seeds mới chưa dùng chọn thiết kế,100 resets/seed; primary và margin
   được chốt trước. Training501–503 đã xem nên không dùng toàn501–508 để nhận
   “untuned final seeds”. Chọn/reset block mới chỉ sau kiểm registry/logs; draft
   này không tiêu thụ hay tự đánh dấu một panel mới là untouched.

Budget pilot cần chốt theo GPU đo thực tế, không suy từ vài update CPU. Vòng này
là đề xuất có điều kiện, chưa là preregistered confirmatory experiment.

**Khuyến nghị thực tế:** dùng v5 để loại lỗi triển khai và kiểm baseline đủ mạnh;
ưu tiên một study phân biệt survival-ranking với Q scale. Nếu không tìm được
gain/cơ chế ngoài listed prior art, viết analysis paper với hiện tượng tái lập và
kết quả âm, thay vì tiếp tục đặt tên cho một guard/decomposition đã có.
