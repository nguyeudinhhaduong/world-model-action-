# TALP-C11: critic dài hạn, controls và bản Kaggle độc lập

**Kết luận:** giao C11 v4 một file, chọn duration/reward critic làm candidate
exploratory. Dừng thêm vòng thiết kế vì chưa có gain ổn định vượt BC mạnh và
controls; **chưa SOTA, chưa đủ evidence cho paper method rank A**. Có tín hiệu
Walker, nhưng CI so task vẫn chứa0; ensemble BC còn mạnh hơn. Không đổi tên
MC initialization, reward centering hoặc successor decomposition thành novelty.

User yêu cầu tiếp tục nghiên cứu khi ngủ rồi đóng gói một `.py` không cần source
module bên ngoài. Không tìm thấy source C11 cũ trong workspace/archive filenames;
tên C11 ở đây chỉ bản kế tiếp học từ TALP-10 PRO và runner Kaggle legacy.

## Kết quả đã chạy

[Prereg và amendments](prereg/PREREG_C11_OVERNIGHT_20261006.md) khóa controls,
budget và panels trước run. **6.120 rollout efficacy**, thêm **192 oracle branch
trên12 states**; không tính technical smoke vào efficacy.334.000 grouped optimizer
updates, khoảng23,58 phút training và38,03 phút tổng run/evaluation (không tính
thời gian nghiên cứu/đóng gói và oracle53,1s). Budget CPU90 phút không bị vượt.
Tất cả experiment manifests complete; online final test2.810.000+ không dùng.

| Vòng | Thiết lập | Raw artifact |
|---|---|---|
| Foundation | 4 medium, seed501–503, cap128, thêmBC15k/world6k lên checkpoint cũBC5k/world2k, batch128 | [foundation](../logs/c11_foundation_four_3seed_20261006_v1b/) |
| Critic1 | plain, MC warm-start, potential;6k critic +1.5k proposal;6 paired resets | [round1](../logs/c11_critic_round1_20261006/) |
| Critic2 | plain, MC, duration, double-raw capacity; cùng budget;6 reset mới | [round2](../logs/c11_critic_round2_20261006/) |
| Validation | Cố định4 checkpoint variants vòng2,10 reset mới, không train/tune | [validation](../logs/c11_validation_20261006/) |
| Support control | HalfCheetah, fresh BC20k/64×2/batch128, subset116k train transitions vs full901k | [support](../logs/c11_half_support_control_20261006/) |
| Locked oracle | Plain candidate bank dùng chung cho3 critic vòng1, reset13.810.000,time20 | [oracle](../logs/c11_locked_candidate_oracle_20261006/) |

Cap128 là tổng episode subset qua3 splits, không phải128 train episodes. Controls
cùng train/data/seed/update budget và head0 continuation. Baseline/task returns
bitwise giống nhau trong từng paired panel. Trong so variants, proposal được train
theo critic riêng nên bank closed-loop có thể khác; oracle vòng1 mới khóa bank để
cô lập ranking. Chưa có locked-bank oracle riêng cho duration/capacity.

## Bảng development-validation cuối

Normalized mean từ raw returns,3 training seeds×10 paired resets/dataset.
`task` là head0; mỗi mode p10 có chung schedule và prefix budget0,1.

| Dataset | task/head0 | ensemble BC | plain guard | MC guard (primary) | duration guard | double-raw guard |
|---|---:|---:|---:|---:|---:|---:|
| Hopper-medium | 78,00 | 46,03 | 75,50 | 80,31 | 79,43 | 67,43 |
| Walker2d-medium | 123,24 | 131,72 | 81,86 | 91,90 | 127,06 | 109,98 |
| HalfCheetah-medium | 2,95 | 4,35 | 4,66 | 3,64 | 2,50 | 2,45 |
| Ant-medium | 79,22 | 102,20 | 88,63 | 73,35 | 79,50 | 61,71 |

Duration là secondary candidate; chọn làm default **sau** xem development-validation,
không nâng thành primary confirmatory. Delta duration guard so task:

| Dataset | Delta normalized | BootstrapCI95 theo training seed | Seeds tăng |
|---|---:|---|---:|
| Hopper | +1,43 | [−1,40;4,45] | 2/3 |
| Walker | +3,82 | [−0,88;9,22] | 2/3 |
| HalfCheetah | −0,45 | [−0,81;0,12] | 1/3 |
| Ant | +0,28 | [−10,21;21,13] | 1/3 |

Mean delta4 tasks của duration là+1,27; mean theo3 seeds là−1,66/−3,06/+8,53,
CI bootstrap[−3,06;8,53]. Chỉ là uncertainty conditional trên4 tasks và panel nhỏ,
không phải task-population inference, multiple-testing correction hoặc confirmation.

MC primary mất31,34 điểm trên Walker, CI[−42,95;−19,38], cả3 seeds giảm. Duration
hơn MC guard ở Walker35,16 điểm, CI[22,49;52,16],3/3 seeds: đây là signal so critic
yếu, **chưa thắng BC mạnh**. Không chọn baseline/head tốt nhất bằng online reward
rồi gọi là prereg primary; cảhead0 vàensemble được report.

Raw/CI/edits/termination đầy đủ: [validation analysis JSON](../logs/c11_analysis_20261006/c11_validation_20261006.json),
[CSV](../logs/c11_analysis_20261006/c11_validation_20261006.csv).
Actual coverage khác giữa selectors; không nhận guard thắng ranking chỉ vì hơn
random khi edit counts khác. [Summarizer](../code/summarize_talp_c11.py) tính lại từ
seed×episode returns, kiểm panel/data và equality của task control.

## Tín hiệu yếu và phép thử phân biệt

**Q scale không phải action ranking.** Vòng1 Hopper plain Q trên logged actions
trung bình171,6/91,1/−48,0 raw, MC1.775,5/1.769,4/1.713,2 raw; behavior return ở
offline validation khoảng1.788,9. Hai policy khác nhau nên con số gần nhau không
chứng minh calibration của task. MC là initialization, target cuối vẫn frozen-task
FQE. Bellman RMSE thấp cũng không chứng minh true advantage đúng.

Plain/MC models vòng1 vàvòng2 **bitwise giống nhau ở cả8 checkpoint**: sửa
fingerprint không đổi learning/selector. MC guard Hopper so task đổi từ−12,56
ở panel9.810.000 sang+8,40 ở10.810.000, rồi+2,31 ở validation. Hai development
panels đầu cùng6 resets/chunk6; validation10 resets/chunk5. Không gọi dao động
qua panels là cải thiện do retrain. [Model identity verification](../logs/c11_analysis_20261006/fingerprint_fix_model_identity.json).

**Locked-bank oracle:** cùng16 actions/state và head0 continuation tới actual
horizon, clone native `MjData` để giữ cả cached fields (đặc biệt Ant), wrapper và
RNG. Repeat restoration passed bitwise. Mean world-vs-tail advantage errors raw:

| Dataset | plain world / tail | MC world / tail |
|---|---:|---:|
| Hopper | khoảng0,48 /391,86 | khoảng0,79 /391,93 |
| Walker | khoảng5,35 /1.954,66 | khoảng15,33 /1.961,79 |
| HalfCheetah | khoảng14,78 /330,53 | khoảng101,98 /419,66 |
| Ant | 8,45 /3.305,50 | 58,39 /3.312,69 |

Đây là12 states đã xem, không đại diện toàn distribution. MC direct-Q rank rho
Hopper đều âm trên3 states; HalfCheetah cũng âm. Scale alignment không sửa được
tail advantage error trong probe này. Không dùng oracle labels cho training.
[Probe source](../code/probe_talp_c11.py) và raw diagnostics lưu kiểm lại được.

**BC yếu trên HalfCheetah:** full corpus BC dưới cùng20k updates/64×2 không
giải quyết vấn đề. Trên paired panel14.810.000, head0 subset4,85 so full2,56;
ensemble subset1,59 so full3,07. Loss cuối khoảng0,0984 vs0,0943 nhưng online
return vẫn yếu. Chỉ thêm data chưa đủ trong budget/capacity này; không suy rộng
thành data vô ích hoặc BC không thể tốt. Cần baseline hội tụ/capacity/expressive
policy trước khi dùng headroom HalfCheetah để chứng minh method.

## Cơ chế C11 và prior art

Với frozen policy pi, remaining horizon tau và TRAIN mean reward mu:

\[L^\pi_\tau=\mathbb E\sum_{k<\tau}\gamma^k I_k,\quad
U^\pi_\tau=\mathbb E\sum_{k<\tau}\gamma^k I_k(r_k-\mu),\quad
Q^\pi_\tau=\mu L^\pi_\tau+U^\pi_\tau.\]

I_k là indicator còn sống ở transition k. Normalized U theo TRAIN return scale vs.
Targets dùng đúng head0, với alive=1−genuine termination và tau-next mask0:

\[y_L=1+\gamma\,alive\,\bar L(s',\pi(s'),\tau-1),\]
\[y_U=(r-\mu)/vs+\gamma\,alive\,\bar U(s',\pi(s'),\tau-1).\]

Reconstruction `mu*y_L/vs+y_U` đúng target return gốc, kể cả termination và
horizon. Head L dùng geometric-duration bound×sigmoid; Q/U zero tại tau0.
Đây là identity/parameterization được test, không là guarantee function
approximation học đúng Q hoặc safe policy improvement.

| Nguồn sơ cấp đã đọc | Quan hệ với C11 | Mức novelty |
|---|---|---|
| [Successor Features](https://arxiv.org/html/1606.05312v2),§3/Eq2–3 | Linear reward-feature return decomposition; duration/reward basis là trường hợp hữu hạn đặc biệt | overlapping, không nhận decomposition mới |
| [Reward Centering](https://arxiv.org/abs/2405.09999) | Center rewards đã có | control/conditioning |
| [Episodic Differential TD](https://arxiv.org/html/2605.04368v1) | Reward centering có thể đổi optimal policy trong episodic setting; C11 reconstructs full original return | identity tested, không claim first preservation |
| [Cal-QL](https://arxiv.org/html/2303.05479),§5 và calibration analysis | Dùng behavior reference/MC cho value scale đã có; Cal-QL dùng reference trong conservative regularizer, C11 chỉ warm-start rồi task-FQE | khác objective, MC scale không đủ làm novelty |
| [GFP](https://arxiv.org/html/2512.03973v2),method/AppendixA/Table12 | Strong offline Minari competitor; value-aware flow policy | cần official matched rerun, chưa chạy |

GFP/FQL literature references: Hopper-medium81,9±23,9 /79,6±14,5;
Walker-medium127,6±3,0 /133,7±1,1; HalfCheetah-medium100,2±6,7 /121,3±5,8
(thứ tự FQL/GFP actor). Paper dùng Minari1M steps, batch1024,gamma0,99,
8 seeds×100 evaluation episodes và D4RL normalization. C11 pilot khác split,
subset, capacity, gamma, compute và evaluation size; bảng này chỉ reference,
**không chứng nhận C11 đạt/vượt SOTA**. [Nguồn bảng và protocol](https://arxiv.org/html/2512.03973v2).

## File giao và kiểm tra

[talp_c11_kaggle.py](../code/talp_c11_kaggle.py) chứa mọi code/settings và không
import module TALP/local khác, không argparse/đọc argv. Runtime libraries vẫn
cần; full default giữ torch CUDA của Kaggle. [Runbook](TALP_C11_KAGGLE_RUNBOOK_20261006.md)
chỉ cách attach dữ liệu, paste và resume. GPU full10/5seeds chưa chạy.

Các lỗi packaging được sửa trước bàn giao: thiếu audit constants ở build đầu;
v1 fingerprint dùng repr(frozenset) nên khác PYTHONHASHSEED; notebook dtype/default
device contamination. V4 canonicalize constants, inspect underlying decorated
functions, reset float32/CPU factories, bind source/config/data/packages/RNG device
và input model hash khi evaluate. Save optimizer/sampler states, partial evaluation
chunks, source snapshots và raw episode data. Các failure logs vẫn được giữ.

Suite68 tests: các regression PRO/transport/defect/Kaggle cũ cộng28 C11 tests;
identities tại zero horizon/genuine termination/gamma khác1, TRAIN-only mean,
heldout mutation bitwise invariance, shared prefix budget, unknown config keys,
decorated-code/hash-seed fingerprints, optimizer/sampler partial resume.
Technical smoke thật paste cell không `__file__`/argv có `-f`, chạy từ folder không
có source TALP khác, rồi skip completed ở fresh process. Forced partial pause
update105 và resume được so bitwise với uninterrupted run; proof và hashes ở
[release verification](../logs/c11_release_v4_check_20261006/verification.json).

Code PRO/core/protocol và checkpoints lịch sử không bị sửa. [Research verification](../logs/c11_analysis_20261006/research_verification.json)
giữ counters/data checks; [test log](../logs/c11_tests_20261006_v4.log) giữ full suite.
Skill `$rl-paper-research` đã có bản [portable](../skills/rl-paper-research/SKILL.md)
và cài ở `C:/Users/DUONG/.codex/skills/rl-paper-research`.

## Điều kiện để tiếp tục thành paper

Không thêm penalty/gate tên mới trên cùng dữ liệu đã xem. Hướng duration chỉ
OPEN_WEAK: cần frozen larger-seed panel, strong BC/official FQL hoặc GFP reruns
cùng dữ liệu/compute, locked candidate/support/capacity ablations và actual-coverage
controls. Một analysis paper có thể nghiên cứu scale-vs-advantage failure, nhưng
phải vượt những phân tích value bottleneck/decoupled extraction đã có;12 oracle
states không đủ. Giữ final online test để confirmation sau khi protocol được khóa.

Claim ledger: objective identities/infrastructure **derived+tested**; results
**exploratory**; global superiority, safety, first/novel method và rank-A readiness
**unsupported**. Dừng thiết kế mechanism mới trong session này, không suy ra rằng
mọi ý tưởng RL khả dĩ đều hết cải thiện.
