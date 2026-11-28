# TALP11 Kaggle: audit setting, 8 seed và thay đổi code

Ngày kiểm: **06/10/2026, Asia/Saigon**. Code giao: `../code/talp_c11_kaggle.py`,
version `talp-c11-standalone-20261006-v5-audited`.

**Kết luận:** v4 chưa đúng yêu cầu 8 seed: chỉ 5 seed × 50 episode. V5 đã sửa
thành **8 training seed × 100 paired evaluation episode** cho `full`, đồng thời
sửa lỗi training giữa các seed và duration boundary. Đây là protocol TALP đã
audit; **chưa phải tái lập nguyên thuật toán/setting GFP hoặc FQL**, và full GPU
chưa được chạy trong lượt kiểm này. Novelty hiện tại chưa đủ cho claim method.

## 1. Paper và phiên bản thực sự được đối chiếu

- [GFP, bản paper chính thức](https://simple-robotics.github.io/publications/guided-flow-policy/static/paper/guided-flow-policy.pdf): đọc implementation appendix và bảng Minari.
- [Official GFP repository](https://github.com/Simple-Robotics/guided-flow-policy),
  chốt commit `1abbd5f0e287caf9bda70e7bc655d0a499ac8401`; đọc config, Minari
  loader, mạng, losses, CSV hyperparameters và evaluation. Snapshot + SHA256 từng
  file ở [primary_sources](c11_audit_20261006/primary_sources/download_manifest.json).
- [FQL gốc](https://github.com/seohongpark/fql) khác với FQL được port sang Minari
  trong repo GFP. Không lấy setting Gymnasium/D4RL cũ của FQL áp nguyên cho
  Minari MuJoCo-v5. README FQL cũng phân biệt `normalize_q_loss` mới với bản paper.
- [TD3+BC official implementation](https://raw.githubusercontent.com/sfujim/TD3_BC/main/TD3_BC.py): đối chiếu objective Q + BC. Proposal C11 dùng world score và frozen FQE;
  không phải baseline TD3+BC đầy đủ.
- [Time Limits in RL](https://proceedings.mlr.press/v80/pardo18a.html): đối chiếu
  finite horizon, remaining time, termination và truncation.
- Đối chiếu TALP10 legacy trong báo cáo 25–29/09, PRO defaults/confirmatory config,
  runbook C11 v4, experiment ledger và raw development-validation.
  Đã đọc trực tiếp `code/talp10_kaggle.py` trong archive legacy; CFG và source
  hash được lưu [ở đây](c11_audit_20261006/talp10_legacy_reference.json).

Commit tải về xác định source đã đọc; chưa chứng minh đó là commit tạo bảng paper.
Dataset ID khớp cũng chưa chứng minh byte-level corpus khớp tác giả: paper không
cung cấp toàn bộ SHA256 corpus trong các nguồn đã kiểm.

## 2. Setting nào khớp, setting nào khác

| Thành phần | TALP10 legacy / PRO | C11 v4 trước audit | C11 v5 full | GFP/FQL Minari reference |
|---|---|---|---|---|
| Training seeds | Legacy 401–408; PRO defaults 501–508 | 501–505 | **501–508** | 8, tách tuning |
| Evaluation episodes/seed | 100; PRO Kaggle pilot riêng là 50 | 50 | **100** | 100 ở cuối training |
| Dataset | TALP10: 10 | 10 | 10 | 9 locomotion tasks chung; Ant là auxiliary |
| Batch mỗi seed | 1024 | 1024 | 1024 | 1024 |
| MLP | TALP10/PRO 256×3 | 256×3 | 256×3 | 512×4 |
| Activation | TALP/PRO SiLU | SiLU | SiLU | GeLU |
| Layer norm | Các mạng TALP | Các mạng TALP | Các mạng TALP | Critic; actor khác |
| LR task/critic/proposal | 3e−4 | 3e−4 | 3e−4 | 3e−4 |
| BC LR schedule | Legacy cosine; PRO constant | constant | constant | Constant default |
| World LR | 1e−3 | 1e−3 | 1e−3 | Không có world branch tương ứng |
| Target update | PRO 0,005 | 0,005 | 0,005 | 0,005 |
| Discount / value | PRO finite-horizon γ=1 | γ=1, frozen head0 | Giữ γ=1 | γ=0,99, actor continuation |
| Updates | Legacy370k; PRO150k/60k/60k/30k=300k | Tổng300k phase updates | Giữ tổng300k | 1M joint updates |
| Offline train set | Legacy ≈95%; PRO group ≈90/5/5 | group ≈90/5/5 | Giữ group split | Loader dùng toàn corpus |

Nguồn về evaluation: [GFP appendix](https://simple-robotics.github.io/publications/guided-flow-policy/static/paper/guided-flow-policy.pdf).
Mạng/defaults: [official config](https://raw.githubusercontent.com/Simple-Robotics/guided-flow-policy/1abbd5f0e287caf9bda70e7bc655d0a499ac8401/config/main.yaml).
Batch và task parameters phải lấy qua CSV, không chỉ đọc batch256 trong base YAML;
[official resolver](https://raw.githubusercontent.com/Simple-Robotics/guided-flow-policy/1abbd5f0e287caf9bda70e7bc655d0a499ac8401/hyperparams/hyperparams.py)
áp setting theo task. Đã xuất [9 GFP + 9 FQL configs](c11_audit_20261006/gfp_fql_minari_reference_configs.json).

300k = task150k + world60k + critic60k + proposal30k. Với `duration`, slot
`value_mc=20k` được cộng vào `value=40k`: **60k FQE, không chạy MC warm-start**.
Với `mc_init`, đó là MC20k rồi FQE40k. Joint update GFP và phase update TALP học
những mạng khác nhau; không quy đổi trực tiếp thành FLOPs hay thời gian.

Full danh nghĩa: 10×8×300k = **24 triệu seed-phase updates**; 10×8×100×6 =
**48.000 rollout**. Chưa đo latency/VRAM/khả năng hoàn tất trên Kaggle GPU; budget
11,3 giờ có thể cần nhiều phiên resume. `full` nghĩa không cap corpus trước split,
không nghĩa dùng 100% transition để train.

**Không đổi γ sang 0,99 hoặc tăng mọi phase lên 1M để tự gọi “paper setting”.**
Baseline GFP/FQL phải chạy chính code gốc và config gốc trong môi trường riêng.
Để so có kiểm soát với TALP, cần thêm bản baseline dùng cùng train IDs/panel và
ngân sách đã khai báo. Literature table và matched rerun là hai bảng khác nhau.

## 3. Các lỗi đã sửa

| Finding | Bằng chứng trước sửa | Thay đổi v5 |
|---|---|---|
| Full chỉ 5 seed, 50 episode | CFG và test protocol fail | 501–508, 100 episode |
| Gradient phụ thuộc seed chạy cùng | Test một seed so với nhóm [900,501,777] fail ở cả 5 critic variants | Loss mean trong seed rồi sum; gradient norm clipping riêng từng seed |
| Duration cho L<1 tại live state và L(τ=1) không đúng 1 | Đọc parameterization `bound*sigmoid` | `L=[1+(bound−1)*sigmoid(z)]*I(τ>0)` |
| Reserved test overlap chỉ kiểm `eval_episodes` đầu block | Synthetic overlap ở cuối block100 bị bỏ qua | Kiểm toàn `reserved_panel_size` |
| 1 seed trả CI có độ rộng0 | `boot_ci` trả [mean,mean] | Trả [null,null] |
| h5py không pin | CFG `h5py=None`, khác requirements project | Pin h5py3.15.1 |

Global clipping cũ lấy norm trên parameter tensor chứa tất cả training seeds;
gradient của seed khác có thể đổi clipping coefficient của seed đang xét.
Loss `.mean()` toàn tensor còn thay scale gradient khi đổi số seed; Adam epsilon
khiến không thể coi mọi scale change là bất biến. V5 giữ cùng loss/gradient scale
của một seed khi thêm/bớt/reorder companion seeds. Các BC heads/world members
trong **cùng** training seed vẫn thuộc cùng replica. Loss ghi log nay là tổng các
seed losses: không so số loss thô giữa job có số seed khác nhau.

Duration live state luôn có transition hiện tại, nên với τ≥1:
`1 ≤ L ≤ (1−γ^τ)/(1−γ)`; γ=1 dùng boundτ. V5 áp đúng boundary τ=0 và τ=1.
Reconstruction `Q=μL+vs·U` vẫn giữ Bellman objective gốc, nhưng không chứng minh
neural approximation học đúng Q hoặc ranking.

Không sửa runner PRO/TALP10 ổn định. Source v4 nguyên trạng được lưu
[tại đây](c11_audit_20261006/talp_c11_v4_before_audit.py). Signature v5 khác v4;
**không resume hoặc gọi số v4 là efficacy của v5**. Nếu có output v4 ở đường dẫn
mặc định, đặt `out_dir` mới, ví dụ `/kaggle/working/talp_c11_v5`.

## 4. Data, target và evaluation đã audit

Đã đọc lại **10 corpus, 11.473 episode, 9.995.635 transition**, kiểm T+1, finite
arrays, boundary, action/reward fields qua episode auditor, complete-group split,
metadata env/horizon và SHA256. Tất cả dùng horizon1000; không early truncation;
không collection reset trùng default development panel hoặc toàn reserved test.
Chi tiết từng tập: [corpus_audit.json](c11_audit_20261006/corpus_audit.json).

- Train-only: observation scaler, reward/RTG scale, μ và termination prior.
  Existing heldout-mutation regressions vẫn pass. Group split cố định cho các
  seed: uncertainty này conditional trên cùng data split, không đo split variance.
- Target cuối tiếp tục đúng `m.base`: head0 theo default. Genuine termination
  chặn bootstrap; time-limit cuối có τ-next=0. Không dùng MC behavior value làm
  task value cuối. γ=1 là mục tiêu TALP hữu hạn, khác default benchmark baseline.
- Weighted BCE inference trừ log(weight) đúng identity population; không có
  guarantee calibration tại counterfactual action. Observation clamp±20, action
  mapping theo metadata giữ nguyên; local radius không chứng minh data support.
- Các mode dùng cùng reset IDs, schedule và prefix edit limit. Random được lấy
  từ cùng family candidate trong checkpoint, nhưng **actual edit coverage khác**
  vì guard abstains và trajectory lengths thay đổi.
- Critic gồm 2 heads nhưng gate hiện mean chúng trước khi tính dispersion giữa
  world members. Critic uncertainty chưa được truyền đầy đủ tới gate; ensemble
  spread không phải CI và không xử lý đồng thời max trên16 candidates.
- D4RL reference constants cho Hopper/Walker/HalfCheetah khớp
  [official Minari normalization](https://raw.githubusercontent.com/Simple-Robotics/guided-flow-policy/1abbd5f0e287caf9bda70e7bc655d0a499ac8401/envs/minari_utils.py).
  Ant không có row cùng protocol trong bảng locomotion GFP đã kiểm, cần report riêng.
- C11 chỉ chạy development-validation. `test_seed0` là vùng bảo lưu, **không phải
  một job test đã implement**. Full 501–508 gồm seed501–503 đã dùng development;
  không gọi chúng là 8 seed chưa dùng tune theo yêu cầu final evaluation của paper.

## 5. Kết quả cũ tính lại, không gán cho bản mới

Recompute raw v4 validation cho 4 medium×3 seeds×10 resets khớp **toàn bộ JSON
analysis cũ**, kiểm data SHA256 so corpus hiện tại. Bootstrap theo training seed,
20k resamples; exploratory, conditional trên task/reset panel, không multiple-test
correction. CI với3 seeds rất thô. Xem [raw contrasts](c11_audit_20261006/duration_contrasts.json).

| Dataset | Duration guard − head0 [CI95] | − ensemble BC | − random [CI95] |
|---|---:|---:|---:|
| Hopper-medium | +1,43 [−1,39;4,45] | +33,40 | +2,49 [−3,51;9,45] |
| Walker2d-medium | +3,82 [−0,88;9,22] | **−4,66** | +16,18 [10,00;27,59] |
| HalfCheetah-medium | −0,45 [−0,81;0,12] | −1,86 | **−1,74 [−3,57;−0,51]** |
| Ant-medium | +0,28 [−10,21;21,13] | −22,70 | **−20,63 [−32,42;−6,30]** |

Mean4 datasets so head0 **+1,27 [−3,06;8,53]**. Walker guard thua ensemble cả3
seed, CI [−8,03;−0,36]. Random comparisons chưa cô lập ranking vì coverage không
khớp; kết quả âm vẫn không ủng hộ claim guard thắng controls. Baseline HalfCheetah
rất yếu ở pilot trước; không lấy headroom đó làm bằng chứng method. Duration
được chọn sau development-validation, không phải primary confirmation.

## 6. Kiểm tra đã chạy trong lượt này

- Trước sửa: existing C11 suite **28 pass**; 7 regression mới **fail** đúng các
  lỗi full settings, seed dependence và reserved overlap.
- Sau sửa: **70 tests pass** trên C11, PRO, residual transport và Bellman defect.
  Bao gồm thêm duration boundary, single-seed CI, tất cả5 variants khi companion
  seeds đổi, heldout invariance, notebook fingerprint và training resume.
  [Test log](c11_audit_20261006/tests_after.log).
- Pasted-cell thật trên CPU: không `__file__`, argv có `-f kernel.json`, 8 seed,
  2 resets,6 modes, **96 technical rollout**, manifestcomplete; raw fields đều
  [8,2]. [Verification](c11_audit_20261006/smoke_8seed_verification.json).
- Audit corpus và recompute historical log không mở panel mới. Smoke dùng
  reset8.810.000–8.810.001 đã xem; final2.810.000–2.810.099 vẫn giữ.

Tests chứng minh correctness của những thuộc tính được kiểm; CPU smoke không
chứng minh convergence, CUDA memory/latency, gain của v5 hoặc novelty.

Tái chạy từ workspace root:

```powershell
python -X utf8 -u talp_mujoco/code/run_talp_cpu.py --windows-no-wmi --threads 2 pytest talp_mujoco/code/test_talp_c11_kaggle.py talp_mujoco/code/test_talp10_pro.py talp_mujoco/code/test_talp10_residual_transport.py talp_mujoco/code/test_talp10_bellman_defect.py -q --basetemp talp_mujoco/logs/pytest_c11_audit_new
python -X utf8 -u talp_mujoco/code/run_talp_cpu.py --windows-no-wmi --threads 2 "talp_mujoco/result research/c11_audit_20261006/audit_artifacts.py"
python -X utf8 "talp_mujoco/result research/c11_audit_20261006/verify_release.py"
```

WMI fallback chỉ nằm trong process theo lỗi Windows đã chẩn đoán của workspace.
Full config đã xuất: [resolved_full_config.json](c11_audit_20261006/resolved_full_config.json).
Đánh giá hướng nghiên cứu: [novelty review](TALP11_NOVELTY_REVIEW_20261006.md).
