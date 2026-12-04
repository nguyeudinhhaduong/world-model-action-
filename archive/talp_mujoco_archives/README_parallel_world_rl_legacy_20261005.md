# Parallel Decision-Equivalent World–Policy Learning

Đọc [TALP-MuJoCo](../README.md) cho nhánh hiện hành. Mã KeyCorridor có trong
[snapshot Parallel World RL](../../legacy_parallel_world_rl/runs/kaggle_v2_smoke/package/parallel_world_rl.py).

Pipeline RL một-file dùng cho pilot paper. Toàn bộ logic tải dữ liệu, chuẩn hóa,
mô hình, train, evaluate, self-test và đóng ZIP nằm trong
parallel_world_rl.py.

Đây là baseline nghiên cứu, chưa phải bằng chứng novelty hay SOTA.

## Dữ liệu đúng với đề bài

Benchmark chính là Minari
minigrid/BabyAI-KeyCorridorS3R3/optimal-v0:

- 1.000 episode do BabyAI expert bot sinh;
- 62.651 transition, action space Discrete(7);
- observation 7 x 7 x 3 là mã symbolic
  (OBJECT_IDX, COLOR_IDX, STATE), không phải ảnh RGB;
- split whole-episode cố định 800/100/100 bằng SHA256, không leakage;
- giữ observation T+1 và tách riêng terminated/truncated.

Hai bộ phụ được simulator sinh với seed không trùng:

- MiniGrid Memory S11 train/val/test nội suy, S13Random/S17Random ngoại suy;
- CartPole-v1 với các cặp gravity/pole-length train, nội suy và ngoại suy
  không trùng nhau.

Chúng được ghi nhãn exploration/heuristic, chỉ phù hợp cho world/context
pretraining và phân tích thích nghi; không được trình bày như expert benchmark.

Official dataset page:
https://minari.farama.org/datasets/minigrid/BabyAI-KeyCorridorS3R3/optimal-v0/

## Cài môi trường

    python -m pip install minari==0.5.3 minigrid==3.1.0 \
      gymnasium==1.2.3 h5py==3.15.1 torch==2.7.1 numpy==2.2.6

Các phiên bản trên là bộ đã chạy trên Python 3.12.9/Windows trong lần kiểm tra
2026-09-12. MiniGrid ghi hỗ trợ chính thức Linux/macOS; Windows đã chạy smoke
ở workspace này nhưng không phải nền tảng upstream cam kết.

## Chuẩn bị và đóng gói

    python parallel_world_rl.py prepare-data --download --aux-transitions 20000
    python parallel_world_rl.py validate-data
    python parallel_world_rl.py selftest
    python parallel_world_rl.py package-data
    python parallel_world_rl.py validate-package

ZIP đầu ra:

    artifacts/parallel_rl_kaggle_v2.zip

ZIP chỉ chứa một file Python, ba split NPZ, manifest/checksum, README dữ liệu,
tài liệu và license notices. Không chứa thư viện pip, credential hoặc checkpoint.

## Train RL

Smoke end-to-end:

    python parallel_world_rl.py train --method ours_full --smoke --device cpu

Prototype:

    python parallel_world_rl.py train --method ours_full \
      --offline-steps 2000 --online-steps 100000 --seed 20260912

Offline phase là BC + world prediction trên expert demonstrations. Chỉ online
phase recurrent A2C dùng reward thật từ simulator mới là RL. Không gọi BC là RL.
terminated chặn bootstrap; truncated vẫn bootstrap giá trị cuối nhưng luôn reset
GRU ở ranh giới episode.

Các baseline dùng cùng encoder/capacity:

- policy_only
- two_heads_uncoupled
- two_heads_naive_KL
- ours_full
- ours_no_gate
- sdo_pilot
- pairwise_query_control
- pairwise_sdo
- budgeted_pairwise_sdo

V3 pilot dùng `budgeted_pairwise_sdo`: paired queries chạy theo branch-step budget
cố định, action pairs được chọn bằng acquisition rule, evidence được gom theo
reference version và belief cluster, và actor chỉ nhận probability transfer khi
sequential auditor chấp nhận chiều action gap. Ví dụ smoke:

    python parallel_world_rl.py train --method budgeted_pairwise_sdo --smoke \
      --gap-branch-budget 8 --gap-rollout-horizon 2 --device cpu

Policy inference chạy độc lập với world head. World head nhận action query độc
lập. Decision consistency chỉ là regularizer khi train, có support/confidence
gate trong ours_full. Ngưỡng gate được chọn bằng percentile 80 trên validation;
uncertainty vẫn chỉ là proxy lỗi latent, không phải xác suất đã được calibrated.

Evaluate một checkpoint trên toàn bộ validation/test offline và 100 episode online:

    python parallel_world_rl.py evaluate \
      --checkpoint runs/parallel_rl/ours_full_seed20260912.pt \
      --processed-root data/processed --episodes 100

Chạy protocol ablation hoàn chỉnh với 5 seed và cùng ngân sách transition:

    python parallel_world_rl.py study \
      --methods policy_only two_heads_uncoupled two_heads_naive_KL ours_full ours_no_gate \
      --seeds 0 1 2 3 4 --offline-steps 2000 --online-steps 100000 \
      --eval-episodes 100 --out runs/paper_study

Kiểm tra nhanh toàn bộ đường chạy trước khi tốn compute:

    python parallel_world_rl.py study --smoke --device cpu --out runs/eval_smoke

Kết quả nằm trong `evaluation_summary.json`, `evaluation_runs.json`,
`evaluation_summary.csv` và (nếu có matplotlib) `evaluation_summary.png`. Evaluator
dùng cùng seed môi trường cho các phương pháp, deterministic actor, bootstrap CI
2.000 mẫu, IQM, paired delta theo training seed, và từ chối kết luận khi ngân sách
không khớp hoặc có ít hơn 3 paired seed.

## Kaggle

Dataset của bạn đang được Kaggle mount và giải nén tại:

    /kaggle/input/datasets/nguyendinhhaduong/babyai-keycorridors3r3

Chạy một cell:

    !cp /kaggle/input/datasets/nguyendinhhaduong/babyai-keycorridors3r3/parallel_world_rl.py /kaggle/working/parallel_world_rl.py && python /kaggle/working/parallel_world_rl.py kaggle-run --input-root /kaggle/input/datasets/nguyendinhhaduong/babyai-keycorridors3r3/README_DATA.md --out /kaggle/working/parallel_rl --smoke

Không dán toàn bộ file Python vào cell rồi chạy như script. Nếu vẫn dán, bản mới
sẽ bỏ qua đối số `kernel-*.json` của Jupyter thay vì crash; sau đó gọi rõ ràng
`main(["selftest"])`. Cách ổn định nhất vẫn là lệnh shell ở trên hoặc:

    %run /kaggle/input/datasets/nguyendinhhaduong/babyai-keycorridors3r3/parallel_world_rl.py selftest

CLI chấp nhận cả đường dẫn thư mục hoặc chính file README_DATA.md. Nếu Kaggle
giữ nguyên ZIP thay vì giải nén, vẫn có thể dùng --zip với đường dẫn file ZIP.

Dùng --full sau khi smoke thành công. kaggle-run kiểm checksum, chống path
traversal, giải nén vào working và chạy train. Kaggle cần có hoặc cài đúng các
dependency ở trên; code không fallback im lặng.

## Phạm vi paper

Dataset expert này phù hợp cho world-model pretraining và offline BC, nhưng
không đủ để gán nhãn counterfactual cho action ngoài support. Return/success phải
đo online trong simulator. Smoke return không phải kết quả paper; lệnh `study`
mặc định dùng 5 seed, cùng environment-step budget và báo mean + CI/IQM. Evaluator
hiện chỉ kiểm tra giả thuyết coupling cốt lõi trên KeyCorridor; hai giả thuyết
observation shift và physics shift chưa được nối vào training/evaluation nên không
được xem là đã kiểm chứng.

Metadata tải về không khai báo license riêng cho dataset. License phần mềm
Minari/MiniGrid được kèm trong ZIP, nhưng cần xác nhận điều khoản dataset với
Farama trước khi upload Kaggle công khai.

Xem thêm docs/research_notes.md, docs/theory.md và docs/novelty.md.
