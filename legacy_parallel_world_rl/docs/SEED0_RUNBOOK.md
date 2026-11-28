# Lệnh chạy seed 0 cho mã hiện tại

Các lệnh này dùng method/CLI đang có trong `parallel_world_rl.py`. Bản v2 đã có
episode bootstrap, exact greedy transport, checkpoint frozen reference và
`pairwise_sdo` simulator supervision. Calibration độc lập và fixed update
scheduling trong [thiết kế ICML](ICML_MODEL_DESIGN.md) chưa hoàn tất. Xem
[log audit v2](../ICML_LOG_AUDIT_AND_V2.md).

## Chọn cách chạy

Nếu vẫn còn hai checkpoint từ log cũ, dùng mục 1 để đánh giá nhiều episodes hơn mà không train lại. Nếu đã mất checkpoint hoặc muốn kiểm tra khả năng tái lập, dùng mục 2. Chạy lại nguyên seed và cấu hình không phải một thay đổi có cơ sở để kỳ vọng điểm cao hơn.

Các cell giả định đã nạp code hiện tại và có hàm `main`. Nếu dùng file Python trong notebook, import `main` từ đúng bản file đã tải lên; đừng vô tình dùng bản trong ZIP cũ. Bật GPU Kaggle; local workspace hiện có PyTorch CPU nên chưa chạy CUDA tại đây.

## 1. Đánh giá lại checkpoint cũ, không train lại

Giữ training seed 0 trong checkpoint; tăng evaluation lên 200 episodes từ dải seed mới để thăm dò độ ổn định. Kết quả này vẫn chỉ là một training run. Khi dùng nó chọn thiết kế, xem dải seed này là development evaluation.

```python
main([
    "evaluate-suite",
    "--checkpoint-dir", "/kaggle/working/improved_seed0/checkpoints",
    "--processed-root",
    "/kaggle/input/datasets/nguyendinhhaduong/babyai-keycorridors3r3/data",
    "--out", "/kaggle/working/seed0_eval200_v1",
    "--episodes", "200",
    "--seed", "30280912",
    "--device", "cuda",
])
```

Thư mục checkpoint cần chỉ chứa các checkpoint muốn so sánh. Nếu Kaggle session cũ đã mất, tải lại checkpoint đã lưu và thay đường dẫn. Chọn output mới nếu thư mục trên đã chứa kết quả cần giữ.

## 2. Tái chạy đúng cấu hình log cũ

Training seed 0; evaluation seed start 20280912; 500 offline updates; 20.000 online steps; batch size 8; learning rate 0.0003; BC replay weight 0.5; 20 evaluation episodes. Chạy cả hai method để so sánh trong cùng môi trường thực thi.

```python
main([
    "study",
    "--processed-root",
    "/kaggle/input/datasets/nguyendinhhaduong/babyai-keycorridors3r3/data",
    "--out", "/kaggle/working/seed0_reproduction_v1",
    "--methods", "policy_only", "ours_full",
    "--seeds", "0",
    "--offline-steps", "500",
    "--online-steps", "20000",
    "--batch-size", "8",
    "--learning-rate", "0.0003",
    "--online-bc-weight", "0.5",
    "--eval-episodes", "20",
    "--eval-seed", "20280912",
    "--device", "cuda",
])
```

Cấu hình này khớp log, nhưng chưa xác minh code hash, GPU model và toàn bộ dependency versions của run Kaggle cũ nên không hứa tái lập bit-for-bit. Lưu code SHA256, dependency versions, GPU, dataset hash cùng output.

Action mask giữa rollout và A2C loss đã thống nhất. Update scheduling vẫn theo
episode, nên số update và demonstration transitions phát sinh có thể khác giữa
method. Sau thay đổi v2 phải chạy lại cả baseline và SDO; không so SDO mới với
checkpoint lịch sử.

## 3. Ablation hiện có, chỉ khi cần tìm nguyên nhân

Nếu đã có kết quả cũ và muốn biết world auxiliary loss hay coupling đang giúp/hại, cell này chạy ba method seed 0. Đây là thí nghiệm bổ sung, không cần chạy nối tiếp mục 2 chỉ để lặp lại hai checkpoint.

```python
main([
    "study",
    "--processed-root",
    "/kaggle/input/datasets/nguyendinhhaduong/babyai-keycorridors3r3/data",
    "--out", "/kaggle/working/seed0_ablation_v1",
    "--methods", "policy_only", "two_heads_uncoupled", "ours_full",
    "--seeds", "0",
    "--offline-steps", "500",
    "--online-steps", "20000",
    "--batch-size", "8",
    "--learning-rate", "0.0003",
    "--online-bc-weight", "0.5",
    "--eval-episodes", "200",
    "--eval-seed", "30280912",
    "--device", "cuda",
])
```

## Đọc kết quả

Mốc log cũ: policy_only return 0.5605, success 14/20; ours_full return 0.5245, success 13/20. Đừng dùng return training hoặc offline accuracy thay evaluation return để nói model tốt hơn.

Đọc `evaluation_summary.json` và `evaluation_runs.json` ở output tương ứng. Với mục 2/3 chúng ở thư mục con `evaluation`; với mục 1 nằm trực tiếp trong output. So sánh hai method trong cùng evaluation seed set. Mean return delta dương là tín hiệu trên pilot, không phải bằng chứng qua nhiều training seeds; một episode thành công thay đổi đã tương đương 5 điểm phần trăm khi chỉ có 20 episodes.

Giữ toàn bộ paired episode returns, success flags, checkpoint và log. Không chạy nhiều lần rồi chỉ chọn lần cao nhất. Không có success threshold cố định như 90% tự quyết định bài có đủ ICML hay không.

## 4. Chạy Pairwise-SDO v2 trên Kaggle

Kiểm tra nhanh toàn bộ đường simulator clone, gap loss, checkpoint và evaluator:

```python
main([
    "study", "--smoke",
    "--processed-root",
    "/kaggle/input/datasets/nguyendinhhaduong/babyai-keycorridors3r3/data",
    "--out", "/kaggle/working/pairwise_sdo_v2_smoke",
    "--methods", "pairwise_query_control", "pairwise_sdo",
    "--gap-query-rate", "0.10",
    "--gap-rollout-horizon", "16",
    "--device", "cuda",
])
```

Pilot seed 0 có query-matched control:

```python
main([
    "study",
    "--processed-root",
    "/kaggle/input/datasets/nguyendinhhaduong/babyai-keycorridors3r3/data",
    "--out", "/kaggle/working/pairwise_sdo_v2_seed0",
    "--methods", "sdo_pilot", "pairwise_query_control", "pairwise_sdo",
    "--seeds", "0",
    "--offline-steps", "500",
    "--online-steps", "20000",
    "--batch-size", "8",
    "--learning-rate", "0.0003",
    "--online-bc-weight", "0.5",
    "--gap-query-rate", "0.05",
    "--gap-rollout-horizon", "64",
    "--gap-weight", "1.0",
    "--eval-episodes", "200",
    "--eval-seed", "30280912",
    "--device", "cuda",
])
```

`pairwise_query_control` dùng cùng paired branch access nhưng bỏ gap loss.
`sdo_pilot` không dùng branch access, vì vậy chỉ là mốc factual-only; evaluator
sẽ đánh dấu ngân sách simulator không khớp khi so trực tiếp nó với
`pairwise_sdo`. Chi phí thật nằm trong `counterfactual_branch_steps` và
`paired_gap_queries` của checkpoint/report.
