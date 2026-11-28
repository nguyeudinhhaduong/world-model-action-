# Đọc log TALP để tìm khâu yếu

Các chỉ số mới nằm trong mỗi sự kiện `train_step` của file JSONL, gồm `policy`,
`fit_diagnostics`, `decision_geometry`, `critic`, `representation`, `gradients`
và `validation`. CLI `train` ghi gradient của từng module ở mọi mốc log theo mặc
định; dùng `--no-debug-components` nếu cần giảm log. Hàm
`run_kaggle_notebook(...)` vẫn bật log gradient.

## Chạy

```powershell
python code/nghien_cuu_talp_mujoco.py --data-root data_minari train --smoke --method transport --out logs/runs_talp_mujoco/diagnostic_smoke.pt --log-every 1
python code/nghien_cuu_talp_mujoco.py --data-root data_minari compare --checkpoint logs/runs_talp_mujoco/diagnostic_smoke.pt --episodes 20 --modes mixed fixed endpoint no_talp --out logs/runs_talp_mujoco/diagnostic_compare.json
```

Smoke chỉ kiểm tra pipeline. Khi đọc hiệu năng, dùng checkpoint đã train đủ lâu
và số episode/seed theo protocol nghiên cứu. Checkpoint legacy cần bỏ `endpoint`
khỏi `--modes`.

## Bảng chẩn đoán

| Dấu hiệu | Trường cần xem | Giả thuyết cần kiểm tra |
|---|---|---|
| Task action học kém | `bc_action_rmse`, `validation.fit_diagnostics.bc_action_rmse` | BC/backbone yếu; so với BC riêng và xem độ lệch train/VAL. |
| Mixing làm xa hành vi | `executed_action_rmse` so với `bc_action_rmse`, `proposal_action_rmse`, `executed_task_rms` | Đề xuất hoặc beta kéo hành động ra khỏi vùng dữ liệu. |
| World model không thêm giá trị | `latent_next_rmse` so với `latent_identity_rmse` trên VAL | Nếu số thứ nhất không thấp hơn số thứ hai, mô hình dynamics không thắng dự báo giữ nguyên latent. |
| Reward/done học yếu | `reward_mae`, `done_brier`, `done_true_rate`, `P(done|terminal)`, `P(done|alive)` | Với terminal hiếm, loss tổng có thể che giấu việc done head bỏ qua lớp dương. |
| Critic thiếu căn cứ | `critic_td_mae`, `critic_td_bias`, `critic_td_large_fraction`, `ensemble_disagreement` | TD residual lớn hoặc lệch dấu; đây chỉ là fit trên hành động có trong dữ liệu. |
| Gate không hoạt động | `gate_acceptance`, `candidate_no_gain_fraction`, `gate_first_all_nonpositive_fraction`, `gate_first_disagreement_fraction`, `gate_first_nonfinite_fraction` | Phân biệt không có candidate tốt với critic đồng loạt bác bỏ hoặc bất đồng ngay cạnh đầu. |
| Can thiệp quá mạnh | `gate_partial_prefix_fraction`, `gate_prefix_fraction_mean`, `proposal_clipped_fraction`, `executed_task_rms` | Kiểm tra giới hạn proposal và đường beta trước khi tăng mức trộn. |
| Nhánh nào không học | `gradients.*.l2`, `gradient_tensor_count`, `finite` | Gradient gần 0 kéo dài có thể do loss không truyền đến head hoặc gate làm nghẽn tín hiệu. |
| Episode rơi sớm | `episode_diagnostics`: `length`, `beta_mean`, `intervention_fraction`, `action_shift_rms_mean`, `predicted_critic_gap_mean`, `terminal_observation` | Đối chiếu episode rơi sớm với mức can thiệp và dự đoán critic, rồi kiểm tra bằng ablation task/no-TALP cùng seed. |

Trong dòng console, `latent=model/identity` là hai RMSE ở trên; số model nên
nhỏ hơn số identity. `critic_gap` là chênh lệch **do critic dự đoán**, không phải
return phản thực. Khóa JSONL cũ `selected_factual_gap` được giữ để tương thích
nhưng cũng chỉ là chênh lệch critic; legacy luôn ghi 0 ở khóa này. Khi evaluate,
`executed_action_critic_gap_mean` chấm hành động đã trộn trên critic tại trạng
thái gốc, nhưng vẫn không phải kết quả thật của hành động thay thế.

`compare` in thêm chênh lệch return ghép cặp, tỷ lệ episode thua, và trung bình
10% chênh lệch tệ nhất. `episode_diagnostics` cho phép xem từng episode trong
JSON. Một episode có return thấp và beta cao chỉ là tín hiệu điều tra: policy
khác tạo quỹ đạo khác, nên không thể quy lỗi nhân quả cho từng lần can thiệp từ
log này. `delta_batch` ở VAL so một training batch ngẫu nhiên trước cập nhật với
validation sau cập nhật; không phải generalization gap chính xác. Khoảng tin cậy
bootstrap theo episode chỉ áp dụng cho một checkpoint, không đo biến thiên seed
huấn luyện.

## Ví dụ từ checkpoint pilot 800 bước hiện có

Đánh giá lại toàn bộ validation theo episode bằng các trường mới cho thấy:

| Checkpoint | VAL accept | VAL action shift RMS | VAL latent/identity RMSE | Return mixed/task (20 episode) |
|---|---:|---:|---:|---:|
| legacy seed 7 | 99,9% | 0,0099 | 0,0604 / 0,1559 | 117,30 / 136,85 |
| transport seed 7 | 3,8% | 0,0009 | 0,0604 / 0,1558 | 137,65 / 137,65 |
| transport seed 17 | 99,9% | 0,0289 | 0,0636 / 0,1780 | 97,25 / 128,60 |

Đây là tín hiệu ưu tiên kiểm tra **gate và độ lệch hành động**, vì dynamics
trên hành động factual đã tốt hơn mốc identity ở cả ba checkpoint, còn gate
chấp nhận gần như mọi điểm trong hai run giảm return mạnh. Bảng chưa xác định
được hành động cụ thể nào gây hại. Cần audit can thiệp theo trạng thái hoặc
ablation với seed đánh giá ghép cặp để kiểm tra giả thuyết đó.

## Audit pure-offline bổ sung cho phương pháp `closure`

`gate_first_closure_veto_fraction` là tỷ lệ critic đồng ý cải thiện ở cạnh đầu
nhưng điểm `critic_gap - abs(critic_gap - model_backup_gap)` không vượt margin.
`selected_closure_score`, `selected_backup_gap` và `selected_closure_defect`
lần lượt cho biết điểm được chọn, chênh lệch backup và độ bất đồng của chúng.
Đây đều là dự đoán học được, không phải lợi ích thực của hành động thay thế.

Ba script audit độc lập nằm trong bundle mới:

```powershell
python code/talp_support_audit.py --checkpoint PATH_TO_CHECKPOINT --out logs/support.json
python code/talp_rollout_audit.py --checkpoint PATH_TO_CHECKPOINT --out logs/rollout.json
python code/talp_mode_offline_audit.py --checkpoint PATH_TO_CHECKPOINT --out logs/modes.json
```

Script thứ nhất đo khoảng cách hành động đến các hành động đã ghi tại các trạng
thái lân cận; script thứ hai đo sai số latent 1/5/10/20/50 bước bằng **hành động
đã ghi**, đồng thời ghi tỷ lệ dự đoán hữu hạn; script thứ ba chấm các mode trên
validation states bằng critic và one-step backup. Cả ba chỉ đọc Minari offline.
Không dùng chúng như ước lượng return off-policy hay bằng chứng nhân quả.
