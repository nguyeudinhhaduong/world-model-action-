# Tiền đăng ký: PRO v2.2 với baseline đủ mạnh trên Kaggle — 05/10/2026

Trạng thái: LOCKED (05/10/2026, trước khi chạy Kaggle)
Liên kết ledger: dòng #14
Runner: `code/talp10_pro_kaggle.py` (PLAN nhúng trong file; mọi thay đổi PLAN làm đổi signature)

## 1. Câu hỏi và loại nghiên cứu

- Loại: infrastructure + method pilot (exploratory, chỉ validation panel).
- Câu hỏi: khi BC được train đủ (full corpus, budget DEFAULT của PRO), `guard_p10` có thắng `task`, random cùng coverage và direct-Q không?
- Vì sao chạy lại: kiểm tra tín hiệu pilot 4 × 3 (ledger #12) cho thấy baseline quá yếu nên mọi so sánh selector không diễn giải được:
  - `task` normalized Hopper 35,4 (BC đã biết ≈ 98), HalfCheetah 3,1, Walker 31,6;
  - Hopper ngã 100%;
  - trên Walker, `random_p10` cũng tăng +5,7 [CI +1,6; +13,6], nên phần tăng có thể chỉ do nhiễu sửa một BC yếu;
  - FQE Bellman RMSE 20–63 đơn vị return;
  - validation có 0–1 positive termination.
  Cổng 6 điều kiện 3 (baseline mạnh) chưa đạt. Đây không phải biến thể test-time selection mới; đây là điều kiện tiên quyết để đánh giá cơ chế đã có.

## 2. Giả thuyết bác bỏ được

- B (cổng baseline): trên mỗi tập, `task` normalized ≥ 0,9 × điểm normalized trung bình của behavior policy (episode train). Không đạt → `BASELINE_WEAK`, không kết luận về selector trên tập đó.
- H1: trên các tập qua B, `guard_p10 − task` có paired CI95 theo seed > 0 và `guard_p10 − random_p10` có CI95 > 0 trên ≥ 2/3 tập có termination (Hopper, Walker2d, Ant).
- Bác bỏ H1 (KILL guard như method) nếu `guard_p10 − random_p10` có mean ≤ 0 trên ≥ 2/3 tập có termination qua B.

## 3. Giải thích thay thế và control

| Giải thích thay thế | Control | Mode |
|---|---|---|
| Lợi ích chỉ do sửa ngẫu nhiên | Random cùng lịch cơ hội; báo chênh actual edit rate | `random_p10` |
| Selector đơn giản đủ tốt | Direct-Q, world one-step argmax | `planq_p10`, `plan_p10` |
| BC yếu tạo headroom giả | Cổng B + BC một head | `bc1`, `task` |
| Proposal không cần gate | Proposal trực tiếp | `wvta_p10` |
| Coverage cao gây hại | Sửa mọi bước | `wvta_all`, `plan_all`, `guard_all` |

Giới hạn đã biết: `guard_p10` có thể sửa ít hơn `random_p10` vì abstain và prefix budget. Runner báo chênh edit rate; nếu chênh > 2 điểm phần trăm thì so sánh với random chỉ là gần đúng. Random khớp coverage tuyệt đối chưa có trong PRO.

## 4. Prior art

Không đổi so với [paper review](../TALP10_PRO_PAPER_REVIEW_20261005.md). Novelty: candidate.

## 5. Thiết kế

- Code: `talp10_pro.py` v2.2 (không sửa) + `talp10_pro_kaggle.py` (điều phối, resume, PASTE, tín hiệu cổng 6).
- Dataset: hopper-medium, walker2d-medium, halfcheetah-medium, ant-medium; **full corpus** (`max_episodes=null`).
- Training seed: 501–505.
- Mạng/budget: DEFAULT PRO (batch 1024, hidden 256, depth 3; task/world/value/proposal = 150k/60k/60k/30k update).
- Reset panel: **5.810.000–5.810.049** (block mới, 50 episode/seed/mode). Test panel 2.810.000+ không dùng.
- Modes: 10 mode DEFAULT. Primary: `guard_p10`.
- Nơi chạy: Kaggle GPU, ngân sách 11,3 h/phiên, auto-resume. Thời gian thực đo trong log.
- Output: `/kaggle/working/talp10_pro_kaggle/`; khi kéo về local đặt tại `logs/pro_kaggle_strong_baseline_20261005/`.

## 6. Phân tích đã định trước

- Primary: paired Δ normalized `guard_p10 − task`, bootstrap CI95 theo 5 training seed, conditional trên reset panel.
- Secondary: `guard_p10 − random_p10`, `guard_p10 − planq_p10`, terminal rate, actual edit rate, p05 episode delta.
- Chẩn đoán: task RMSE, FQE Bellman RMSE, Brier termination so với hằng số, số positive.

## 7. Quy tắc quyết định

- GO (sang ablation P1 + confirmation design): B đạt trên ≥ 3/4 tập **và** H1 đạt **và** terminal rate `guard_p10` không tăng quá 0,05 so với `task` trên Hopper/Walker **và** HalfCheetah Δ ≥ −1 normalized.
- KILL: như mục 2 → ghi REJECTED cho guard gate như method; chuyển hướng analysis paper.
- B không đạt trên ≥ 2/4 tập → vòng này là INFRA; sửa BC (lr schedule, budget) trước khi bàn selector.

## 8. Sửa đổi sau khi xem dữ liệu

(Trống.)
