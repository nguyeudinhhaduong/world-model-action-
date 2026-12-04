# Tiền đăng ký: <chủ đề> — <DD/MM/YYYY>

Trạng thái: DRAFT | LOCKED (<ngày giờ khóa>) | EXPLORATORY (đã sửa sau khi xem dữ liệu)
Liên kết ledger: dòng #<n>

## 1. Câu hỏi và loại nghiên cứu

- Loại: method / analysis / infrastructure
- Câu hỏi:
- Vì sao không trùng các dòng REJECTED trong ledger:

## 2. Giả thuyết bác bỏ được

- H1: Nếu … thì trên <dataset> mode `<primary>` thắng `<control>` với paired CI95 theo training seed không chứa 0.
- Bác bỏ H1 nếu:

## 3. Giải thích thay thế và control

| Giải thích thay thế | Control loại trừ | Mode/config |
|---|---|---|
| Lợi ích chỉ do coverage | Random cùng actual coverage | |
| Baseline yếu | BC mạnh (bc1/BC độc lập) | |
| Selector đơn giản đủ tốt | direct-Q / proposal | |
| Compute dư | Control cùng số update | |
| Thành phần mới không cần | Ablation bỏ thành phần | |

## 4. Prior art gần nhất

| Nguồn (mức đọc) | Cơ chế đã có | Khác cần chứng minh |
|---|---|---|

Mức novelty hiện tại: candidate

## 5. Thiết kế

- Code + version + SHA256 source:
- Config (đường dẫn JSON):
- Dataset:
- Training seed:
- Reset panel (block trong Panel registry):
- Budget update task/world/value/proposal:
- Episode/seed/mode:
- Nơi chạy: local smoke / Kaggle (ước lượng thời gian đã đo):
- Output dir: `logs/<chủ_đề>_<phạm_vi>_<YYYYMMDD>/`

## 6. Phân tích đã định trước

- Primary metric: normalized return, paired delta vs `task`, bootstrap CI95 theo training seed.
- Secondary: termination rate, actual edit rate, p05 episode delta, số seed thắng.
- Tổng hợp nhiều tập: IQM + stratified bootstrap.
- Chẩn đoán (nếu có): Spearman ranking với oracle, Bellman residual, Brier done head.

## 7. Quy tắc quyết định

- GO sang confirmation nếu:
- KILL nếu:
- Ngưỡng termination / noninferiority:

## 8. Sửa đổi sau khi xem dữ liệu

(Trống nếu không có. Mọi dòng ở đây biến vòng này thành exploratory.)
