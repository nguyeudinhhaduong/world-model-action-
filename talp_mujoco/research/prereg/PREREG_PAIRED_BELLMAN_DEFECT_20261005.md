# Pilot: Paired Bellman Defect Gate

Khóa thiết kế trước khi chạy, 05/10/2026. Vòng này exploratory; không dùng test.
"Mới tanh" theo yêu cầu người dùng nghĩa là cơ chế mới, không phải hàm tanh.

## Giả thuyết và khác biệt

Các vòng cũ chủ yếu dùng độ bất đồng giữa model hoặc lỗi next-state. Vòng này
đo độ thay đổi của **lợi thế từng cặp action** khi bootstrap được đẩy từ depth 1
đến depth 4 với cùng world member, critic và continuation policy. Đây là ứng viên
novelty hẹp, chưa xác minh độc nhất. MVE/STEVE, MOBILE, ARMOR và RankQ là prior art
cần phân biệt. Không claim rollout nhiều bước hoặc relative pessimism là mới.

Đặt D_h = J_h(a)-J_h(b), F = D_4-D_1. Primary score:
`min_{world,critic}(D_1 - |F|)`. Gate chấp nhận khi score > 0 và còn prefix budget.
Phạt cả drift dương và âm thay vì chỉ `min(D_1,D_4)`; không phải confidence bound.
Giả thuyết hẹp: paired defect nhận diện được false-positive của gate một bước.
Bác bỏ ở pilot nếu không hơn gate một bước về lợi thế thật trên oracle states
hoặc thua random tại cùng trạng thái được chấp nhận. Return rollout là kiểm tra
phụ: không nâng thành claim cải thiện chung nếu CI theo training seed chứa 0.

## Thiết lập cố định

- Primary: `defect_p10`; metric: paired normalized return vs task (smoke mô tả),
  và false-positive/lợi thế true single-edit trên oracle (chẩn đoán).
- Checkpoint PRO v2.2 đã có, 4 medium dataset, 128 offline episode subset,
  training seeds 501/502/503. Không train thêm, không sửa checkpoint.
- 6 reset mới/dataset: **6.810.000–6.810.005**; oracle reset **7.810.000**, time 20.
- Không dùng block 5.810.000+ đã dành cho strong-baseline Kaggle; test 2.810.000+
  giữ nguyên. Cùng 16 candidate, frozen BC ensemble, gamma=1, t_max=1000.
- Controls: bc1, task, guard_p10 (PRO), one_min_p10, deep_min_p10,
  horizon_min_p10 (`min(D_1,D_4)`), random_replay.
- Tất cả gate cùng lịch Bernoulli 0.1 và prefix edit budget 0.1.
- Random replay dùng acceptance times của primary; edit count chỉ khớp nếu cả
  hai còn sống. Ghi chênh counts; không gọi matched coverage nếu khác.
- Oracle dùng full physics clone đã kiểm replay, một edit rồi task đến actual
  finite horizon. So random bằng kỳ vọng đồng đều trên các noise candidate tại
  **chính các states primary chấp nhận**; không lấy label huấn luyện/chọn threshold.
- CPU threads=2, depth=4, không thay discount/horizon; log wall time/forward cost.

## Kiểm tra và quyết định

Trước run: tests khớp one-step PRO; identity-pair=0; horizon=0/1;
telescoping paired Bellman defect; min-gate order; không đọc heldout label;
không thay parameter. Log SHA256 source/data/config/checkpoint, raw S×N returns,
lengths, terminations, edits, paired CI training seed, sign flips và defect magnitude.

GO sang pilot lớn chỉ khi BC đủ mạnh, thắng simple selectors và random thực sự
khớp coverage, false-positive giảm, gain không chỉ do ít edit/compute thêm. Run
nhỏ này không có quyền xác nhận GO cho paper A. Nếu tín hiệu yếu/âm, ghi kết quả
và quyết định bác cơ chế hiện tại; không tự tăng depth/tune margin sau khi xem.

## Sửa đổi sau khi xem dữ liệu

Chưa có.
