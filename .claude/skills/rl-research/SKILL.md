---
name: rl-research
description: Quy trình nghiên cứu RL bài bản cho dự án World model / TALP (offline RL MuJoCo Minari, world model + task branch + worldview branch). Dùng khi đề xuất ý tưởng/phương pháp mới, thiết kế hoặc chạy thí nghiệm (smoke, pilot, confirmation, ablation, Kaggle), phân tích log người dùng dán vào, kiểm tra novelty/prior art, viết báo cáo nghiên cứu hoặc định vị paper. Triggers: ý tưởng mới, thí nghiệm, ablation, pilot, smoke, confirmation, kaggle log, kết quả, novelty, prior art, SOTA, paper, báo cáo, giả thuyết, TALP, offline RL, world model, RL research, experiment design.
---

# Quy trình nghiên cứu RL — dự án TALP

Mục tiêu dự án: paper có novelty kiểm chứng được (người dùng nhắm hội nghị CORE rank A/B), dựa trên kiến trúc TALP = **task branch + worldview branch + world model**. Không bỏ ba thành phần này; baseline chỉ là control.

Mọi vòng nghiên cứu đi qua 8 cổng dưới đây theo thứ tự. Không nhảy cổng. Nếu một cổng thất bại, ghi kết quả âm vào ledger rồi dừng hoặc quay lại cổng 1. Không âm thầm đổi giả thuyết.

Đọc thêm khi cần:
- [references/project_context.md](references/project_context.md): sự kiện đã xác lập, protocol hiện hành, các ý tưởng đã bị bác bỏ, prior art. **Đọc ở cổng 0.**
- [references/evaluation_checklist.md](references/evaluation_checklist.md): thống kê, control, leakage. **Đọc ở cổng 2 và 6.**
- [templates/PREREG.md](templates/PREREG.md), [templates/REPORT.md](templates/REPORT.md), [templates/LEDGER_ENTRY.md](templates/LEDGER_ENTRY.md).

Đường dẫn tương đối tính từ thư mục gốc repository **CAR-RL** (trước đây là `talp_mujoco/`).

## Cổng 0 — Định vị (bắt buộc, trước mọi đề xuất)

1. Đọc `docs/research/EXPERIMENT_LEDGER.md` và báo cáo mới nhất mà ledger trỏ tới.
2. Kiểm tra ý tưởng có trùng một dòng đã **REJECTED** không. Nếu trùng cơ chế (dù khác tên), nói rõ ý tưởng mới khác ở đâu và vì sao kết quả lần trước không áp dụng. Không có lý do thì không làm.
3. Xác định câu hỏi thuộc loại nào: *method* (tăng điểm), *analysis* (giải thích cơ chế, chấp nhận kết quả âm), hay *infrastructure* (protocol, leakage, tốc độ).

## Cổng 1 — Câu hỏi, giả thuyết, prior art

- Viết giả thuyết dạng bác bỏ được: "Nếu H đúng thì trên X, mode A thắng control C với paired CI không chứa 0; H bị bác nếu …".
- Liệt kê **giải thích thay thế** (coverage, compute dư, baseline yếu, may rủi seed, khác budget) và control loại từng giải thích.
- Prior art: tìm nguồn sơ cấp (arXiv HTML/proceedings), đọc phần method, lập bảng *Cơ chế đã có | Khác cần chứng minh*. Ghi mức đọc (abstract/method/full). Không tuyên bố "đầu tiên", "chưa ai làm", "SOTA" nếu chưa đọc nguồn gần nhất. Novelty chỉ có ba mức: *candidate*, *verified-against-listed-prior-art*, *rejected*.

## Cổng 2 — Tiền đăng ký (trước khi chạy pilot)

Tạo `research/prereg/PREREG_<chủ_đề>_<YYYYMMDD>.md` từ template. Bắt buộc khóa trước khi xem số liệu:
- **Primary mode duy nhất** và primary metric (normalized return, paired vs `task`/BC).
- Control bắt buộc (xem checklist): BC mạnh, random cùng **actual** coverage, direct-Q/proposal, ablation bỏ thành phần mới.
- Dataset, training seed, reset panel (lấy block mới từ Panel registry trong ledger), budget update, số episode.
- Quy tắc quyết định: điều kiện *GO* sang confirmation, điều kiện *KILL*, ngưỡng termination/noninferiority.
Sau khi đã xem kết quả, mọi thay đổi vào prereg phải ghi ở mục "Sửa đổi sau khi xem dữ liệu" và vòng đó thành exploratory.

## Cổng 3 — Hiện thực

- Code mới đặt trong file mới (`code/talp10_<tên>.py`); không đổi ngữ nghĩa runner ổn định (`talp10_pro.py`, `talp10_core.py`, `talp10_protocol.py`) trừ khi tăng version và ghi rõ protocol hash đổi.
- Comment và docstring bằng tiếng Việt, bám phong cách file xung quanh.
- Viết test trong `code/test_talp10_<tên>.py`: scaler chỉ fit trên train, heldout không ảnh hưởng state_dict, biên horizon, budget, tính đúng công thức trên dữ liệu tổng hợp. Chạy toàn bộ test (`python -m pytest code -q`) trước khi chạy thí nghiệm.
- Runner ghi: SHA256 source/config/data, package versions, return thô từng episode (không làm tròn), số edit thực tế, termination, progress.jsonl, và khối PASTE ngắn để người dùng dán từ Kaggle.
- Mỗi lần chạy dùng thư mục mới `logs/<chủ_đề>_<phạm_vi>_<YYYYMMDD>/`; không ghi đè.

## Cổng 4 — Smoke

Chỉ kiểm tra chạy được, shape, NaN, I/O. **Không bao giờ báo score smoke như bằng chứng.**

## Cổng 5 — Pilot (exploratory)

- Chỉ dùng online **validation** panel; không đụng test panel.
- Máy local: CPU 20 nhân, không CUDA, RAM trống khoảng 3 GB. Chạy local chỉ cho test, smoke, pilot nhỏ, **và chỉ khi người dùng cho phép**. Run nặng (≥4 dataset × ≥3 seed, full corpus, Ant) → chuẩn bị gói Kaggle và lệnh `!python …`, để người dùng chạy rồi dán log.
- Báo cáo chi phí thời gian thực đã đo, không suy diễn thời gian GPU từ CPU.

## Cổng 6 — Quyết định GO / KILL

Áp đúng quy tắc trong prereg. Tối thiểu phải đạt cả ba:
1. Primary thắng `task` (BC) với paired CI theo training seed.
2. Primary thắng **random cùng actual coverage** và selector đơn giản (direct-Q / proposal). Tên `p10` không có nghĩa coverage đã khớp; luôn so edit rate thực.
3. Không do baseline yếu: BC dùng làm tham chiếu phải đạt mức BC mạnh đã biết (xem project_context).
Thất bại → ghi REJECTED kèm số liệu và nguyên nhân nghi ngờ vào ledger. Với hướng analysis, kết quả âm tái lập vẫn là đóng góp; ghi nó thành bằng chứng, không ép thành method.

## Cổng 7 — Confirmation

`freeze` config đã khóa → train → `test` trên panel mới chưa từng xem. Mặc định 10 dataset × 8 seed × 100 episode, chạy trên Kaggle. Đổi code/package/data → protocol mới, không trộn bảng. Baseline chia hai bảng: (a) chạy lại cùng data/compute, (b) số literature (GFP/FQL) ghi rõ khác budget/split.

## Cổng 8 — Báo cáo và lưu vết

1. Viết `research/<CHỦ_ĐỀ>_<YYYYMMDD>.md` theo template REPORT, bằng tiếng Việt: thiết lập thực chạy, bảng số kèm CI, control, điểm yếu có bằng chứng, claim ledger, lệnh tái lập.
2. Thêm/sửa dòng trong `research/EXPERIMENT_LEDGER.md` (trạng thái, kết luận một câu, đường dẫn báo cáo + logs, panel đã dùng).
3. Cập nhật `talp_mujoco/README.md` nếu file code/báo cáo hiện hành thay đổi.
4. Cập nhật memory dự án nếu có sự kiện mới đã xác lập hoặc quyết định của người dùng.

## Khi người dùng dán log Kaggle

1. Đối chiếu protocol hash, config, seed, panel với prereg; lệch thì ghi rõ.
2. Kiểm tra lỗi trước: NaN, episode thiếu, edit rate bất thường, termination tăng.
3. Tính lại paired delta + CI từ return thô nếu có; không tin số trung bình đã làm tròn.
4. Áp cổng 6, rồi cổng 8. Trả lời người dùng ngắn: kết luận, số chính, bước tiếp theo.

## Ngôn ngữ claim

Mỗi claim trong báo cáo gắn một mức: **audited** (kiểm trên dữ liệu thật), **derived** (suy toán), **tested** (unit test), **pilot** (exploratory, validation panel), **confirmed** (frozen test panel), **unsupported**. Không nâng mức khi chưa đủ bằng chứng. Không gọi ensemble std là confidence interval, không gọi heuristic là định lý, không gọi mean−k·std là safe policy improvement.
