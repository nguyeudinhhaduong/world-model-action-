---
name: rl-paper-research
description: "Develop and test reinforcement-learning research for papers: audit prior art and RL mathematics, diagnose weak training or decision signals, implement falsifiable mechanisms, run bounded smoke and pilot experiments, and assess paper readiness. Use for RL novelty, experiment design, ablations, research logs, or paper analysis; not routine RL library integration."
---

# RL Paper Research

Biến một tín hiệu yếu thành giả thuyết có thể bác bỏ, code thử nghiệm và bằng chứng
có thể kiểm lại. Phân biệt hướng **method**, **analysis** và **infrastructure**;
kết quả âm vẫn hữu ích nhưng không được đổi tên thành thành công của method.

## Chọn thông tin cần đọc

- Novelty/ý tưởng/paper: đọc [novelty.md](references/novelty.md).
- Chạy hoặc phân tích thí nghiệm: đọc [experiments.md](references/experiments.md).
- Workspace TALP/MuJoCo: đọc [talp-context.md](references/talp-context.md), rồi
  ledger và báo cáo mới nhất của workspace. Reference này là ngữ cảnh có ngày,
  không phải ràng buộc chung cho mọi dự án RL.

## Một vòng nghiên cứu

1. **Định vị bằng chứng.** Đọc code đang chạy và raw log, kiểm provenance, tìm
   cơ chế đã thất bại. Giữ kiến trúc/mục tiêu người dùng yêu cầu. Không khởi động
   lại cùng ý tưởng chỉ vì đặt tên khác; ghi sự khác biệt có thể đo.
2. **Chẩn đoán đúng đơn vị quyết định.** Tách baseline policy, proposal support,
   reward/dynamics, termination, critic/tail ranking và tần suất can thiệp.
   Với action selection, đo paired advantage/rank error; observation RMSE nhỏ
   hoặc Bellman loss nhỏ chưa đủ chứng minh chọn đúng action.
3. **Chốt một giả thuyết.** Viết cơ chế bằng phương trình, nêu target policy,
   horizon/discount, giả định và cách bác bỏ. Đối chiếu nguồn sơ cấp gần nhất;
   tên mới, tổ hợp module hoặc tăng compute không tự tạo novelty.
4. **Khóa vòng thử nhỏ.** Trước khi xem kết quả, lưu primary, control phân biệt
   cơ chế, data/split/seed/reset panel, budget và điều kiện dừng. Dùng test panel
   chưa xem chỉ khi thiết kế đã khóa và nhiệm vụ bao gồm confirmation.
5. **Hiện thực và chạy trong scope đã được cho phép.** Giữ baseline tái lập;
   dùng file/config mới khi cần. Kiểm toán học, leakage, finite horizon và
   rollout state restoration bằng test có ý nghĩa. Technical smoke kiểm chạy;
   trained smoke/pilot chỉ cho tín hiệu exploratory. Lưu cả kết quả âm.
6. **Quyết định theo số.** Tính lại từ raw episode returns với uncertainty theo
   training seed. Nếu yếu, chỉ chuyển sang cơ chế tiếp theo khi chẩn đoán mới
   phân biệt được nguyên nhân và còn budget trong scope. Không tune âm thầm
   trên oracle/test rồi giữ nhãn confirmatory.
7. **Giao kết quả cụ thể.** Report gồm kết luận, số chính, control, giới hạn,
   code/log và lệnh tái lập; cập nhật ledger/panel registry nếu dự án có. Nêu rõ
   phần còn thiếu để paper, không dừng ở lời hứa hay kế hoạch chung.

## Claim và phạm vi

Gắn bằng chứng với mức `derived`, `tested`, `audited`, `exploratory`, `confirmed`
hoặc `unsupported`. Novelty là `candidate`, `distinguished from listed prior art`
hoặc `overlapping`; tìm kiếm không chứng minh "chưa ai làm". Ensemble spread,
finite scenario minimum và Bellman consistency không tự là confidence interval
hay safe improvement. Venue rank/hạn nộp phải tra nguồn chính thức hiện tại;
không hứa acceptance hoặc suy chất lượng paper từ một smoke score.

Phạm vi chạy và tài nguyên theo yêu cầu hiện tại; không biến cấu hình TALP,
giới hạn CPU cũ hoặc một số seed cố định thành quy tắc toàn cầu. Khi được yêu
cầu dừng tiến trình, xác minh command line/cwd/PID thuộc thí nghiệm trước khi
dừng, ghi lại PID; không suy quyền tắt editor/dịch vụ Windows từ yêu cầu đó.
