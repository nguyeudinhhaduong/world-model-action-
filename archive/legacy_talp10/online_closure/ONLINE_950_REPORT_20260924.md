# Online InvertedPendulum: đạt ngưỡng 950 và kiểm tra đóng góp của TALP

Ngày 24/09/2026. Đây là thí nghiệm **online**, tách khỏi kết quả pure-offline ở thư mục gốc. Mục tiêu kiểm chứng: return trung bình ít nhất `950` trên seed môi trường giữ riêng. Theo [Minari dataset card](https://minari.farama.org/main/datasets/mujoco/invertedpendulum/medium-v0/), `reward_threshold=950` và `max_episode_steps=1000`. Đạt 950 là giải môi trường theo ngưỡng cấu hình; **không tự động là SOTA** trên một benchmark nghiên cứu.

## Phương pháp đã chạy

1. **Online CEM độc lập:** policy tuyến tính `a=clip(−K·observation, −3,3)` với 4 trọng số được tìm bằng Cross-Entropy Method. Ứng viên được xếp hạng bằng return episode online trừ `0,01 ×` bình phương hành động trung bình để phá hòa giữa các policy sống đủ 1.000 bước. Không dùng Minari transition, TALP weights hoặc world model để huấn luyện controller này. CEM/search policy trực tiếp trong không gian tham số là một phương pháp đã biết; xem [benchmark của Duan và cộng sự](https://proceedings.mlr.press/v48/duan16.pdf).
2. **Dừng sớm có xác nhận:** mỗi lần chạy dùng 32 ứng viên/thế hệ, mỗi ứng viên được chấm trên 3 seed thu thập. Khi ứng viên đạt 1.000, nó còn phải đạt 1.000 trên 10 seed xác nhận khác; chỉ sau đó mới đánh giá 100 seed giữ riêng. Seed search, xác nhận và đánh giá không giao nhau. Mỗi seed CEM dùng tối đa 10 thế hệ; thực tế dừng ở thế hệ 1, 1 và 2.
3. **Distill vào TALP:** controller CEM tạo nhãn hành động trên 10 episode online có nhiễu hành động `σ=0,15`; sau đó hai vòng thu trạng thái từ task head hiện tại, gán nhãn hành động của controller và fit lại task head. Đây là dạng data aggregation/DAgger đã có trong [Ross và cộng sự](https://proceedings.mlr.press/v15/ross11a). Chỉ task head được cập nhật; encoder, critic, world model, worldview và TALP direction được giữ nguyên. Không chọn checkpoint distill theo return giữ riêng.
4. **Đánh giá TALP:** 30 seed môi trường mới `11107–11136` cho từng checkpoint, ghép cặp `before_task`, `before_mixed`, `after_task`, `after_mixed`, `after_no_talp`. Seed CEM đánh giá `6107–6206` là tập giữ riêng khác. Các episode đánh giá không được dùng để train hay dừng sớm.

## Kết quả định lượng

| Seed chạy | Bước MuJoCo cho CEM | Bước thu distill | **Tổng bước online** | CEM trên 100 seed giữ riêng | TALP task sau distill trên 30 seed mới | TALP mixed sau distill trên 30 seed mới |
|---:|---:|---:|---:|---:|---:|---:|
| 7 | 18.434 | 29.911 | **48.345** | 1.000 ± 0 | 1.000 ± 0 | 1.000 ± 0 |
| 17 | 18.372 | 29.887 | **48.259** | 1.000 ± 0 | 1.000 ± 0 | 1.000 ± 0 |
| 27 | 28.561 | 30.000 | **58.561** | 1.000 ± 0 | 1.000 ± 0 | 1.000 ± 0 |

Mỗi một trong ba controller CEM đạt `100/100` episode dài 1.000 bước trên seed giữ riêng. Mỗi checkpoint TALP sau distill đạt `30/30` episode dài 1.000 bước ở `task`, `mixed` và `no_talp`. Các bước đánh giá giữ riêng **không tính** vào ngân sách huấn luyện ở bảng trên. Trước distill, mixed trên cùng 30 seed chỉ đạt `121,73 / 153,60 / 159,37` theo ba checkpoint. Đây là cải thiện hiệu năng tuyệt đối rõ ràng, nhưng nó đến sau tương tác online và học lại task head; không phải kết quả pure-offline.

## Ablation: Closure đóng góp bao nhiêu?

| Seed checkpoint | Mixed trước | Task sau | Mixed sau | Mean β của mixed sau | Tỷ lệ bước mixed có β>0 |
|---:|---:|---:|---:|---:|---:|
| 7 | 121,73 | 1.000 | 1.000 | 0,000464 | 0,167% |
| 17 | 153,60 | 1.000 | 1.000 | 0,073867 | 21,307% |
| 27 | 159,37 | 1.000 | 1.000 | 0,000044 | 0,013% |

`task`, `mixed` và `no_talp` đều đạt cùng trần 1.000. Vì task head một mình đã đạt trần, thí nghiệm này **không chứng minh** TALP direction hoặc Closure gate làm tăng return. Ở seed 7 và 27, gate gần như không can thiệp; ở seed 17 gate can thiệp nhưng return đã bão hòa, nên không đo được giá trị cộng thêm. Thắng lợi ở đây là của **online return-driven controller + online distillation vào task head**. Nó cũng cho thấy giới hạn của cách cập nhật Closure pilot trước: pilot chỉ nâng mixed từ trung bình `149,02` lên `159,02` trên một tập 30 seed khác, và một checkpoint còn giảm.

## Ranh giới kết luận

- `>900` chưa phải định nghĩa SOTA; `950` là ngưỡng môi trường, `1000` là trần của episode. SOTA đòi hỏi so với phương pháp mạnh nhất **cùng môi trường, cùng ngân sách tương tác và cùng protocol**. Đây là bài đơn giản với policy phản hồi tuyến tính, nên điểm 1.000 không chứng minh thuật toán TALP mới vượt online RL hiện đại.
- CEM và DAgger là kỹ thuật đã có. Kết quả không được trình bày như novelty của Closure. Muốn phát biểu về Closure, cần đánh giá task chưa bão hòa và so có/không gate trên nhiều seed, nhiều môi trường, cùng ngân sách.
- CEM dùng seed thu thập trong quá trình tìm policy và 10 seed xác nhận để dừng sớm. Chỉ các seed `6107–6206` và `11107–11136` mới là giữ riêng. Thí nghiệm dùng mô phỏng, không chứng minh an toàn triển khai trên hệ thực.
- Đánh giá 30/100 episode cho mỗi lần chạy cho thấy tái lập trên tập seed này. Nó không phải khoảng tin cậy tổng quát cho mọi môi trường hoặc mọi perturbation.

## Mã và dữ liệu chạy lại

- `cem_online.py`: CEM online từ return. Báo cáo chính: `runs/cem_early_20260924/report.json`.
- `distill_to_talp.py`: thu nhãn online, hai vòng data aggregation, fit task head, đánh giá ghép cặp. Ba báo cáo: `runs/distill_early_seed{7,17,27}_20260924/report.json`; checkpoint: `talp_distilled.pt` trong cùng thư mục.
- `linear_probe.py` là chẩn đoán riêng: fit dynamics tuyến tính từ Minari rồi giải LQR, sau đó thử trên seed nội bộ. Nó **không** nằm trong phương pháp CEM/distill hoặc bảng ngân sách online; không được dùng để chọn controller CEM.
- `run_online.py` và `runs/pilot_20260924/report.json` là pilot cập nhật Closure trực tiếp, được giữ để đối chứng thất bại/thành công trái chiều.

Từ thư mục dự án, chạy lại với thư mục output mới:

```powershell
python code/talp_online_closure/cem_online.py --out logs/talp_online_closure/runs/cem_early_repeat --stop-on-ceiling
python code/talp_online_closure/distill_to_talp.py --checkpoint logs/runs_talp_closure_full_20260924/closure_seed7.pt --cem-report logs/talp_online_closure/runs/cem_early_repeat/report.json --cem-run-index 0 --out logs/talp_online_closure/runs/distill_repeat_seed7 --eval-seed 11107
```
