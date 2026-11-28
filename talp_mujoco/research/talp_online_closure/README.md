# Pilot online RL cho TALP Closure

**Cập nhật:** nghiên cứu online đạt ngưỡng 950 và phân tích đóng góp thực sự của
TALP nằm trong [ONLINE_950_REPORT_20260924.md](ONLINE_950_REPORT_20260924.md).
Ba controller online CEM đạt 1.000/1.000 trên 100 seed giữ riêng; sau khi distill,
task head của TALP cũng đạt 1.000/1.000 trên 30 seed mới ở cả ba checkpoint.
Kết quả này chủ yếu đến từ task head mới, chưa chứng minh lợi ích riêng của
Closure gate.

Ngày chạy: 24/09/2026. Đây là **thí nghiệm online riêng**; các kết quả pure-offline trong `TALP_CLOSURE_RESEARCH.md` vẫn giữ protocol cũ. Mục tiêu ở đây là kiểm tra liệu reward/transition mới thu từ MuJoCo có cải thiện Closure sau khi fine-tune hay không.

## Thiết kế cố định trước khi đánh giá

- Khởi tạo từ ba checkpoint Closure offline đã huấn luyện 10.000 bước, seed `7`, `17`, `27`.
- Với mỗi checkpoint, tương tác MuJoCo **3.000 bước** bằng policy `mixed` cộng nhiễu Gaussian độ lệch chuẩn `0,1` trong thang hành động `[-1,1]`. Replay chỉ chứa transition online mới thu; không trộn lại dataset Minari.
- Cố định encoder và task head. Cập nhật critic, target critic EMA, dynamics/reward/done, worldview và TALP direction qua loss Closure hiện có. Tắt loss behavior cloning (`bc_weight=0`) để task nền giữ nguyên. Mỗi 4 bước môi trường cập nhật một lần, sau 256 bước warmup; batch 128, learning rate `1e-4`. Thực tế có **687 optimizer step hợp lệ/checkpoint**, không có bước nonfinite bị bỏ.
- Seed thu thập lần lượt `31007`, `41007`, `51007`; seed đánh giá là `4107–4136`, 30 episode **ghép cặp** cho từng mode và checkpoint. Không dùng return đánh giá để chọn checkpoint, ngưỡng hoặc siêu tham số. Checkpoint online lấy ở bước cuối cùng.
- Phân biệt `terminated` với `truncated`: TD dừng bootstrap tại termination, vẫn bootstrap qua time limit, theo [Gymnasium](https://gymnasium.farama.org/introduction/migration_guide/). InvertedPendulum thưởng `+1` cho mỗi bước còn đứng và giới hạn episode 1.000 bước theo [mô tả môi trường](https://gymnasium.farama.org/environments/mujoco/inverted_pendulum/).

Đây là online fine-tuning của **TALP Closure**, không phải thuật toán SAC. Reward online đi vào mục tiêu TD và world model, rồi ảnh hưởng đến đề xuất/gate qua critic. Việc cố định task/encoder giúp kiểm tra phần can thiệp; nó cũng giới hạn khả năng cải thiện nhánh task.

## Kết quả trên 30 episode đánh giá/checkpoint

| Seed checkpoint | Task trước = sau | Mixed trước | Mixed sau | No-TALP sau | Mixed sau − trước | Mixed sau − no-TALP sau |
|---:|---:|---:|---:|---:|---:|---:|
| 7 | 103,73 | 117,83 | 108,90 | 119,30 | **−8,93** | **−10,40** |
| 17 | 144,00 | 153,87 | 170,50 | 190,37 | **+16,63** | **−19,87** |
| 27 | 157,77 | 175,37 | 197,67 | 183,37 | **+22,30** | **+14,30** |
| Trung bình ba seed | 135,17 | 149,02 | 159,02 | 164,34 | **+10,00** | **−5,32** |

Chênh lệch `mixed sau − trước` theo **ba seed huấn luyện** có trung bình `+10,00`, SD `16,64`. Kết quả không đồng nhất: seed 7 giảm ở **cả 30/30 episode ghép cặp**, trong khi seed 17 tăng ở 30/30. Ở seed 27, trung bình tăng nhưng **8/30 episode** vẫn thấp hơn trước. Vì vậy không thể kết luận online fine-tuning luôn tốt hơn checkpoint offline.

| Seed | `mixed sau − trước`: bootstrap CI 95% theo episode | `mixed sau − no-TALP sau`: bootstrap CI 95% theo episode |
|---:|---:|---:|
| 7 | [−9,90; −8,07] | [−11,33; −9,57] |
| 17 | [+12,27; +20,77] | [−26,17; −13,43] |
| 27 | [+16,90; +27,73] | [+13,37; +15,23] |

Các khoảng này chỉ mô tả **biến thiên episode cho một checkpoint cố định**; chúng không đo độ bất định giữa seed huấn luyện. Quan trọng hơn, `no_talp` sau fine-tune tốt hơn `mixed` ở 2/3 checkpoint. Cải thiện tổng thể `+10,00` vì vậy không chứng minh TALP direction là nguyên nhân; online critic/worldview có thể đã giúp, còn perturbation latent có thể hại hoặc giúp tùy seed. `task` trước/sau bằng nhau ở cả ba checkpoint là phép kiểm tra rằng nhánh nền đã được cố định đúng.

## File và cách chạy lại

- Mã: `run_online.py`; SHA256 của mã dùng cho pilot: `1e389338e82641728a143ee4abb6e81620da2005ba3b61762435eeeca6a6f9e4`.
- Kết quả đầy đủ theo từng episode, chênh lệch ghép cặp và protocol: `runs/pilot_20260924/report.json`.
- Ba checkpoint online cùng JSONL ghi tiến trình: `runs/pilot_20260924/closure_seed{7,17,27}_online.pt` và `.jsonl`.
- `runs/smoke_20260924/` chỉ là kiểm tra đường chạy 64 bước, 2 episode; không dùng làm bằng chứng hiệu năng.

Chạy lại từ thư mục dự án, chọn `--out` **mới** vì script không ghi đè kết quả cũ:

```powershell
python code/talp_online_closure/run_online.py --out logs/talp_online_closure/runs/pilot_repeat
```

Thí nghiệm này chưa có baseline online RL độc lập, chỉ có ba seed checkpoint trên một môi trường, và ngân sách 3.000 bước online là pilot. Nếu tiếp tục, cần khóa protocol trước, lặp lại nhiều seed online và task khác; so sánh riêng cập nhật critic/worldview, TALP direction và gate. Không dùng bảng return hiện tại để chọn mode hoặc ngưỡng rồi tuyên bố đó là kết quả pure-offline.
