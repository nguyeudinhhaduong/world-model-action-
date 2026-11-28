# TALP-MuJoCo: đối chứng ba phương pháp, cùng ngân sách 10.000 bước

Ngày 24/09/2026. Trạng thái: **so sánh phát triển, chưa chứng minh novelty hay SOTA**.
Bảng máy đọc: `runs_talp_full_comparison_20260924.json`. Mã đúng phiên bản đã
chạy nằm tại `runs_talp_full_source_20260924/nghien_cuu_talp_mujoco_v2_2.py`,
SHA256 `5e7bc6f08c527bde3d6f5a9b15c64470b39df3d67c38e896fb537f87e0e76256`.

## Protocol

Tất cả phương pháp dùng cùng Minari `mujoco/invertedpendulum/medium-v0`
(99.075 transitions), cùng mạng hidden 128, batch 256, 10.000 optimizer steps,
ba seed train 7/17/27, episode holdout 10%, CPU. Mỗi checkpoint được đánh giá
trên 100 environment seeds 1007–1106 giống nhau giữa các mode và phương pháp.
MuJoCo chỉ chạy ở pha đánh giá; không sinh nhãn huấn luyện, không chọn checkpoint
hay ngưỡng gate. 20 seed đánh giá đầu đã xuất hiện trong pilot 800 bước, nên
đây chưa phải test set hoàn toàn chưa từng xem. Các bảng trong báo cáo là thống
kê theo **seed huấn luyện**; độ lệch chuẩn theo episode của một checkpoint
không thay thế biến thiên giữa seed.

Sau study đầu, các checkpoint được khóa và đánh giá lặp lại trên **100 seed mới
2107–2206**, chỉ với ba mode đã định trước `task/mixed/no_talp`. Không train hay
chọn tham số từ lượt này. Dữ liệu thô nằm ở
`runs_talp_fresh_eval_20260924/report.json`, tóm tắt ở `summary.json`.

## Kết quả chính

| Phương pháp | Mixed seed 7 | Mixed seed 17 | Mixed seed 27 | Mixed trung bình ± SD seed | Mixed − task trung bình | Mixed − no-TALP trung bình | Thời gian train trung bình |
|---|---:|---:|---:|---:|---:|---:|---:|
| Legacy | 121,71 | 152,61 | 147,07 | 140,46 ± 16,48 | +7,95 | +1,74 | 243 s |
| Transport | 119,81 | 474,51 | 171,33 | 255,22 ± 191,65 | +123,38 | +4,58 | 359 s |
| Closure | 120,38 | 155,08 | 167,61 | 147,69 ± 24,47 | +13,50 | +0,79 | 512 s |

Chênh lệch `closure mixed − transport mixed` theo seed là `+0,57; −319,43;
−3,72`. Cơ chế closure không vượt transport trong study này; nó chạy chậm
hơn khoảng 1,43 lần. Chênh lệch `closure−legacy` là `−1,33; +2,47; +20,54`,
trung bình `+7,23` với SD giữa seed `11,69`: chưa đủ chắc để gọi là cải tiến.

Transport seed 17 có return trung vị 183,5 và 37/100 episode đạt trần 1000,
nên mean 474,51 che giấu phân phối hai cụm. So với task của **cùng checkpoint**,
mixed thua 11%, 0%, 7% episode ở legacy; 0%, 0%, 9% ở transport; và 0%, 0%,
0% ở closure. Closure thận trọng hơn ở mốc huấn luyện đầy đủ, nhưng pilot 800
bước của nó thua cả 20 episode ở seed 17 (95,40 so với task 128,55). Không
được suy ra bảo đảm safe improvement.

Mode `fixed beta=0,35` của legacy đạt `145,57; 1000,00; 239,56` qua ba seed,
trung bình 461,71 nhưng SD 468,54. Đây là ablation được đánh giá **sau khi
train**; chọn fixed làm mặc định vì đã nhìn thấy kết quả simulator sẽ trái với
ràng buộc pure-offline. Các mode fixed của transport/closure không tái hiện
lợi ích này, cho thấy đề xuất hành động học được thay đổi giữa phương pháp.

## Đánh giá lặp lại trên seed mới

| Phương pháp | Mixed seed 7 | Mixed seed 17 | Mixed seed 27 | Mixed trung bình ± SD seed | Mixed − task trung bình | Mixed − no-TALP trung bình |
|---|---:|---:|---:|---:|---:|---:|
| Legacy | 121,02 | 155,82 | 150,87 | 142,57 ± 18,83 | +7,79 | +1,87 |
| Transport | 119,49 | 530,12 | 175,21 | 274,94 ± 222,74 | +142,22 | +5,06 |
| Closure | 119,87 | 154,14 | 167,93 | 147,31 ± 24,75 | +14,13 | +0,92 |

Seed 17 của transport tiếp tục tạo return cao trên tập seed mới; `closure −
transport` mixed theo seed mới là `+0,38; −375,98; −7,28`. Closure vẫn không
vượt transport. Closure mixed không thua task trong 300 episode mới của ba
checkpoint, còn transport thua 7% episode ở seed 27. Đây là đặc điểm rủi ro
thực nghiệm tại mốc 10.000 bước, không mâu thuẫn với lỗi nặng của closure ở
pilot 800 bước và không chứng minh an toàn tổng quát.

## Chẩn đoán thành phần

- Closure giảm tỷ lệ gate nhận trên validation xuống trung bình 54,1%, so với
  transport 74,5%. Ở seed 17, transport mixed đạt 474,51 nhưng closure chỉ
  155,08. Kiểm tra one-step model/critic của closure có thể bác bỏ các can
  thiệp có lợi; hai estimator này cùng học trên dữ liệu factual.
- Latent perturbation riêng chỉ thêm trung bình 0,79 điểm cho closure và 4,58
  cho transport so với `no_talp` của cùng checkpoint. Ở transport seed 7, TALP
  còn làm giảm 0,94 điểm. Bởi vậy chưa có bằng chứng vững rằng perturbation
  chính là nguồn tăng return.
- Model dynamics của closure seed 17 có RMSE latent 0,026 ở một bước nhưng
  986,37 ở 20 bước khi dự báo đệ quy bằng **hành động đã ghi**. Đây là lỗi
  long-horizon factual có thể đo được, không phải nhãn phản thực.
- Audit 2.000 trạng thái validation ở seed 17 pilot thấy khoảng cách đến hành
  động train lân cận của `task` và `mixed` tương đương (0,01491/0,01536 trong
  thang chuẩn hóa). Proxy lân cận đơn giản chưa giải thích được vì sao can
  thiệp hại; nó không chứng minh hỗ trợ hành động hay hiệu quả nhân quả.

Mã chạy lại: `talp_closure_experiment.py`, `talp_compare_studies.py` và ba
script `talp_*_audit.py`. Báo cáo thô, JSONL, checkpoint và eval từng episode
nằm trong `runs_talp_{legacy,transport,closure}_full_20260924/`.

## Ranh giới novelty và hướng đúng hơn

Closure dùng một score ghép cặp để huấn luyện và chọn hành động, tránh chỉ
ghép nhiều ngưỡng độc lập. Tuy nhiên [MOBILE](https://proceedings.mlr.press/v202/sun23q.html)
đã nghiên cứu model-Bellman inconsistency; bản hiện tại không có bằng chứng
vượt transport và chưa có đối chứng BC/IQL/TD3+BC độc lập. Vấn đề tích lũy
sai số world model nhiều bước cũng đã được nghiên cứu trong
[MAC](https://proceedings.iclr.cc/paper_files/paper/2026/hash/1056d17e239b7f82fbfe47170cced506-Abstract-Conference.html)
và [ADM-v2](https://proceedings.iclr.cc/paper_files/paper/2026/hash/1651a9bfa452a13c9f26f71bfef1f68c-Abstract-Conference.html).
Do đó không gọi closure là phát minh mới chỉ từ cấu trúc hiện tại.

Hướng nghiên cứu tiếp theo cần một **ước lượng hiệu ứng hành động dựa trên
outcome factual độc lập theo episode**, rồi dùng chính ước lượng đó làm objective
và quy tắc chọn mức can thiệp. Cần nêu giả thiết overlap và kiểm tra khả năng
nhận dạng ở từng vùng trạng thái; nếu không có dữ liệu hỗ trợ, phải từ chối
kết luận về hành động thay thế. Đây mới là giả thuyết để thiết kế và đối chứng,
chưa phải phương pháp đã chứng minh. Các giới hạn về coverage của offline RL
được phân tích trong [Foster et al.](https://proceedings.mlr.press/v178/foster22a.html).

Một phiên bản kiểm định được: cross-fit theo episode một hàm
`m(s,a) = E[return-to-go | trạng thái s, hành động a, tiếp diễn theo behavior]`
từ **outcome đã ghi**, không dùng critic TD hay backup world model làm nhãn.
Với đường hành động `a(β)`, chỉ một đại lượng
`Δ(β) = m(s,a(β)) − m(s,a(0))` điều khiển cả học đề xuất lẫn chọn β.
Sai số fold giữ lại cho biết nơi phép ước lượng factual không đáng tin; vùng
thiếu overlap thì β=0. Đây là hiệu ứng của một bước lệch rồi tiếp tục theo
behavior, không tự động là giá trị của policy trộn lặp lại. Phải so với các
phương pháp advantage-weighted và offline RL đã có trước khi nêu novelty.
