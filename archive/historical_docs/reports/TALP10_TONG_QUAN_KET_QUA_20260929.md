# TALP-10: tổng quan kết quả hiện có

**Cập nhật:** 29/09/2026  
**Phạm vi:** 4/10 tập Minari MuJoCo đã có kết quả: Hopper-simple, Hopper-medium, Hopper-expert và Walker2d-simple. Đây là tổng quan kết quả quan sát được; [bản phân tích chi tiết](TALP10_PHAN_TICH_BAN_THAO_20260929.md) bàn thêm về cơ chế, ablation và vị trí paper.

## Kết luận nhanh

Kết quả mạnh nhất nằm ở **Hopper-medium**: `wvta_p10` đạt **110,29** điểm normalized so với **96,97** của policy nền `task`, thắng ở **8/8 seed huấn luyện** và giảm tỷ lệ episode ngã từ **32,8%** xuống **2,4%**. Trên ba tập còn lại, `wvta_p10` gần như hòa `task`. Khi để `plan_all` sửa action ở gần mọi bước, điểm giảm lớn trên Hopper-medium, Hopper-expert và Walker2d-simple. Hopper-simple là ngoại lệ về điểm trung bình (+1,91), nhưng tỷ lệ ngã tăng từ 0 lên 22,6%.

Vì vậy, bốn tập hiện tại ủng hộ **một kết quả tích cực có điều kiện trên Hopper-medium** và **một failure mode của việc chọn action quá thường xuyên**. Chúng chưa chứng minh TALP cải thiện tổng quát trên các tập Minari.

## Thiết lập chung

- Mỗi tập có khoảng một triệu transition offline. Tám seed huấn luyện 401–408 được đánh giá tại checkpoint cuối, 100 episode/seed/mode; các mode dùng chung reset để so ghép cặp.
- `task` là trung bình ba đầu behavior cloning, không can thiệp lúc chạy. `bc1` là một đầu đơn lẻ.
- Hậu tố `p10` chỉ lịch cho phép can thiệp khoảng 10% bước; `all` cho phép gần mọi bước. `random_p10` là đối chứng cùng lịch sửa.
- `wv99_p10` dùng hướng worldview cũ với critic discount; `wvta_p10` là proposal dùng giá trị time-aware. `planq_p10` và `plan_p10` chọn từ cùng tập ứng viên, lần lượt theo Q time-aware và điểm một bước qua world model.
- `fall` là tỷ lệ episode kết thúc bằng `terminated` trong evaluator. Nó không thay thế return hoặc phân tích đuôi xấu, nhưng giúp thấy trường hợp điểm mean che khuất rủi ro.

Định nghĩa chính xác và cấu hình nằm trong [runner TALP-10](../archives/legacy_talp_before_pro_cleanup_20261005.zip). Các số dưới đây lấy từ bốn khối `TALP10 PASTE` tác giả cung cấp, cùng chữ ký `fa2a0160bc`.

## Bảng điểm tổng hợp

Điểm **normalized mean** qua tám seed; mỗi cột là một tập riêng. Bảng không gộp điểm giữa các tập thành một thứ hạng chung.

| Mode | Hopper-simple | Hopper-medium | Hopper-expert | Walker2d-simple |
|---|---:|---:|---:|---:|
| `bc1` | 98,28 | 95,35 | 126,20 | 90,47 |
| `task` | 98,29 | 96,97 | 126,07 | 90,59 |
| `random_p10` | 96,31 | 83,75 | 119,70 | 90,69 |
| `wv99_p10` | 93,90 | 82,08 | 126,22 | 90,80 |
| `wvta_p10` | 98,30 | **110,29** | 126,05 | 90,58 |
| `wvta_all` | 96,47 | 109,13 | 125,84 | 90,14 |
| `planq_p10` | 97,60 | 108,31 | 125,01 | 90,64 |
| `plan_p10` | 98,33 | 110,19 | 125,56 | 90,75 |
| `plan_all` | **100,20** | 64,96 | 44,48 | 83,66 |

Các chênh lệch cần nhớ so với `task`:

| Mode | Hopper-simple | Hopper-medium | Hopper-expert | Walker2d-simple |
|---|---:|---:|---:|---:|
| `wvta_p10` | +0,01 | **+13,31** | −0,01 | −0,01 |
| `plan_p10` | +0,04 | **+13,22** | −0,51 | +0,17 |
| `plan_all` | +1,91 | **−32,01** | **−81,59** | −6,93 |

Số in đã làm tròn, nên hiệu của hai ô mean có thể lệch 0,01 so với cột Δ trong log.

## Diễn giải theo tập

### Hopper-simple: điểm nền cao, cải thiện return đi cùng ngã nhiều hơn

`task` đạt **98,29 ± 0,27**. Các mode sửa 10% hiệu quả nhất cũng gần như hòa nền: `wvta_p10` 98,30 và `plan_p10` 98,33. `random_p10` giảm còn 96,31; `wv99_p10` còn 93,90. `plan_all` đạt 100,20 và thắng nền ở 7/8 seed, nhưng **22,6%** episode kết thúc do ngã so với **0%** của `task`. Đây là đánh đổi return–rủi ro cần trình bày, không nên chỉ trích một con số 100,20.

### Hopper-medium: tín hiệu cải thiện nhất quán

`task` đạt **96,97 ± 6,88** và ngã **32,8%**. `wvta_p10` đạt **110,29 ± 1,23**, thắng cả tám seed, ngã **2,4%**. `planq_p10` đạt 108,31; `plan_p10` đạt 110,19. Hai đối chứng `random_p10` và `wv99_p10` đều thấp hơn nền, lần lượt 83,75 và 82,08. Kết quả do đó không chỉ là tác động của việc thay 10% action bất kỳ.

`plan_all` rơi xuống **64,96** và ngã **98,1%**. Điều này đặc biệt đáng chú ý vì cùng bộ chọn khi dùng ở 10% bước vẫn đạt 110,19. Cần đo đường cong theo tỷ lệ sửa trước khi chọn một ngưỡng can thiệp cho phương pháp cuối.

### Hopper-expert: nền rất mạnh, planner dày sụp đổ

`task` đạt **126,07 ± 0,79**; `wvta_p10` đạt 126,05, còn `plan_p10` 125,56. Không có bằng chứng cải thiện đáng kể so với nền ở lịch 10%. `plan_all` chỉ đạt **44,48**, ngã **99,9%**. Đây là phản ví dụ mạnh cho giả định rằng scorer chọn action tốt ở mọi trạng thái chỉ vì một số candidate có điểm dự đoán cao.

### Walker2d-simple: hiệu ứng 10% nhỏ

`task` đạt **90,59 ± 0,16**. `wv99_p10` 90,80 và `plan_p10` 90,75, nhưng mức tăng chỉ khoảng 0,2 điểm normalized; `wvta_p10` 90,58. `plan_all` giảm còn **83,66** và tỷ lệ ngã tăng từ khoảng **0,1%** lên **22,1%**. Trên tập này, chênh lệch nhỏ của mode 10% cần được đặt cạnh tính ổn định và chi phí suy luận.

## Xu hướng xuyên bốn tập

1. **Policy nền đã mạnh ở nhiều tập.** `task` gần bằng `bc1` trên Hopper-simple và Walker2d-simple, cao trên Hopper-expert. Khoảng trống cải thiện trên các tập này nhỏ hơn rõ rệt so với Hopper-medium.
2. **Sửa thưa bằng `wvta` tốt hơn sửa dày theo mean trên cả bốn tập.** `wvta_p10` cao hơn `wvta_all` lần lượt khoảng 1,83; 1,16; 0,21 và 0,44 điểm. Kết quả này mô tả hai chính sách có coverage khác nhau, chưa tự nó xác định nguyên nhân.
3. **`plan_p10` cao hơn `planq_p10` về mean trên cả bốn tập, nhưng phần hơn nhỏ.** Chênh lệch xấp xỉ +0,73; +1,88; +0,55; +0,11. Riêng Hopper-medium, `plan_p10` gần bằng `wvta_p10`; phần lợi lớn không thể gán hết cho việc chọn action bằng world model ở lúc chạy. Hơn nữa `planq_p10` vẫn dùng ứng viên từ `wvta` đã được học qua world model, nên đây chỉ là ablation của *scorer*, chưa phải ablation bỏ world model khỏi toàn hệ.
4. **Coverage gần 100% làm lộ rủi ro mà điểm ở 10% không dự đoán được.** `plan_all` có một ngoại lệ tích cực về return ở Hopper-simple, song ngã tăng; ba tập còn lại giảm return, hai tập Hopper gần như luôn ngã. Kết luận có căn cứ là hiệu quả phụ thuộc coverage và tập dữ liệu, chưa phải một quy luật nhân quả đã giải thích xong.

## Cách đọc kết quả và giới hạn

Các bảng có **8 seed huấn luyện**, dù mỗi mode có 800 episode đánh giá. Khi nói thuật toán có lặp lại qua lần train mới hay không, đơn vị chính là seed huấn luyện. Các CI95 trong log áp dụng cho mean của từng mode, không phải khoảng tin cậy của chênh lệch ghép cặp. `ep +/-` đếm episode có return cao/thấp hơn nền nhưng không cho biết mức thua nặng nhất. Raw return từng episode cần thiết để báo lower-tail và CI ghép cặp đầy đủ.

Kết quả hiện có là **4/10 tập**; Walker2d-medium, HalfCheetah-medium và các tập còn lại chưa có trong lượt tổng quan này. Điều kiện thành công đã ghi trong [kế hoạch TALP-10](TALP10_KAGGLE_20260925.md), đặc biệt điều kiện không làm hại HalfCheetah, chưa được kiểm tra xong. Điểm FQL/GFP trong [bảng Minari của GFP](https://arxiv.org/html/2512.03973v2) là mốc tham khảo; ngân sách huấn luyện và một số chi tiết giao thức khác TALP, nên không dùng để tuyên bố TALP đã thắng baseline theo so sánh kiểm soát.

## Nhận định chung

Hiện tại, phát biểu mạnh và chính xác nhất là: **TALP time-aware với can thiệp 10% cải thiện rõ trên Hopper-medium, nhưng chưa cho cải thiện nhất quán ở ba tập còn lại; planner can thiệp gần mọi bước thiếu ổn định và có thể gây hại lớn.** Hướng viết tiếp phù hợp là giải thích khi nào can thiệp có lợi, đo đánh đổi return–tỷ lệ ngã theo coverage, rồi kiểm tra giả thuyết trên đủ tập và baseline chạy cùng giao thức.
