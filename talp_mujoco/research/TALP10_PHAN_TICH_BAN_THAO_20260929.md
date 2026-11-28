# TALP-10: bản thảo phân tích kết quả sơ bộ trên bốn tập Minari MuJoCo

**Ngày:** 29/09/2026  
**Trạng thái:** Bản thảo phân tích, chưa phải tuyên bố hiệu quả tổng quát hoặc thắng SOTA.  
**Nguồn số liệu:** Các khối `TALP10 PASTE` do tác giả cung cấp cho Hopper-simple, Hopper-medium, Hopper-expert và Walker2d-simple; mã chạy [`talp10_kaggle.py`](../archives/legacy_talp_before_pro_cleanup_20261005.zip). Ba tập cuối có JSONL theo seed trong tệp paste; Hopper-simple được cung cấp dưới dạng bảng và dãy seed đã làm tròn. Chưa có raw return từng episode hoặc log Kaggle đầy đủ để kiểm tra độc lập.

## Tóm tắt có thể đưa vào bản thảo

Chúng tôi khảo sát một bộ điều khiển offline cho phép sửa action của policy behavior cloning (`task`) theo lịch can thiệp cố định. Trên mỗi tập, tám seed huấn luyện được đánh giá ở 100 episode/seed với reset ghép cặp giữa các mode. Trên Hopper-medium, sửa 10% số bước bằng proposal time-aware (`wvta_p10`) tăng điểm normalized từ 96,97 lên 110,29; cả tám seed đều cải thiện và tỷ lệ episode kết thúc do ngã giảm từ 32,8% xuống 2,4%. Trên Hopper-simple, Hopper-expert và Walker2d-simple, cùng mode gần như hòa `task`. Bộ chọn dùng world model ở 10% số bước (`plan_p10`) có lợi thế nhỏ so với bộ chọn Q time-aware (`planq_p10`), nhưng không vượt proposal trực tiếp trên Hopper-medium. Khi cho `plan_all` chọn action ở gần mọi bước, return giảm mạnh trên ba trong bốn tập và tỷ lệ ngã tăng; Hopper-simple là ngoại lệ về mean return nhưng cũng có 22,6% episode ngã. Kết quả cho thấy tần suất can thiệp và sai số xếp hạng action cần được kiểm tra trực tiếp trước khi khẳng định một cơ chế cải thiện chung.

## 1. Giao thức và câu hỏi nghiên cứu

Mỗi tập có khoảng một triệu transition Minari. `task` là trung bình ba đầu BC; world ensemble dự đoán trạng thái kế tiếp, reward và termination. `wvta_p10` dùng proposal học qua điểm một bước với giá trị return-to-go không discount và số bước còn lại `τ`; `plan_p10` chọn một trong 16 action ứng viên theo trung bình ensemble của `r̂ + P(sống)·V(ŝ', τ−1)` trừ phạt độ phân tán giữa các model; `planq_p10` chấm cùng tập ứng viên bằng Q time-aware. Lịch `p10` can thiệp khoảng 10% bước, cố định và dùng chung khi so mode. Cấu hình và định nghĩa chính xác nằm trong [runner](../archives/legacy_talp_before_pro_cleanup_20261005.zip).

Câu hỏi cần phân biệt:

1. Proposal time-aware có cải thiện policy BC ở cùng dữ liệu và lịch can thiệp không?
2. Việc dùng world model để **chấm và chọn action lúc inference** có lợi thêm so với Q time-aware không?
3. Lợi ích và rủi ro thay đổi thế nào khi sửa 10% so với gần 100% số bước?

[Kế hoạch TALP-10 trước lượt chạy](TALP10_KAGGLE_20260925.md) đặt tiêu chí thành công trên **đa số tập có termination**, yêu cầu `plan_p10` hơn `planq_p10` và không gây hại HalfCheetah. Hiện mới có kết quả của 4/10 tập; chưa thể kết luận tiêu chí toàn chương trình đã đạt.

## 2. Kết quả chính

Điểm dưới đây là mean normalized qua tám seed huấn luyện. `Δ WVTA` so với `task`; cột ngã của `plan_all` là tỷ lệ episode bị `terminated` trong evaluator.

| Tập | `task` | `wvta_p10` | Δ WVTA | `planq_p10` | `plan_p10` | `plan_all` | Ngã `plan_all` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hopper-simple | 98,29 | 98,30 | +0,01 | 97,60 | 98,33 | 100,20 | 22,6% |
| Hopper-medium | 96,97 | **110,29** | **+13,31** | 108,31 | 110,19 | 64,96 | 98,1% |
| Hopper-expert | 126,07 | 126,05 | −0,01 | 125,01 | 125,56 | 44,48 | 99,9% |
| Walker2d-simple | 90,59 | 90,58 | −0,01 | 90,64 | 90,75 | 83,66 | 22,1% |

### 2.1. Hopper-medium là kết quả dương rõ nhất

`wvta_p10` hơn `task` ở **8/8 seed**, với chênh lệch từng seed từ khoảng **+6,37** đến **+22,76** điểm normalized. Từ dãy seed trong JSONL, bootstrap ghép cặp 100.000 lần trên tám chênh lệch cho khoảng 95% **xấp xỉ [+9,2; +17,5]**; đây là phân tích thăm dò, dùng số seed đã làm tròn hai chữ số và không sửa được thiên lệch do chọn giả thuyết sau khi xem nhiều mode. Tỷ lệ ngã giảm từ **0,328** (`task`) xuống **0,024** (`wvta_p10`). Hai đối chứng cùng tỷ lệ sửa cho điểm thấp hơn: `random_p10` **83,75** và `wv99_p10` **82,08**. Vì vậy tín hiệu này không thể giải thích đơn thuần bằng việc sửa ngẫu nhiên 10% bước.

Tuy vậy, `planq_p10` cũng đạt **108,31**, cao hơn `task` **11,34** điểm. `plan_p10` đạt **110,19**, cao hơn `planq_p10` **1,88** điểm và hơn ở 7/8 dãy seed đã cung cấp. Phần tăng lớn nhất xuất hiện trước phép chọn bằng world model tại inference. Chưa thể quy **toàn bộ +13 điểm** cho planner hoặc bộ chấm world model.

### 2.2. Ba tập còn lại không xác nhận cải thiện tổng quát của `wvta_p10`

Hopper-simple: `task` đã đạt 98,29; `wvta_p10` 98,30 và `plan_p10` 98,33, khác biệt rất nhỏ. `plan_all` tăng mean lên 100,20 và thắng `task` ở 7/8 seed, nhưng tỷ lệ ngã từ 0 lên **22,6%** (khoảng 181/800 episode). Return mean và rủi ro ngã phải được báo cùng nhau; chưa đủ cơ sở gọi đây là cải thiện ổn định.

Hopper-expert: `task` 126,07, `wvta_p10` 126,05 và `plan_p10` 125,56. Walker2d-simple: `task` 90,59, `wvta_p10` 90,58 và `plan_p10` 90,75. Chênh lệch nhỏ trong hai tập này không cho bằng chứng mạnh về tác động thực tế của can thiệp 10%.

### 2.3. Can thiệp dày tạo failure mode có thể nghiên cứu riêng

`plan_all` còn 64,96 trên Hopper-medium và 44,48 trên Hopper-expert, với tỷ lệ ngã tương ứng 98,1% và 99,9%; Walker2d-simple giảm từ 90,59 xuống 83,66. Hopper-simple tăng mean nhưng cũng tăng ngã mạnh. Đây là bằng chứng thực nghiệm rằng hiệu quả của scorer tại 10% coverage không ngoại suy được sang gần 100% coverage. Một giải thích khả dĩ là sai số xếp hạng action và lệch phân phối trạng thái tích lũy qua rollout; các số hiện tại **chưa chứng minh cơ chế nhân quả đó**.

## 3. Điều gì chưa được chứng minh

**Đóng góp của world model.** `plan_p10 − planq_p10` theo mean là khoảng **+0,73 / +1,88 / +0,55 / +0,11** điểm trên Hopper-simple / Hopper-medium / Hopper-expert / Walker2d-simple. So sánh này chỉ tách *scorer ở bước chọn action*: hàm `candidates()` vẫn đưa `wvta` vào tập ứng viên của `planq_p10`, mà `wvta` được học qua world model. Vì vậy `planq_p10` **chưa phải ablation loại world model khỏi toàn bộ pipeline**. Cần thêm đối chứng không dùng world model để huấn luyện proposal, giữ nguyên ngân sách và tập ứng viên.

**Đóng góp của time-aware value.** `wv99_p10` và `wvta_p10` khác nhiều hơn một biến `τ`: mục tiêu value, cách học proposal và thang giá trị đều thay đổi. Chênh lệch lớn trên Hopper-medium chưa cô lập tác động của việc đưa thời gian còn lại vào input hay bỏ discount. Cần ablation giữ nguyên kiến trúc, proposal và lịch sửa, chỉ đổi một yếu tố mỗi lần: `τ` có/không; return-to-go không discount so với mục tiêu discount; cùng số update và dữ liệu.

**Bằng chứng thống kê và lựa chọn mode.** CI95 đang in trong log là bootstrap của **mean từng mode**, không phải CI của chênh lệch ghép cặp. `ep +/-` đếm episode thắng/thua và không cho biết độ lớn của những lần thua. Tám seed huấn luyện, không phải 800 episode, là đơn vị độc lập chính cho suy luận về một thuật toán được train lại. Vì đã quan sát chín mode trên bốn tập, nên báo mọi mode và dùng tập đánh giá mới sau khi khóa lựa chọn cuối. Cần raw episode return để tính lower-tail của chênh lệch ghép cặp, không chỉ fall rate.

**So với FQL/GFP.** [Bảng Minari của GFP, Appendix C](https://arxiv.org/html/2512.03973v2) ghi GFP actor **91,6 / 79,6 / 103,9 / 90,0** tương ứng bốn tập trên; FQL là **57,2 / 81,9 / 99,6 / 89,4**. Các số TALP có triển vọng, đặc biệt cả `task` BC đã cao trên Hopper-expert. Tuy nhiên GFP/FQL dùng 1 triệu update trên Minari, còn TALP dùng 150k update cho `task` và các module bổ sung với tổng 370k update danh nghĩa; chi phí mỗi update và cách chia dữ liệu không tương đương. GFP công bố tám seed và 100 episode/seed, cùng mốc chuẩn hóa D4RL, nhưng reset đánh giá và lựa chọn hyperparameter cũng có thể khác. Chỉ nên đặt số paper cạnh TALP như **mốc tham khảo**, chưa kết luận thắng baseline trong một phép thử kiểm soát.

**Tính mới.** Đưa thời gian còn lại vào giá trị hữu hạn đã được nghiên cứu trong [Time Limits in Reinforcement Learning](https://arxiv.org/abs/1712.00378); dùng dynamics model cho ước lượng giá trị cũng có tiền lệ trong [Model-Based Value Estimation](https://arxiv.org/abs/1803.00101). Claim mới cần chỉ ra thành phần hoặc quy tắc can thiệp nào tạo lợi ích riêng, có ablation và phân tích lỗi của scorer. Không thể coi riêng việc ghép `V(s,τ)` với mô hình một bước là đủ novelty.

## 4. Các thí nghiệm quyết định bản thảo

1. **Hoàn tất 10/10 tập với cấu hình đã khóa**, trước hết Walker2d-medium và HalfCheetah-medium theo kế hoạch cũ. Báo tất cả tập, kể cả tập âm; kiểm tra tiêu chí không hại HalfCheetah.
2. **Khóa mode chính trước lượt đánh giá mới.** Nếu chọn `wvta_p10` làm phương pháp chính, giải thích vì sao nó hơn `task` trên Hopper-medium và gần hòa ở ba tập còn lại. Nếu chọn `plan_p10`, phải chứng minh phần hơn `planq_p10` lặp lại và có ý nghĩa thực tế.
3. **Ablation cơ chế:** tách `τ`, discount, proposal học qua world model, scorer world model và Q scorer; giữ cùng ứng viên, lịch sửa, dữ liệu và ngân sách. Đo ranking accuracy bằng can thiệp simulator chỉ trên bộ trạng thái chẩn đoán tách biệt, không dùng nó để train hay chọn hyperparameter cho thí nghiệm pure-offline.
4. **Đường cong coverage 0/5/10/20/50/100%.** Báo coverage thực tế, mean return, tỷ lệ ngã, phân vị thấp và chênh lệch episode ghép cặp. Sự sụp đổ của `plan_all` khiến đây là hình quan trọng nhất của paper.
5. **Baseline kiểm soát:** chạy lại BC độc lập và ít nhất một baseline offline mạnh, như FQL hoặc ReBRAC, trên cùng Minari ID, phiên bản môi trường, train split và evaluator; công bố số update theo module, thời gian train và độ trễ inference. Số từ paper GFP vẫn được giữ trong bảng tham khảo riêng.

## 5. Định vị paper và kết luận tạm thời

**Có thể viết ngay một bản thảo phân tích thực nghiệm** với kết luận giới hạn: *can thiệp time-aware thưa giúp Hopper-medium một cách nhất quán theo seed, còn chọn action bằng mô hình ở gần mọi bước có thể thất bại nghiêm trọng*. Đây là quan sát được hỗ trợ bởi bốn tập hiện có. Một paper về phương pháp tổng quát chỉ hợp lý sau khi kết quả mở rộng qua các tập còn lại và ablation cô lập đóng góp của world model, time awareness và coverage.

Nếu hiệu quả tích cực tiếp tục chỉ xuất hiện ở Hopper-medium nhưng failure mode của `plan_all` tái hiện trên nhiều tập, hướng **paper phân tích lỗi của offline action selection và kiểm soát tần suất can thiệp** có cơ sở hơn hướng tuyên bố SOTA. Tránh dùng các cụm “safe policy improvement”, “world model bảo đảm chọn đúng action” hoặc “vượt FQL/GFP” ở trạng thái bằng chứng hiện nay.
