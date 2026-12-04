# TALP hướng A: tổng kết, thay đổi để có kết quả tốt nhất, và lộ trình paper

Ngày 25/09/2026, 18:00. Tổng hợp từ [báo cáo kết quả A](TALP_SELECTION_CURSE_A_20260925.md) và [định vị paper](TALP_A_ORACLE_VA_DINH_VI_PAPER_20260925.md). Đây là kế hoạch; chưa có phương pháp mới nào được chứng minh.

## 1. Trạng thái chạy

| Phần | Trạng thái |
|---|---|
| Hopper-medium, Hopper-simple, Walker2d-medium, HalfCheetah-medium × seed 201/202/203 | **Xong** |
| Ant-medium seed 201, 202 | **Xong** |
| Ant-medium seed 203 | **Đang train** (bắt đầu 16:52, máy swap RAM; dự kiến xong ~18:15–18:30) |
| Ablation horizon (oracle H = 5/20/100, model H = 5/20), 9 checkpoint | **Xong** |
| Oracle đến hết episode, γ = 1, Hopper-medium 3 seed | **Xong** |
| Oracle đến hết episode, γ = 0,99, Hopper-medium | Xong seed 202, 203; **seed 201 chưa có kết quả** (log trống từ 16:09, có thể đã dừng) |

## 2. Kết quả chính (normalized D4RL)

| Bộ chọn | Hopper-med | Hopper-simple | Walker2d-med | HalfCheetah-med | Ant-med (2 seed) |
|---|---:|---:|---:|---:|---:|
| task (không sửa) | **105,6** | 90,9 | 128,4 | 14,1 | 105,7 |
| random cùng coverage | 99,7 | 84,6 | 128,0 | 14,5 | 116,8 |
| **worldview** | 103,2 | **94,0** | **131,2** | 12,7 | **118,7** |
| critic | 101,3 | 88,8 | 127,7 | 12,1 | 113,3 |
| model_return | 64,4 | 61,9 | 118,2 | 11,9 | 111,3 |
| closure (gate TALP gốc) | 94,5 | 89,5 | 127,9 | 14,8 | 112,5 |
| *oracle H=20, γ=0,99* | *64,1* | *60,2* | *118,6* | *54,8* | *167,6* |
| *oracle hết episode, γ=1* | ***121,4**** | chưa chạy | chưa chạy | chưa chạy | chưa chạy |

\*Hopper-medium, 10 episode/seed; trung bình base trên cùng 10 episode là 104,0. Dòng in nghiêng là oracle, **chỉ để chẩn đoán**.

**Bốn phát hiện:**

1. **Tác vụ có termination (Hopper, Walker): discount là thủ phạm chính.**
   - Chọn theo return thật với γ = 0,99 vẫn gây ngã, và horizon càng dài càng hại.
   - Chỉ đổi sang γ = 1 thì oracle cải thiện cả 3/3 seed (+17 normalized).
   - World model xếp hạng tương đối ổn (ρ lên tới 0,52), nên sai số model không phải nguồn hại chính.
2. **Tác vụ không có termination (HalfCheetah) và Ant: nút thắt là xếp hạng.**
   - Oracle cho thấy chỗ cải thiện rất lớn (HalfCheetah 14 → 55, Ant 106 → 168).
   - Nhưng critic và world model gần như không nhận ra action tốt hơn (ρ ≈ 0).
3. **Critic FQE không phân biệt được các sửa cục bộ** trên cả 5 tập. Gate `closure` của TALP gốc thừa hưởng điểm yếu này.
4. **Nhánh worldview là thành phần duy nhất có lợi**, thắng task trên 3/5 tập: Walker, Hopper-simple, Ant.

## 3. Nên thay đổi gì để có kết quả tốt nhất

Xếp theo mức lợi dự kiến. Mỗi thay đổi đều dựa trên một kết quả đã đo, không phải phỏng đoán.

### 3.1 Sửa mục tiêu của critic, world model và bộ chọn (quan trọng nhất)

- **Bằng chứng:** oracle γ = 0,99 gây hại; oracle γ = 1 cải thiện. Critic và world model TALP hiện đều dùng γ = 0,99.
- **Việc cần làm:** cho critic **biết thời gian còn lại** và học return **không discount đến hết episode**. Đây là kỹ thuật "time-aware value" đã có trong [Pardo et al., ICML 2018 — Time Limits in RL](https://arxiv.org/abs/1712.00378), nên phải trích dẫn và không được claim là của mình.
- **Phương án rẻ hơn:** tách giá trị thành hai phần, *tốc độ nhận reward* và *thời gian sống sót dự kiến*. Thời gian sống sót học từ nhãn termination có sẵn trong dữ liệu.
- **Tiêu chí thành công:** bộ chọn offline dùng mục tiêu mới lấy lại được một phần đáng kể khoảng cách giữa task và oracle γ = 1 (Hopper-medium: 104,0 → 121,4), mà không làm hại tập không có termination.

### 3.2 Làm mạnh nhánh task

- **Bằng chứng:** HalfCheetah chỉ đạt 14 normalized, trong khi GFP đạt 121. Phản biện sẽ bác mọi phân tích làm trên baseline yếu như vậy.
- **Việc cần làm:** train nhánh task lâu hơn nhiều (ít nhất 100k–1M update, trên Kaggle GPU). Có thể thử trung bình vài bản BC; phép trung bình fold đã ổn định Hopper-simple trong báo cáo trước.
- **Ràng buộc:** giữ kiến trúc hai nhánh. Chỉ tăng ngân sách train và báo đúng số update.

### 3.3 Nhánh worldview: tận dụng thành phần đang thắng

- Cho worldview dùng critic **có mục tiêu mới ở mục 3.1** thay cho FQE γ = 0,99.
- Thử vài bán kính residual (0,1 / 0,3 / 0,5) và vài mức `p_edit` (0,05 / 0,1 / 0,2), **chọn trên seed và reset riêng**, không chọn trên dải eval cuối.
- Thêm **protocol 2**: gate tự quyết khi nào sửa (thay cho lịch ngẫu nhiên), luôn kèm random cùng coverage để đối chứng.

### 3.4 Tập không có termination: xử lý xếp hạng

- **Bằng chứng:** ρ ≈ 0 dù có nhiều chỗ để cải thiện.
- **Việc cần làm:**
  - Chỉ tìm kiếm **dọc hướng worldview** (lưới β từ a_task tới a_wv) thay vì 16 hướng ngẫu nhiên. Worldview là bộ chọn tốt nhất trên Ant.
  - Đo lại ρ sau khi đã làm mạnh nhánh task ở mục 3.2.
- Nếu ρ vẫn ≈ 0, ghi rõ đây là **giới hạn** trong paper và không cố claim.

### 3.5 Những việc không nên làm nữa

- Không thử thêm biến thể "model hoặc critic γ = 0,99 chọn action": đã có 10 biến thể đều thất bại.
- Không dùng oracle như một phương pháp.
- Không chọn hyperparameter trên dải reset dùng để báo cáo.

## 4. Chọn dataset thêm

### Nguyên tắc

- Phải có **mốc so sánh công bố**: GFP báo cáo 9 tập Minari locomotion.
- Phải bao phủ **cả hai chế độ thất bại**: có termination và không có termination.
- Phải chạy được về RAM: máy hiện chỉ còn ~3 GB trống; Ant đã phải swap.

### Đề xuất

| Nhóm | Dataset Minari | Termination | Có mốc GFP | Ưu tiên |
|---|---|:---:|:---:|:---:|
| Đã có | hopper medium, hopper simple, walker2d medium, halfcheetah medium, ant medium | có / có / có / **không** / có | 4/5 | — |
| Hoàn thiện bộ GFP | **hopper expert, walker2d simple, walker2d expert, halfcheetah simple, halfcheetah expert** | có, có, có, không, không | có | **Cao**: đủ 9 tập so được với GFP/FQL |
| Mở rộng termination | ant simple / expert | có | không | Trung bình: chạy khi có GPU/RAM |
| Kiểm tra chéo "không termination" | swimmer medium (nếu có trên Minari) | không | không | Thấp: chỉ để củng cố phát hiện 2 |

**Khuyến nghị:** **9 tập GFP + Ant medium = 10 tập**, trong đó 7 tập có termination và 3 tập không (HalfCheetah ×3). Như vậy có đủ cả hai chế độ, và 9/10 tập so được với paper. Kiểm tra lại tên ID chính xác trên trang Minari trước khi tải. Humanoid không khuyến nghị: observation 376 chiều, sẽ không chạy nổi với RAM hiện có.

## 5. Điểm novelty, xếp theo độ mạnh

| # | Novelty | Chứng cứ hiện có | Rủi ro trùng | Cần làm để chắc |
|---|---|---|---|---|
| **N1** | **Protocol phân tích**: lịch sửa chung (coverage bằng nhau theo cấu trúc) + oracle clone trạng thái, tách chỗ để cải thiện / xếp hạng / mục tiêu cho test-time action selection | 5 tập, replay trùng tuyệt đối | Trung bình: [Park et al. 2024](https://arxiv.org/abs/2406.09329) tách nút thắt bằng cách khác; MC rollout từ state reset đã được dùng để đo Q thật | Rà kỹ các công trình dùng simulator reset để phân tích offline RL |
| **N2** | **Phát hiện**: trên tác vụ có termination, lệch discount (không phải sai số model) là nguồn hại chính của test-time selection; kể cả oracle γ = 0,99 cũng hại | Hopper ×2, Walker; γ = 1 mới trên 1 tập | Trung bình: lệch discount đã biết ([Zhang 2022](https://arxiv.org/abs/2010.01069), [Hu 2022](https://proceedings.mlr.press/v162/hu22d.html)), nhưng chưa thấy ai đo cho trường hợp này | Lặp lại γ = 1 trên ≥ 5 tập có termination |
| **N3** | **Phương pháp**: nhánh worldview của TALP dùng critic time-aware / sống sót, học offline, xấp xỉ oracle γ = 1 | Chưa có | Cao nếu chỉ là time-aware critic ([Pardo 2018](https://arxiv.org/abs/1712.00378)). Novelty phải nằm ở cách ghép với hai nhánh và ở bằng chứng oracle | Code và thử trên Hopper/Walker; phải thắng task và random cùng coverage |
| N4 | **Phát hiện phụ**: tác vụ không có termination có chỗ cải thiện lớn nhưng không xếp hạng được | HalfCheetah 3 seed, Ant 2 seed | Thấp–trung bình; phù hợp với Park 2024 | Kiểm tra lại sau khi nhánh task mạnh hơn |

**Câu chuyện paper đề xuất:** *"Test-time action selection trong offline RL thất bại vì hai lý do khác nhau tùy cấu trúc tác vụ: lệch mục tiêu khi có termination, xếp hạng kém khi không có. Chúng tôi đo điều này bằng oracle clone trạng thái và đề xuất một nhánh worldview time-aware giữ kiến trúc TALP hai nhánh."* N1 + N2 là xương sống, N3 là phần phương pháp, N4 là phần thảo luận.

## 6. Phải làm gì: lộ trình

| Giai đoạn | Việc | Máy | Tiêu chí qua cửa |
|---|---|---|---|
| **0. Hoàn tất pilot** (hôm nay) | Chờ Ant seed 203; chạy lại oracle γ = 0,99 seed 201 nếu đã chết | CPU | Đủ 5 tập × 3 seed |
| **1. Củng cố phát hiện N2** (1–2 ngày) | Oracle hết episode γ = 1 và γ = 0,99 trên Hopper-simple, Walker2d-medium, Ant-medium | CPU | γ = 1 thắng task và γ = 0,99 ở **≥ 3/4 tập có termination**. Nếu không đạt, bỏ N2 và giữ N1 + N4 |
| **2. Phương pháp N3** (3–5 ngày) | Critic time-aware / sống sót cho nhánh worldview; so với task, random, worldview γ = 0,99 và oracle γ = 1, cùng lịch sửa | CPU pilot, 3 seed | Thắng task **và** worldview γ = 0,99 trên ≥ 3/4 tập có termination, không hại HalfCheetah. Nếu không đạt, viết paper phân tích (N1 + N2 + N4) |
| **3. Làm mạnh nhánh task** (song song giai đoạn 2) | BC dài hơn trên Kaggle GPU; đặc biệt HalfCheetah | Kaggle | Task gần GFP/FQL trên HalfCheetah (≥ ~90 normalized) |
| **4. Chạy đủ quy mô** (1–2 tuần) | 10 tập × 10 seed, 100 episode/seed; baseline TD3+BC, IQL, FQL cùng split; IQM + bootstrap CI (rliable) | Kaggle | Bảng chính, bảng ablation, risk–coverage |
| **5. Viết** | Rà novelty lần cuối; bản nháp; tự review bằng skill review paper | — | Mọi claim có bảng/số dẫn chứng |

### Việc cần anh/chị quyết định trước giai đoạn 2

1. Có đồng ý thêm critic time-aware (có trích dẫn Pardo 2018) vào nhánh worldview không? Việc này **không đổi kiến trúc hai nhánh**, chỉ đổi mục tiêu học của critic.
2. Có dùng Kaggle GPU cho giai đoạn 3–4 không? Trên CPU hiện tại, ước tính 10 tập × 10 seed × 1 triệu update là **không khả thi**.
3. Venue mục tiêu và hạn nộp, để quyết định dừng ở paper phân tích hay chờ phần phương pháp.

## 7. Giới hạn cần ghi trong paper

- Oracle dùng simulator, chỉ để phân tích; mọi kết quả phương pháp phải thuần offline.
- Pilot hiện tại: 3 seed, 30 episode, 5.000 update cho nhánh task; γ = 1 mới trên 1 tập và 10 episode/seed.
- Chưa có baseline chạy lại cùng protocol; số GFP/FQL lấy từ paper gốc với ngân sách khác.
- Chỉ có locomotion MuJoCo; chưa có tác vụ manipulation hay tác vụ thưa reward.
