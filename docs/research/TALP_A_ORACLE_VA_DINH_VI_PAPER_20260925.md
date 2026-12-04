# Hướng A: oracle là gì, các paper liên quan, và bạn đang ở đâu

Ngày 25/09/2026. Tài liệu giải thích và định vị, không có code mới. Số liệu lấy từ [báo cáo hướng A](TALP_SELECTION_CURSE_A_20260925.md).

---

## 1. Ý tưởng của oracle

### Vấn đề

TALP có nhánh task đưa ra `a_task`, còn nhánh worldview, critic hoặc world model đề xuất chỉnh sửa. Khi chỉnh sửa làm return giảm, ta không biết lỗi nằm ở đâu:

- quanh `a_task` **không có** action nào tốt hơn (không có chỗ để cải thiện);
- **có** action tốt hơn, nhưng critic/world model **chọn sai**;
- chọn **đúng** theo tiêu chí của nó, nhưng **tiêu chí đó sai** so với thứ ta thực sự chấm.

Chỉ nhìn return cuối thì không tách được ba khả năng này.

### Cách oracle trả lời

MuJoCo cho phép **lưu và khôi phục nguyên trạng thái vật lý** (vị trí, vận tốc khớp). Tại một bước cần sửa:

1. Chụp trạng thái hiện tại.
2. Thử từng ứng viên trong 16 ứng viên trên **simulator thật**: thực hiện ứng viên đó, sau đó để nhánh task chạy tiếp H bước, ghi lại return thật.
3. Khôi phục trạng thái đã chụp rồi thử ứng viên tiếp theo.

Kết quả là **lợi ích thật của từng ứng viên** tại đúng trạng thái đó, tức "đáp án" để chấm các bộ chọn. Đã kiểm tra: phát lại cho kết quả trùng tuyệt đối trên cả 4 môi trường.

Hình dung thế này: mỗi lần phải rẽ, ta được "lưu game", thử cả 16 hướng rồi quay lại chỗ cũ. Ta biết hướng nào thật sự tốt nhất và so với hướng mà critic đã chọn.

### Ba câu hỏi oracle trả lời

| Câu hỏi | Cách đo | Ví dụ kết quả |
|---|---|---|
| **Có chỗ để cải thiện không?** | Lợi ích thật của ứng viên tốt nhất so với `a_task` | HalfCheetah: có nhiều (oracle đưa 14 → 55 normalized) |
| **Critic/world model có nhận ra ứng viên tốt không?** | Tương quan thứ hạng giữa điểm của bộ chọn và lợi ích thật | HalfCheetah, Ant: ≈ 0, tức không nhận ra |
| **Tiêu chí chọn có đúng với điểm chấm không?** | Để oracle chọn theo lợi ích thật với các horizon/discount khác nhau, rồi xem return cuối | Hopper: oracle γ = 0,99 làm ngã, oracle γ = 1 cải thiện 3/3 seed |

### Oracle KHÔNG phải phương pháp

- Oracle dùng simulator để nhìn trước tương lai, điều mà offline RL không được phép làm. Nó là **dụng cụ đo**, giống thước chuẩn trong phòng thí nghiệm.
- Paper không được báo oracle như một kết quả của phương pháp; chỉ dùng nó để **giải thích** vì sao phương pháp thắng hoặc thua.
- Điều oracle cho phép kết luận: nếu oracle γ = 1 cải thiện được, thì một bộ chọn offline **học đúng mục tiêu không discount** là một hướng hợp lý. Oracle không chứng minh bộ chọn offline đó sẽ làm được.

---

## 2. Bản đồ các paper liên quan

### Nhóm A — Chọn hoặc tinh chỉnh action lúc suy luận bằng critic/model

| Paper | Làm gì | Khác bạn ở đâu |
|---|---|---|
| [SfBC, ICLR 2023](https://arxiv.org/abs/2209.14548) | Sinh nhiều action từ behavior model, critic chọn | Chỉ báo return; không tách headroom, xếp hạng và mục tiêu |
| [IDQL, 2023](https://arxiv.org/abs/2304.10573) | Diffusion behavior + chọn best-of-N theo Q | Như trên; giả định rằng Q xếp hạng đúng |
| [MBOP, ICLR 2021](https://arxiv.org/abs/2008.05556) | Lập kế hoạch bằng model học offline lúc suy luận | Không có đối chứng random cùng coverage |
| [Inference-Time Policy Optimization with Differentiable World Models, 2026](https://arxiv.org/abs/2603.22430) | Tối ưu action lúc test bằng world model | Rất gần về cơ chế; không phân tích vì sao hại |
| [Decoupled Policy Extraction, 2026](https://arxiv.org/abs/2608.20909) | BC đưa ứng viên, critic riêng xếp hạng | Rất gần về kiến trúc (giống TALP hai nhánh) |
| [GFP, ICLR 2026](https://arxiv.org/html/2512.03973v2) | Flow policy có hướng dẫn bởi value; SOTA trên Minari | Mốc điểm số, không phải phân tích |

**Ý nghĩa với bạn:** kiến trúc "BC đề xuất, critic/model chọn" **đã có nhiều người làm**. Bạn không thể nhận nó là novelty.

### Nhóm B — Chẩn đoán vì sao offline RL thất bại

| Paper | Kết luận chính | Liên hệ |
|---|---|---|
| [Park et al., NeurIPS 2024 — "Is Value Learning Really the Main Bottleneck in Offline RL?"](https://arxiv.org/abs/2406.09329) | Tách 3 nút thắt: học value, trích policy, tổng quát hóa ở state test. Trích policy thường là nút thắt lớn hơn học value | **Gần bạn nhất về tinh thần.** Họ không dùng oracle clone trạng thái và không phát hiện lệch discount |
| [Lambert et al., L4DC 2020 — Objective Mismatch in MBRL](https://arxiv.org/abs/2002.04523) | Model tốt theo likelihood chưa chắc tốt cho điều khiển | Bạn thấy cùng hiện tượng: world model xếp hạng khá nhưng vẫn hại |
| [Horizon Reduction Makes RL Scalable, NeurIPS 2025](https://arxiv.org/abs/2506.04168) | Horizon dài là rào cản chính của offline RL | Liên quan đến trục horizon, nhưng ở khía cạnh học value |

### Nhóm C — "Sai số model/bất định là thủ phạm"

| Paper | Giả định | Kết quả của bạn nói gì |
|---|---|---|
| [MOPO, NeurIPS 2020](https://arxiv.org/abs/2005.13239), [MOBILE, ICML 2023](https://proceedings.mlr.press/v202/sun23q.html), [TATU, 2023](https://arxiv.org/abs/2304.04660) | Phạt bất định của model để tránh bị khai thác | Trên Hopper/Walker, `model_pess` (phạt bất định) **vẫn hại**, và ngay cả oracle không có sai số model cũng hại khi γ = 0,99. Tức sai số model **không phải** nguồn hại chính ở đây |
| [SCAS, NeurIPS 2024](https://arxiv.org/abs/2410.19400) | Kéo policy về state trong phân phối dữ liệu | Không mâu thuẫn trực tiếp; khác bài toán |

**Đây là chỗ bạn có thể phản biện có số liệu.** Dù vậy, chỉ nên phát biểu hẹp: cho **test-time selection**, trên **tác vụ có termination**, tại ngân sách của pilot.

### Nhóm D — Discount và horizon (rủi ro trùng lớn nhất)

| Paper | Đã chỉ ra | Bạn thêm gì |
|---|---|---|
| [Jiang et al., AAMAS 2015](http://eecs.umich.edu/cse/awards/pdfs/jiang-et-al-2015-aamas.pdf) | Horizon ngắn hơn có thể tốt hơn khi model học từ dữ liệu | Kết quả của bạn **ngược chiều**: với chọn action lúc test, horizon/discount ngắn **hại** |
| [Hu et al., ICML 2022 — Discount Factor in Offline RL](https://proceedings.mlr.press/v162/hu22d.html) | γ thấp đóng vai trò regularizer và pessimism trong offline RL | Họ xét γ khi **học** policy; bạn xét γ khi **chọn sửa lúc suy luận**, có oracle đo trực tiếp |
| [Zhang et al., AAMAS 2022 — Discounting Mismatch in Actor-Critic](https://arxiv.org/abs/2010.01069) | Lệch giữa γ của critic và mục tiêu không discount | Lý thuyết và online; bạn có bằng chứng offline, trên từng quyết định |
| [Che et al., ICML 2023 — Correcting discount-factor mismatch](https://arxiv.org/abs/2306.13284) | Sửa lệch discount trong on-policy policy gradient | Online, on-policy; không liên quan đến termination và chọn action |

**Cảnh báo:** câu "γ = 0,99 lệch với eval không discount" **tự nó đã được biết**. Novelty chỉ có thể nằm ở chỗ bạn **chứng minh bằng oracle** rằng đây là nguồn hại **chính** của test-time selection trên tác vụ có termination, lớn hơn cả sai số model, và **đề xuất cách sửa offline** có hiệu quả.

### Nhóm E — Lỗi tích lũy của BC (bối cảnh cho nhánh task)

[Fighting Copycat Agents, NeurIPS 2020](https://arxiv.org/abs/2010.14876), [CCIL, ICLR 2024](https://arxiv.org/abs/2310.12972), [Stable-BC, 2024](https://arxiv.org/abs/2408.06246). Việc sửa nhánh task (bỏ `a_{t-1}`, cho encoder nhận gradient BC) **không phải novelty**; nên đặt trong phần thiết lập, không phải đóng góp.

---

## 3. Bạn đang ở đâu

```
                    Kiến trúc "đề xuất + chọn"
                    (SfBC, IDQL, Decoupled 2026) ── đã có, không claim
                                │
   Chẩn đoán nút thắt ──────────┼────────── Discount / horizon
   (Park 2024, Lambert 2020)    │           (Hu 2022, Zhang 2022, Jiang 2015)
                                │
                        ┌───────┴────────┐
                        │   BẠN Ở ĐÂY    │
                        │ oracle clone + │
                        │ lịch sửa chung │
                        │ → tách 3 nguồn │
                        │ hại; γ là thủ  │
                        │ phạm khi có    │
                        │ termination    │
                        └───────┬────────┘
                                │
                  Phản biện nhóm "sai số model là thủ phạm"
                  (MOPO, MOBILE, TATU)
```

### Claim có thể dùng, xếp theo mức chắc

| Claim | Bằng chứng hiện có | Mức chắc | Trùng paper cũ? |
|---|---|---|---|
| 1. Protocol lịch sửa chung + oracle clone trạng thái tách được headroom / xếp hạng / mục tiêu | Chạy trên 5 tập, replay trùng tuyệt đối | Cao | Park 2024 tách nút thắt nhưng bằng cách khác. Cần rà thêm các nghiên cứu dùng MC rollout từ state reset |
| 2. Tác vụ có termination: kể cả chọn đúng theo return thật với γ = 0,99 vẫn hại, và horizon càng dài càng hại | Hopper ×2, Walker; 3 seed | Trung bình–cao | Chưa thấy ai đo cho test-time selection |
| 3. Với horizon đủ dài, đổi γ = 0,99 → 1 là đảo được dấu | Chỉ Hopper-medium, 10 ep/seed | **Thấp, cần lặp lại** | Ý tưởng lệch discount đã biết; bằng chứng offline/oracle thì mới hơn |
| 4. Tác vụ không termination: nút thắt là xếp hạng (ρ ≈ 0) dù headroom lớn | HalfCheetah 3 seed, Ant 1–2 seed | Trung bình | Phù hợp với Park 2024 (nút thắt không ở value) |
| 5. Nhánh worldview TD3+BC có lợi nhỏ trên Walker, Hopper-simple, Ant | 3 seed/tập | Thấp | TD3+BC đã có; không claim |

### Còn thiếu để thành paper

Nếu chỉ có claim 1–4, đây là **paper phân tích**. Với venue CORE rank B, phản biện thường sẽ hỏi: "Biết vậy rồi thì sửa thế nào?" Nên có thêm **một cách sửa offline, không dùng oracle**: ví dụ critic/world model học mục tiêu gần với eval (γ = 1 có giới hạn horizon, hoặc dự đoán thời điểm ngã), rồi chứng minh nó **đóng được một phần** khoảng cách tới oracle γ = 1.

---

## 4. Chạy ổn 8 dataset × 10 seed thì đủ viết paper chưa?

**Số lượng thì đủ, thậm chí hơn GFP (8 seed).** Nhưng số lượng không phải điều quyết định. Cần thêm:

| Điều kiện | Trạng thái | Vì sao cần |
|---|---|---|
| **Chọn dataset so được với paper** | Hiện 5 tập | Nên dùng **9 tập Minari mà GFP báo cáo** (Hopper/Walker2d/HalfCheetah × simple/medium/expert), cộng Ant nếu RAM cho phép. Chọn 8 tập tùy ý khó bảo vệ trước phản biện |
| **Kết quả discount lặp lại trên nhiều tập** | Mới 1 tập, 10 ep/seed | Đây là phát hiện trung tâm; nếu chỉ đúng trên Hopper-medium thì paper yếu |
| **Có cách sửa offline** | Chưa có | Biến paper phân tích thành paper có đóng góp |
| **Nhánh task không quá yếu** | HalfCheetah chỉ 14 normalized | Phản biện sẽ nói phân tích trên baseline yếu là vô nghĩa; cần train dài hơn trên các tập này |
| **Baseline cùng protocol** | Chưa có | Ít nhất TD3+BC, IQL, FQL chạy lại trên cùng split và seed; so GFP bằng số trong paper của họ kèm ghi chú khác protocol |
| **Thống kê đúng chuẩn** | Mean ± SD | Báo IQM và bootstrap CI theo seed (rliable), tỉ lệ episode bị hại |
| **Ablation** | Một mức `p_edit`, một bán kính | Thêm vài mức `p_edit` (0,05/0,1/0,2), bán kính ứng viên, số ứng viên, và kiến trúc critic |
| **Rà novelty kỹ hơn** | Mới rà sơ bộ | Đặc biệt các công trình dùng MC rollout từ state reset để phân tích offline RL, và các công trình về discount trong offline RL sau 2023 |

### Kết luận thẳng

- **Chỉ phân tích (claim 1–4) với 9 tập × 10 seed:** đủ cho workshop, hoặc hội nghị rank B có phần phân tích mạnh; rủi ro bị đánh giá "đóng góp chưa đủ".
- **Phân tích + một cách sửa offline có hiệu quả trên ít nhất phần lớn các tập có termination:** đủ để nộp CORE rank B với khả năng đậu hợp lý.
- **Muốn claim SOTA:** cần nhánh task và phương pháp mạnh ở mọi tập, đặc biệt HalfCheetah (hiện 14 so với GFP 121). Với ngân sách CPU hiện tại **chưa khả thi**; cần GPU (Kaggle) và 1 triệu update.

### Thứ tự nên làm

1. Lặp lại phép thử oracle γ = 1 so với γ = 0,99 trên Hopper-simple và Walker2d (xác nhận claim 3).
2. Thiết kế và thử **một** bộ chọn offline dùng mục tiêu không discount hoặc dự đoán thời điểm ngã. Oracle γ = 1 là trần để so.
3. Nếu bước 2 có tín hiệu: mở rộng lên 9 tập × 10 seed, kèm baseline và thống kê chuẩn.
4. Nếu bước 2 không có tín hiệu: viết paper phân tích thuần, nhắm workshop hoặc venue phù hợp.
