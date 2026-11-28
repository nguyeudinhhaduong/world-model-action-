# Hướng A: vì sao TALP hai nhánh làm hại khi chọn action lúc suy luận

Ngày 25/09/2026. **Báo cáo tạm thời**: 4 tập đủ 3 train seed; Ant medium mới có **seed 201**; phép thử oracle đến hết episode đang chạy. Pilot CPU, chưa phải protocol GFP (1 triệu update, 8 seed, 100 episode). MuJoCo chỉ dùng để chấm policy đã khóa và làm oracle **chẩn đoán**; không có dữ liệu mới nào đưa vào huấn luyện.

## Câu hỏi và claim dự kiến

Các báo cáo ngày 24–25/09 có chín biến thể TALP dùng critic/world model học offline để chọn hoặc lọc action lúc suy luận, và biến thể nào cũng làm hại. Hướng A không đề xuất biến thể thứ mười. Nó tách tác hại thành ba nguồn đo được:

1. **Headroom**: quanh action task có tồn tại sửa đổi tốt hơn không?
2. **Xếp hạng**: critic/world model có nhận ra sửa đổi tốt hơn không?
3. **Mục tiêu**: kể cả khi biết lợi ích thật ngắn hạn, chọn theo lợi ích đó có làm return cuối tốt hơn không?

Nguồn 1 và 2 đo được nhờ **oracle clone trạng thái MuJoCo**: tại mỗi bước sửa, mô phỏng lại mọi ứng viên từ đúng trạng thái hiện tại, rồi khôi phục. Đã kiểm tra replay trùng tuyệt đối (sai khác 0,0) trên Hopper, Walker2d, HalfCheetah và Ant.

## Kiến trúc: giữ TALP hai nhánh

[`talp_selection_curse.py`](../archives/legacy_talp_before_pro_cleanup_20261005.zip), mỗi tập × seed train một model:

| Thành phần | Cách học | Ghi chú |
|---|---|---|
| Nhánh **task** | BC state-only, 5.000 update, batch 1.024, encoder riêng nhận gradient BC | Sửa hai lỗi đã chẩn đoán: task head bị detach khỏi encoder và copycat `a_{t-1}` |
| Nhánh **worldview** | Residual quanh action task, bán kính 0,3, kiểu TD3+BC (`λ=2,5/|Q|`), 3.000 update | Đề xuất sửa của TALP |
| **World model** | Ensemble 4 mạng: Δs, reward, termination; 4.000 update | Không chia sẻ tham số với policy |
| **Critic** | Ensemble 2 mạng, FQE của task policy, 10.000 update | `min` ensemble |

Split 90/10 theo episode. Val RMSE task: Hopper-medium 0,26, Hopper-simple 0,23, Walker 0,20, HalfCheetah 0,29–0,30, Ant 0,17.

## Protocol so sánh

- **Lịch sửa chung**: tại mỗi bước, lịch ngẫu nhiên cố định theo reset quyết định có sửa hay không, `p_edit = 0,1`. Mọi bộ chọn sửa **đúng những bước đó** và **bắt buộc** chọn một ứng viên khác action task. Coverage vì vậy bằng nhau theo cấu trúc (9–10%), và phép so chỉ đo **chất lượng lựa chọn**.
- **16 ứng viên**: action task; 4 điểm trên đường `a_task → a_worldview` (β = 0,25/0,5/0,75/1); 11 hướng ngẫu nhiên cố định, bán kính 0,15/chiều.
- **Các bộ chọn**:
  - `random`;
  - `worldview` (β = 1);
  - `critic` (argmax Q);
  - `model_return` (return tưởng tượng 20 bước);
  - `model_pess` (trung bình − SD ensemble, kiểu MOPO);
  - `done_risk`;
  - `closure` (gate TALP gốc: `critic_gap − |critic_gap − backup_gap|`);
  - `oracle` (return thật 20 bước, γ = 0,99; **chỉ chẩn đoán**).
- **Đánh giá**: train seed 201/202/203, 30 episode mỗi seed, reset mới `141007–141036`. Chẩn đoán headroom/xếp hạng chạy trên 5 episode riêng, reset `191007+`, dọc quỹ đạo của task policy.

## Kết quả 1: return normalized (mốc D4RL)

Mean ± SD giữa train seed. Cột "thắng random" đếm số seed mà bộ chọn có mean cao hơn `random`.

| Bộ chọn | Hopper-medium | Hopper-simple | Walker2d-medium | HalfCheetah-medium | Ant-medium (seed 201) |
|---|---:|---:|---:|---:|---:|
| `base` (task) | **105,6 ± 2,6** | 90,9 ± 13,7 | 128,4 ± 5,5 | 14,1 ± 6,6 | 108,7 |
| `random` | 99,7 ± 7,0 | 84,6 ± 11,9 | 128,0 ± 4,9 | 14,5 ± 7,7 | **128,0** |
| `worldview` | 103,2 ± 6,6 | **94,0 ± 7,0** | **131,2 ± 3,3** | 12,7 ± 10,0 | 118,3 |
| `critic` | 101,3 ± 4,7 | 88,8 ± 7,6 | 127,7 ± 7,6 | 12,1 ± 9,2 | 106,1 |
| `model_return` | 64,4 ± 17,1 | 61,9 ± 27,6 | 118,2 ± 14,4 | 11,9 ± 6,9 | 110,3 |
| `model_pess` | 68,7 ± 10,2 | 67,6 ± 29,5 | 123,8 ± 10,0 | 12,3 ± 8,0 | 102,3 |
| `done_risk` | 104,2 ± 3,1 | 64,3 ± 10,5 | 126,4 ± 12,4 | 12,6 ± 6,5 | 96,5 |
| `closure` | 94,5 ± 10,1 | 89,5 ± 9,9 | 127,9 ± 4,6 | 14,8 ± 8,9 | 115,3 |
| `oracle` H=20 (chẩn đoán) | 64,1 ± 22,5 | 60,2 ± 18,6 | 118,6 ± 10,6 | **54,8 ± 12,6** | **164,3** |

Tỉ lệ ngã của `base` / `model_return` / `oracle`: Hopper-medium 0,12 / 0,77 / 0,73; Hopper-simple 0,17 / 0,57 / 0,56; Walker 0,08 / 0,19 / 0,24.

## Kết quả 2: chẩn đoán headroom và xếp hạng

Đo trên state của quỹ đạo task policy. "Lợi ích thật" là return thật 20 bước của ứng viên được chọn trừ action task, đơn vị raw reward. ρ là Spearman giữa điểm của bộ chọn và lợi ích thật, trung bình theo state.

| Tập | Headroom (oracle) | Lợi ích thật: random / critic / model_return | ρ critic | ρ model_return | Lệch dự đoán model: chọn vs ngẫu nhiên |
|---|---:|---:|---:|---:|---:|
| Hopper-medium | 0,10 | 0,00 / 0,00 / **+0,07** | −0,16 | **0,52** | +0,02 vs −0,03 |
| Hopper-simple | 0,07 | 0,00 / +0,02 / **+0,04** | 0,08 | 0,30 | −1,67 vs −2,00 |
| Walker2d-medium | 0,19 | 0,00 / +0,02 / **+0,08** | 0,11 | 0,34 | +0,05 vs −0,08 |
| HalfCheetah-medium | **1,71** | −0,21 / −0,47 / −0,30 | 0,07 | 0,04 | +9,15 vs +8,06 |
| Ant-medium (201) | **6,13** | −1,60 / −0,88 / −1,55 | 0,03 | 0,01 | +0,95 vs −1,51 |

## Kết quả 3: ablation horizon (Hopper, Walker; checkpoint khóa, cùng reset)

[`talp_selection_horizon.py`](../archives/legacy_talp_before_pro_cleanup_20261005.zip). `base` tái lập trùng từng episode với lượt chính.

| Chọn theo | Hopper-medium | Hopper-simple | Walker2d-medium |
|---|---:|---:|---:|
| `base` | 105,6 (ngã 0,12) | 90,9 (0,17) | 128,4 (0,08) |
| oracle H=5 | 91,0 (0,41) | 73,5 (0,44) | 126,8 (0,10) |
| oracle H=20 | 64,1 (0,73) | 60,2 (0,56) | 118,6 (0,24) |
| oracle H=100 | **52,9 (0,91)** | 57,4 (0,67) | 101,4 (0,50) |
| model H=5 | 96,7 (0,27) | 73,7 (0,42) | 123,0 (0,16) |
| model H=20 | 64,4 (0,77) | 61,9 (0,57) | 118,2 (0,19) |

## Kết quả 4: oracle đến hết episode — discount là thủ phạm

Cùng checkpoint Hopper-medium, 10 reset đầu `141007–141016`, oracle mô phỏng tới hết episode (tối đa 1.000 bước) cho mọi ứng viên. File: `logs/runs_selection_curse_20260925/hopper-medium/seed*_fullhorizon_g*.json`.

| Seed | `base` (cùng 10 ep) | oracle γ = 0,99 | oracle γ = 1 |
|---:|---:|---:|---:|
| 201 | 106,6 | đang chạy | **124,2** (ngã 20%) |
| 202 | 98,6 | 102,6 (ngã 90%) | **123,6** (ngã 10%) |
| 203 | 106,8 | 102,2 (ngã 80%) | **116,5** (ngã 10%) |

Khi horizon đã đủ dài, **chỉ đổi γ** đã đảo dấu kết quả. Với γ = 0,99, oracle chọn những sửa đổi tăng tốc độ ngắn hạn rồi ngã: cú ngã nằm ở xa nên bị discount gần về 0. Với γ = 1, oracle tối ưu đúng mục tiêu eval và cải thiện **3/3 seed** (+17 normalized trung bình). Critic TALP và world model đều dùng γ = 0,99 như gần như mọi phương pháp offline RL. Đây là quan sát trên một tập và 10 episode mỗi seed; cần lặp lại trên Hopper-simple và Walker.

## Sơ đồ cấu hình mạnh nhất

![TALP hai nhánh, chế độ worldview](talp_two_branch_worldview.svg)

## Diễn giải

**(a) Tập có termination (Hopper, Walker2d): hại không chủ yếu do model sai.**
- World model xếp hạng tương đối tốt (ρ = 0,30–0,52). Nó chọn ứng viên có lợi ích thật 20 bước dương, và độ lệch dự đoán ở ứng viên được chọn gần như bằng ở ứng viên ngẫu nhiên. Optimizer's curse theo nghĩa "model đánh giá quá cao đúng ứng viên được chọn" là nhỏ ở đây.
- Oracle dùng return **thật** gây hại ngang world model, và **horizon càng dài càng hại**, với tỉ lệ ngã tăng đơn điệu theo H trên cả ba tập.
- Như vậy, tối ưu lợi ích ngắn hạn của từng lần sửa, với giả định sau đó task policy tiếp quản, không cộng dồn thành policy tốt hơn. Đây là quan sát thực nghiệm, chưa phải chứng minh nhân quả.
- Kết quả 4 xác nhận nguyên nhân chính là **lệch discount**: oracle đến hết episode với γ = 1 cải thiện, còn với γ = 0,99 thì vẫn gây ngã.

**(b) Tập không có termination (HalfCheetah, Ant): nút thắt là xếp hạng.**
- Headroom lớn: oracle đưa HalfCheetah từ 14 lên 55, Ant từ 109 lên 164.
- Nhưng critic và world model có ρ ≈ 0. Lợi ích thật của ứng viên chúng chọn còn **âm hơn random** trên HalfCheetah.
- Trên Ant (1 seed), ngay cả sửa ngẫu nhiên cũng tăng return (+19 normalized), còn `done_risk` gây hại. Đầu termination của Ant gần như không học được: chỉ 1 transition termination trong phần validation.

**(c) Critic FQE không phân biệt được các sửa cục bộ** trên cả 5 tập (ρ từ −0,16 đến 0,11). Gate `closure` của TALP gốc thừa hưởng điểm yếu này.

**(d) Nhánh worldview kiểu TD3+BC là thành phần duy nhất có tín hiệu dương nhất quán**, dù nhỏ: Walker 131,2 so với 128,4 (thắng base 2/3 seed), Hopper-simple 94,0 so với 90,9, Ant +9,6 (1 seed). Nó cũng không thắng trên Hopper-medium và HalfCheetah.

## Đối chiếu SOTA (chưa cùng protocol)

Các cột dưới đây khác nhau về số update, seed và số episode, nên **không phải bảng xếp hạng**. GFP/FQL lấy từ [Appendix C](https://arxiv.org/html/2512.03973v2).

| Tập | Tốt nhất ở đây | GFP actor | FQL |
|---|---:|---:|---:|
| Hopper-medium | 105,6 (task) | 79,6 ± 14,5 | 81,9 ± 23,9 |
| Hopper-simple | 94,0 (worldview) | 91,6 ± 4,3 | 57,2 ± 5,9 |
| Walker2d-medium | 131,2 (worldview) | 133,7 ± 1,1 | 127,6 ± 3,0 |
| HalfCheetah-medium | 14,8 | 121,3 ± 5,8 | 100,2 ± 6,7 |

Task branch HalfCheetah rất thiếu train ở 5.000 update. Oracle cho thấy đường lên còn rộng, nên phải train dài hơn trước khi kết luận về tập này.

## Đang chạy và giới hạn

- **Đang chạy**:
  - Ant seed 202/203.
  - Oracle **đến hết episode**, γ = 1 và γ = 0,99, trên Hopper-medium, 3 seed × 10 episode, trong `logs/runs_selection_curse_20260925/hopper-medium/*fullhorizon*`.
  - Nếu oracle γ = 1 hết gây hại, lệch discount/horizon là nguyên nhân chính. Nếu vẫn hại, nguyên nhân là việc nhiều lần sửa tương tác với nhau, vì mỗi lần sửa được đánh giá với giả định không có lần sửa nào sau đó.
- **Giới hạn**:
  - 3 train seed, 30 episode, ngân sách nhỏ.
  - Ant mới 1 seed.
  - Chỉ có một mức `p_edit` (0,1) và một bán kính ứng viên.
  - Chưa có bản gate tự quyết khi nào sửa (protocol 2).
  - Oracle dùng simulator nên chỉ là công cụ phân tích, không phải phương pháp.

## Định vị paper A

Nếu kết quả giữ nguyên khi đủ seed, đóng góp dự kiến là:

1. **Protocol lịch sửa chung + oracle clone trạng thái**: tách headroom / xếp hạng / mục tiêu cho test-time action selection trong offline RL.
2. **Bằng chứng rằng trên tập có termination, ngay cả lựa chọn đúng theo return thật ngắn hạn cũng gây hại**, và càng hại khi horizon dài. Điều này đi ngược giả định phổ biến của dòng MOPO/[MOBILE](https://proceedings.mlr.press/v202/sun23q.html)/[TATU](https://arxiv.org/abs/2304.04660) rằng sai số model là nguồn hại chính.
3. **Hai chế độ thất bại phụ thuộc cấu trúc tác vụ** (termination hay không), kèm một TALP hai nhánh làm ví dụ cụ thể.

Novelty của (1) và (2) **chưa được rà hết**: cần tìm các công trình phân tích bằng simulator-reset oracle và các nghiên cứu về lệch horizon/discount trong policy improvement trước khi viết claim.

## Tái lập

Chạy từ `talp_mujoco/`:

```powershell
bash logs/runs_selection_curse_20260925/run_queue.sh
python code/talp_selection_horizon.py --checkpoint logs/runs_selection_curse_20260925/hopper-medium/seed201.pt --dataset hopper-medium --out <json mới>
python code/summarize_selection_curse.py
```

JSON từng seed chứa return, độ dài và coverage của từng episode, cùng chẩn đoán headroom/xếp hạng. Checkpoint `.pt` nằm cạnh JSON.
