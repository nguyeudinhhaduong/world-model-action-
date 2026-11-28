# TALP closed-loop repair: world model sửa lỗi vòng kín của task policy — kết quả âm

Ngày 25/09/2026. Pilot CPU trên **checkpoint đã khóa**, không phải protocol GFP. Kiến trúc giữ đủ: task (BC state-only đã khóa) + worldview (đề xuất sửa action) + world model (ensemble dynamics + termination). MuJoCo chỉ dùng để chấm.

## Động cơ

BC Hopper-medium seed 12 ngã **100/100 episode** (~1.567 raw) dù validation RMSE bằng seed tốt (0,259 so với 0,260). Lỗi nằm ở vòng kín, không ở từng action. Giả thuyết: nhánh worldview không nên tìm action có Q cao hơn (tín hiệu phản thực, không kiểm được offline) mà chỉ sửa nhỏ action task khi world model dự đoán **vòng kín của chính task policy** sẽ đi tới termination hoặc vào vùng policy imitation kém.

## Cơ chế đã code

[`talp_closed_loop_repair.py`](../archives/legacy_talp_before_pro_cleanup_20261005.zip):

- World ensemble 4 mạng, 4.000 update, batch 1.024/mạng, trên đúng episode train của BC. Validation: next-obs RMSE chuẩn hóa ≈ 0,030, **done AUC ≈ 0,9999**.
- Competence: 3 mạng dự đoán log lỗi imitation **out-of-fold** của chính BC, học trên nửa episode validation; Spearman trên nửa còn lại ≈ 0,48–0,50.
- Worldview: 16 ứng viên `a_task + δ`, `‖δ‖` bán kính 0,15/chiều, rollout 10 bước trong model với task policy tiếp quản. Rủi ro = xác suất termination tích lũy + competence + bất đồng ensemble, chuẩn hóa trên state calibration. Ngưỡng đặt để 10% state calibration bị can thiệp.
- Đối chứng cùng checkpoint, cùng reset `131007–131036`: `base`, `random` (sửa ngẫu nhiên với **cùng coverage thực tế** như `full`), `done_only`, `competence_only`.

## Kết quả: Hopper-medium, 8 train seed × 30 episode

Raw mean ± SD giữa train seed. JSON từng seed có return, độ dài episode và coverage: [`logs/runs_closed_loop_repair_20260925/hopper-medium/`](../logs/runs_closed_loop_repair_20260925/hopper-medium/).

| Policy | Raw | Normalized (D4RL ref) | Seed thắng `base` | Coverage rollout |
|---|---:|---:|---:|---:|
| `base` (BC khóa) | **3.168,0 ± 725,6** | **98,0** | — | 0% |
| `full` | 1.689,8 ± 632,0 | 52,5 | 0/8 | 9–12% |
| `random` cùng coverage | 2.706,2 ± 704,7 | 83,8 | 1/8 | 9–12% |
| `done_only` | 2.900,4 ± 1.014,7 | 89,7 | 3/8 | 4–20% |
| `competence_only` | 1.739,6 ± 759,2 | 54,1 | 1/8 | 6–12% |

Từng seed (`base / full / random / done_only`): 7: 3.531/1.505/3.281/3.547 · 8: 3.585/1.226/3.419/3.583 · 9: 3.537/1.456/2.922/3.316 · 10: 3.572/1.555/2.031/3.496 · 11: 2.595/2.457/2.899/3.133 · 12: 1.571/1.097/1.470/1.372 · 17: 3.404/1.343/2.292/1.182 · 27: 3.549/2.879/3.336/3.574.

## Đọc kết quả

1. **Sửa do model chọn tệ hơn sửa ngẫu nhiên ở cùng coverage** (`full` 52,5 so với `random` 83,8 normalized, 0/8 seed thắng). World model dự đoán factual rất tốt (AUC 0,9999) nhưng vẫn bị khai thác: lấy argmin trên 16 ứng viên sẽ chọn đúng những action có sai số model thuận lợi nhất (optimizer's curse). Đây là cùng failure mode với Closure `mixed`, verifier và error budget trước đó, nay tái hiện với **đối chứng random cùng coverage**, nên không thể quy cho gate mở quá rộng.
2. **Competence out-of-fold là thành phần gây hại mạnh nhất.** Dự đoán lỗi imitation có tương quan trên state thật (ρ ≈ 0,48), nhưng khi dùng để lái trạng thái thì kéo policy vào vùng model ngoại suy.
3. `done_only` hại ít nhất và cứu được seed 11 (+538), nhưng làm sập seed 17 (−2.222). Không ổn định.
4. **Phát hiện offline cũng không đạt:** tỷ lệ ngã tưởng tượng h=300 của task policy trong world model có Spearman −0,46 với return thật qua 8 seed, và không tách được seed 12.
5. Nhiễu nhỏ (10% bước, bán kính 0,15) cũng giảm BC từ 98,0 xuống 83,8. BC Hopper-medium rất mong manh với can thiệp.

Lượt smoke trước đó (world model 50 update, 1 episode) cho `full` cứu seed 12 lên 3.531. **Đó là nhiễu**, không lặp lại khi train model đủ và chấm 30 episode. Đây là lý do không tin smoke hay kết quả một episode.

## Quyết định

Bác bỏ closed-loop repair ở dạng chọn action tại test time. Qua các báo cáo ngày 24–25/09 đã có **chín biến thể** "model/critic học offline chọn hoặc lọc action lúc suy luận", và biến thể nào cũng thua task policy trên Hopper. Không nên thử biến thể thứ mười của cùng họ.

Hai hướng còn có cơ sở:

- **A. Paper phân tích/thực nghiệm:** optimizer's curse của test-time action selection bằng model học offline trên Minari locomotion. Bằng chứng đã có trên Hopper, đối chứng random cùng coverage là điểm mạnh. Cần mở rộng ra 5 tập, thêm Q-critic selection, và đo tương quan giữa sai số model trên ứng viên được chọn và mức hại.
- **B. Đổi vai trò world model sang lúc train:** dùng model để sinh state vòng kín của task policy rồi regularize task policy trên đó, thay cho việc chọn action lúc test. Hướng này đụng [CCIL (ICLR 2024)](https://arxiv.org/abs/2310.12972) và [SCAS (NeurIPS 2024)](https://arxiv.org/abs/2410.19400), nên phải có khác biệt rõ và cần GPU/Kaggle để chạy ở quy mô paper.

Về SOTA: BC 5k update đã đạt 98 normalized trên Hopper-medium, cao hơn con số GFP 79,6. Khoảng trống thật so với [GFP](https://arxiv.org/html/2512.03973v2) nằm ở Walker2d (133,7) và HalfCheetah (121,3), nơi cần cải thiện vượt behavior bằng value. Muốn so trực tiếp phải chạy lại FQL/GFP bằng [code chính thức](https://github.com/Simple-Robotics/guided-flow-policy) cùng protocol.
