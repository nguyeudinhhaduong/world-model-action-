# TALP: kiểm tra nút thắt của nhánh task và representation

Ngày 25/09/2026. Giữ kiến trúc **task + worldview + world model**. Đây là thí nghiệm chẩn đoán và sửa nền trước khi thử novelty ở gate; không phải method paper hay so sánh SOTA cùng protocol. Dữ liệu train cố định từ Minari, MuJoCo chỉ chấm checkpoint đã khóa.

## Lý do kiểm tra

Trên hai tập Hopper, [BC độc lập 5.000 update](HOPPER_TWO_DATA_CPU_PAPER_PILOT_20260925.md) đạt khoảng 3.196/3.157 raw qua 8 seed, còn TALP task head 2.000 update nhiều khi chỉ vài trăm. Nhánh worldview không thể tạo cải thiện ổn định nếu chính action task làm mốc quá yếu. [Decoupling Policy Extraction (2026)](https://arxiv.org/abs/2608.20909) đã nghiên cứu actor behavior mạnh và critic riêng; [Representation Matters (ICML 2021)](https://proceedings.mlr.press/v139/yang21h.html) đã chỉ ra representation ảnh hưởng lớn đến policy. Vì vậy huấn luyện task tốt hơn hoặc cho encoder thêm tín hiệu factual **không phải novelty tự thân**.

## Đối chứng 1: refit task head, khóa encoder

[`talp_task_head_refit.py`](../archives/legacy_talp_before_pro_cleanup_20261005.zip) lấy checkpoint Closure gốc, giữ nguyên encoder, worldview, critic, dynamics/reward/done; chỉ cập nhật task head thêm **3.000 bước BC**, batch 1.024, trên đúng episode train của checkpoint. Nó lưu checkpoint riêng và chấm source/refit trên cùng 15 reset mới `102007–102021`. Loss factual không đọc MuJoCo eval. Kết quả ở JSON cạnh từng checkpoint trong `logs/`.

Log gốc: [Hopper-simple seed 7](../logs/runs_task_refit_hopper_simple_seed7_20260925.json), [Hopper-medium seed 7](../logs/runs_task_refit_hopper_medium_seed7_20260925.json), [seed 17](../logs/runs_task_refit_hopper_medium_seed17_20260925.json), [seed 27](../logs/runs_task_refit_hopper_medium_seed27_20260925.json).

| Tập / train seed | Validation action RMSE trước → sau | Task raw trước → sau | Mixed raw trước → sau |
|---|---:|---:|---:|
| Hopper simple / 7 | 0,342 → 0,315 | 421,54 → **1.089,55** | 320,84 → 381,50 |
| Hopper medium / 7 | 0,363 → 0,341 | 540,55 → **627,95** | 425,56 → 440,02 |
| Hopper medium / 17 | 0,361 → 0,337 | **2.156,19 → 1.911,35** | 331,53 → 616,53 |
| Hopper medium / 27 | 0,373 → 0,344 | **1.436,28 → 664,60** | 560,06 → 443,63 |

Trên cùng reset `102007–102021`, BC state-only độc lập seed 7 đạt **3.197,72** raw ở Hopper-simple và **3.518,14** ở Hopper-medium. Nó có kiến trúc, đầu vào và tổng update khác TALP; số này là mốc thực dụng cho chất lượng task branch, không là đối chứng nhân quả cho riêng refit. RMSE validation của refit giảm **4/4 checkpoint**, nhưng return task chỉ tăng **2/4**; riêng Hopper-medium tăng 1/3 seed. Điều này bác bỏ cách giải thích đơn giản “chỉ cần thêm BC update trên latent cũ”. RMSE offline tốt hơn không bảo đảm return tốt hơn khi policy đổi phân bố state/history.

BC đối chứng cùng dải reset và return từng episode: [Hopper-simple](../logs/runs_bc_reference_task_refit_hopper_simple_20260925.json), [Hopper-medium](../logs/runs_bc_reference_task_refit_hopper_medium_20260925.json).

## Đối chứng 2: grounding encoder bằng action factual

[`talp_factual_action_grounding.py`](../archives/legacy_talp_before_pro_cleanup_20261005.zip) huấn luyện **từ đầu** với cùng seed, split, 2.000 update, batch 1.024 và optimizer TALP gốc, thêm `L_ground=MSE(tanh(task_head(h)),a_data)` vào objective với trọng số 1. Trong riêng loss này, **task head bị đóng băng tham số**, gradient chỉ đi vào shared encoder; nhánh worldview/TALP vẫn không được cập nhật encoder thông qua objective của chúng. World model, hai nhánh quyết định và beta gate được giữ lại. Kiểm tra gradient độc lập đã xác nhận aux loss cập nhật encoder nhưng không cập nhật task/worldview/critic/world heads.

Đây là phép thử xem shared encoder học từ dynamics/reward/critic có thiếu thông tin cho action task hay không. Nó còn có thể làm world model kém đi, nên phải báo cả validation dynamics/reward và return task/mixed. Không diễn giải cải thiện của aux loss là novelty vì action-grounded representation và policy learning đã có tiền lệ trong literature.

Lượt đầu cùng seed 7/batch 1.024/2.000 update trên reset mới `104007–104021`:

| Tập | Validation BC RMSE gốc → grounded | Task raw gốc → grounded | Mixed raw gốc → grounded |
|---|---:|---:|---:|
| Hopper-simple | 0,312 → **0,246** | 418,12 → **823,39** | 317,41 → **391,67** |
| Hopper-medium | 0,325 → **0,277** | 531,93 → **784,96** | 424,48 → **583,57** |

Log có checkpoint và return từng episode: [Hopper-simple](../logs/runs_factual_grounding_hopper_simple_seed7_20260925.json), [Hopper-medium](../logs/runs_factual_grounding_hopper_medium_seed7_20260925.json). BC độc lập trên đúng dải reset đạt [3.083,01 Hopper-simple](../logs/runs_bc_reference_factual_grounding_hopper_simple_20260925.json). Grounding cải thiện task và mixed ở cả hai **seed-7 pilots**, nhưng còn cách xa BC; không đủ để khẳng định cải thiện qua seed.

Đã huấn luyện tiếp Hopper-simple với cùng cấu hình action-grounding ở train seed 17 và 27, **không chọn checkpoint theo return**. Trên cùng 15 reset `104007–104021`, [seed 17](../logs/runs_factual_grounding_hopper_simple_seed17_20260925.json) cho `task=519,31`, `mixed=340,43`; [seed 27](../logs/runs_factual_grounding_hopper_simple_seed27_20260925.json) cho `task=596,80`, `mixed=496,26`. Ba seed grounded có **task 646,50 ± 158,01** và **mixed 409,45 ± 79,42 raw** (SD giữa train seed), vẫn rất thấp so với BC độc lập đã chạy trên Hopper-simple. Ba lượt có validation BC RMSE khoảng `0,246/0,249/0,249` nhưng return khác nhau; không suy từ RMSE ra điểm MuJoCo.

## Audit đầu vào lịch sử của task branch

[`talp_task_history_audit.py`](../archives/legacy_talp_before_pro_cleanup_20261005.zip) giữ checkpoint khóa và so bốn cách đưa lịch sử vào encoder task: đủ `a_{t-1},r_{t-1}`; bỏ cả hai; chỉ action; chỉ reward. World model và nhánh worldview không được dùng để chọn action trong audit này. Bản action-grounded seed 7 ở Hopper-simple có `task actual=848,31`, `reward_only=2.925,58` raw trên 15 reset thăm dò `106007–106021`; Hopper-medium có `actual=779,17`, `reward_only=474,94`. Nguồn [audit hai tập](../logs/runs_task_history_validation_audit_two_hopper_20260925.json). **Không có cải thiện nhất quán giữa hai tập.**

`reward_only` được chú ý **sau khi xem** 15 reset thăm dò. Trên [100 reset mới `107007–107106`](../logs/runs_task_history_fresh100_hopper_simple_20260925.json), Hopper-simple grounded seed 7 lặp lại `reward_only=2.970,11` so với `actual=841,10`. Tuy vậy [BC seed 7 cùng 100 reset](../logs/runs_bc_reference_task_history_fresh100_hopper_simple_20260925.json) đạt **3.178,19**, cao hơn reward-only **208,08 raw**; reward-only thua BC **100/100 episode** và có worst-decile paired delta khoảng **−1.623,64**. Đây là tín hiệu riêng một tập/seed, không phải SOTA.

Kiểm tra thêm hai seed Hopper-simple trên đúng 15 reset thăm dò: [seed 17](../logs/runs_task_history_audit_hopper_simple_seed17_20260925.json) có `actual=518,26`, `reward_only=426,53`; [seed 27](../logs/runs_task_history_audit_hopper_simple_seed27_20260925.json) có `actual=606,16`, `reward_only=619,98`. Lợi ích lớn chỉ xuất hiện ở **1/3 train seed**, nên 100 episode của seed 7 không chứng minh phương pháp ổn định.

Kiểm tra offline không chọn được đúng mode: trên validation factual Hopper-simple, action RMSE của grounded `actual=0,279` tốt hơn `reward_only=0,343`, dù rollout có thứ tự ngược. Hopper-medium cũng ưu tiên actual (`0,314` so với `0,392`). Vì vậy **không được dùng RMSE validation để tuyên bố đã chọn reward-only mà không nhìn MuJoCo eval**. [`talp_task_feedback_jacobian.py`](../archives/legacy_talp_before_pro_cleanup_20261005.zip) đo độ nhạy local của action với action trước trên validation; [JSON](../logs/runs_task_feedback_jacobian_two_hopper_20260925.json) cho p90 grounded Hopper-simple **0,585**, medium **0,671**. Chỉ số này cũng không phân biệt tập hưởng lợi và tập bị hại; hơn nữa nó chưa tính động lực học môi trường. [Feedback in Imitation Learning](https://arxiv.org/abs/2102.02872) và [Stable-BC](https://arxiv.org/abs/2408.06246) đã nghiên cứu lỗi tích lũy và ổn định của BC, nên không nhận việc bỏ history hoặc dùng Jacobian đơn lẻ là novelty.

## Quyết định nghiên cứu

Chỉ tiến tới gate/worldview mới khi task branch đạt chất lượng gần baseline BC độc lập **trên nhiều train seed**, và world model không suy giảm factual fit. Nếu action-grounded encoder không giải quyết được, cần thử task branch state-only bên trong TALP như một ablation kiến trúc, rồi kiểm định proposal bằng checker tách episode ở cùng coverage. Một kết quả dương trên một seed chưa đủ để khẳng định phương pháp tốt hơn [GFP](https://arxiv.org/html/2512.03973v2), vốn dùng 1 triệu update, 8 seed và 100 episode/seed trên bốn Minari ID trùng.
