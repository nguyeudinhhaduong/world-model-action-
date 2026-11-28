# Kết quả pilot factual-TD gate trên hai dataset

Ngày: 03/11/2026. **Quyết định: NO-GO cho full theo tiêu chí pilot đã khóa.** Đây là development experiment trên hai dataset đã chọn sau khi xem kết quả trước; không tuyên bố novelty, cải thiện an toàn, SOTA hay paper-ready.

## Thực nghiệm đã chạy

Pilot [Kaggle version 1](https://www.kaggle.com/code/duong125/talp-c11-calibration-pilot-20261103-827e97) hoàn tất trên CUDA. Nó nạp lại hai checkpoint của [fork-of-world-model](https://www.kaggle.com/code/duong125/fork-of-world-model), đúng data/split SHA và source snapshot; không retrain BC/world/critic/proposal. Có 8 training seeds 501–508 và 20 online resets `15810000–15810019` mỗi seed/mode. Đây không phải tám seed training hoàn toàn mới: 501–503 đã dùng development trước đó.

Calibrator dùng target TD factual từ dữ liệu offline, không dùng oracle simulator để fit. Validation được chia theo connected episode group thành fit/holdout: 8192/2048 sampled transitions cho mỗi dataset. So sánh bảy mode với cùng checkpoint và reset panel. Pre-run [protocol](TALP_C11_CALIBRATION_PILOT_20261103.md); [implementation](../code/talp_c11_calibration_pilot.py), SHA-256 `8363df5e0bec37b627b684402eed322c662564f7f914915f7813b17304b732d1`.

## Raw return và edit rate

| Dataset | Task | BC ensemble | Proposal | Guard cũ | Raw-score gate | Random-half | Gate hiệu chỉnh |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hopper-medium | 2716,7 | 2774,7 | 3128,6 | 2972,6 | 3079,2 | 2851,1 | **3132,9** |
| Hopper-expert | 4051,0 | 4067,7 | 3863,4 | 3629,8 | 3846,4 | 3935,1 | **3936,1** |

Gate hiệu chỉnh so với các control, mean difference và bootstrap 95% theo 8 training-seed means, có điều kiện trên cùng reset panel:

| Dataset | So với task | So với BC ensemble | So với proposal | So với random-half |
|---|---:|---:|---:|---:|
| Hopper-medium | +416,2 [199,6; 643,1], 7/8 seed | +358,3 [−93,7; 767,7], 7/8 | +4,3 [−38,5; 36,7], 6/8 | +281,8 [112,0; 445,3], 7/8 |
| Hopper-expert | −114,9 [−289,6; 13,4], 3/8 | −131,6 [−332,6; 47,3], 3/8 | +72,6 [19,5; 126,6], 6/8 | +1,0 [−87,5; 108,7], 4/8 |

Hopper-medium thể hiện tín hiệu hơn head0 nhưng CI so với ensemble chứa 0; gate gần như không khác proposal. Hopper-expert có tín hiệu cải thiện so proposal nhưng mean vẫn thấp hơn cả hai BC baseline, và gần random-half. So sánh được định trước nhưng nhiều phép so sánh không có correction; 20 reset và 8 checkpoint seed chỉ đủ pilot. Không gọi các CI này xác nhận paper.

Các edit rate `proposal / random-half / calibrated`: medium 9,22% / 4,57% / 7,71%; expert 9,24% / 4,59% / 8,26%. Cùng lịch reset/opportunity không khớp actual coverage hoặc candidate distance. Do đó việc expert gần random-half không chứng minh hai cơ chế tương đương ở matched coverage. Termination rate task/ensemble/proposal/calibrated: medium 0,537/0,525/0,325/0,312; expert 0,119/0,069/0,250/0,212; các chỉ số này là mô tả, không tách nguyên nhân.

Trên factual holdout, MSE calibrator nhỏ hơn predictor model-score thô ở 3/8 seed medium và 8/8 seed expert. Nhưng target chứa learned tail, và các transition factual không kiểm định score của proposal tại state/action ngoài support. Không suy calibration được bảo đảm từ MSE factual.

## Kết luận nghiên cứu và bước tiếp

Theo quy tắc đã đăng ký, candidate không thắng cả task và BC ensemble với CI dương ở cả hai dataset; dừng full. Phần cải thiện so guard và proposal trên expert là tín hiệu để nghiên cứu tiếp, nhưng random-half chưa được ghép coverage và mean vẫn dưới BC. Hiệu chỉnh Bellman/model không mới tự thân: xem [Bellman Calibration](https://arxiv.org/abs/2512.23694), [MOBILE](https://proceedings.mlr.press/v202/sun23q.html), [Decoupling Policy Extraction](https://arxiv.org/abs/2608.20909). Candidate này chỉ là một tổ hợp cần làm rõ đóng góp và controls, chưa chứng minh novelty kể cả với venue rank B.

Nếu tiếp tục development: đo oracle paired advantage tại state và candidate bank cố định; tách error world transition và learned tail; thêm selector random dùng **cùng candidate bank, actual edit coverage và quy mô perturbation gần khớp**. Kiểm tra liệu cải thiện expert còn khi so random matched-coverage, rồi mới thiết kế phiên bản mới. Oracle chỉ chẩn đoán, không huấn luyện pure-offline. Không chọn test reset dựa trên kết quả vừa xem; final panel vẫn phải kiểm registry.

## Provenance và tái lập

- [Raw pilot outputs](../kaggle_c11_calibration_pilot/output/talp_c11_calibration_pilot/), [independent audit](../kaggle_c11_calibration_pilot/audit_results.json), [monitor log](../kaggle_c11_calibration_pilot/live_log.jsonl).
- `python talp_mujoco/kaggle_c11_calibration_pilot/audit_pilot.py`: xác minh status/CUDA, reset IDs, shape/finiteness, edit budget, checkpoint hashes và tính lại per-seed differences/bootstrap từ raw arrays. Đã pass.
- `TALP_CAL_SMOKE=1` local là technical smoke 1 episode, không dùng trong bảng. Pilot GPU không chỉnh file chạy gốc; phiên full cũ không bị dừng.
