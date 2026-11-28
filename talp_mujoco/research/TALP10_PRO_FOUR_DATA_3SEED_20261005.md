# TALP-10 PRO v2.2: cleanup và pilot 4 dataset × 3 seed

Ngày 05/10/2026. **Pipeline chạy thành công; chưa chứng minh PRO cải thiện ổn định.** `guard_p10` tăng return trung bình trên Walker2d, gần như ngang trên HalfCheetah, giảm trên Hopper và Ant. Cả bốn khoảng bootstrap theo seed của chênh lệch đều chứa 0. Đây là validation exploratory trên subset, không phải kết quả confirmation để nộp paper.

## Phạm vi đã dọn

- Tách `talp10_core.py` từ runner legacy; runner PRO và audit không còn import code cũ. Đã đối chiếu initialization, forward, sampler và bootstrap với các định nghĩa gốc trước khi xóa.
- Cây `code/` còn 6 script: core, runner PRO, protocol/audit, tests, exporter và corpus packer.
- Lưu 39 script legacy và 6 thư mục smoke cũ vào [archive](../archives/legacy_talp_before_pro_cleanup_20261005.zip), kiểm ZIP CRC và SHA256 của cả 86 file rồi xóa bản đang nằm trong cây làm việc. [Manifest cleanup](../archives/cleanup_manifest_20261005.json) ghi các đường dẫn và hash.
- README và liên kết code lịch sử đã được cập nhật. Dataset, nghiên cứu, kết quả thí nghiệm lịch sử có giá trị và checkpoint mới được giữ để truy vết.
- Lần smoke full corpus đầu bị thiếu RAM ở preprocessing Walker2d; kết quả dở dang được lưu riêng trong [failure archive](../archives/failed_full_corpus_smoke_20261005.zip), không đưa vào các bảng dưới.

Sửa phần đọc HDF5 theo episode, cấp phát float32 một lần và tính/áp dụng chuẩn hóa theo khối 4.096 transition. Kiểm thử đối chiếu thống kê với cách tính trực tiếp trên train. Đây là thay đổi bộ nhớ và tổ chức code; không phải bằng chứng tăng chất lượng policy. `--smoke` cũng đã được sửa để giữ danh sách dataset/seed khai báo rõ trong config.

## Thiết lập và kiểm tra

[Config cố định](pro_configs/pilot_four_3seed.json): Hopper, Walker2d, HalfCheetah, Ant thuộc quality **medium**; training seeds **501, 502, 503**; CPU 4 threads. Không tune thêm sau khi xem kết quả từng môi trường. Mode chính để đánh giá là `guard_p10`; vẫn công bố đủ 10 mode.

| Thông số | Technical smoke | Pilot đánh giá hiệu quả |
|---|---:|---:|
| Dataset × training seed | 4 × 3 | 4 × 3 |
| Episode offline mỗi dataset | 128 | 128 |
| Train / validation / test offline | 116 / 6 / 6 | 116 / 6 / 6 |
| Hidden / depth / batch | 32 / 2 / 16 | 64 / 2 / 64 |
| Update task / world / value / proposal | 4 / 4 / 4 / 4 | 5.000 / 2.000 / 2.000 / 1.000 |
| Online validation resets mỗi seed, mỗi mode | 2 | 20 |
| Tổng episode rollout, gồm 10 mode | 240 | 2.400 |
| Hoàn thành, return hữu hạn | PASS | PASS |

Subset được chọn bằng hash initial-state group trong từng split gốc, không xếp hạng theo reward. Giữ nguyên toàn bộ episode/group được chọn; fit observation/reward/RTG scaling và termination weights chỉ từ train. Toàn corpus vẫn được kiểm tra biên episode và identity trước khi chọn subset. Full config mặc định `max_episodes=null`; chưa chạy full-data training trong lượt này.

| Dataset | Train transitions | Offline validation | Offline test |
|---|---:|---:|---:|
| Hopper-medium | 83.406 | 5.438 | 3.718 |
| Walker2d-medium | 108.607 | 6.000 | 6.000 |
| HalfCheetah-medium | 116.000 | 6.000 | 6.000 |
| Ant-medium | 110.463 | 5.763 | 5.687 |

**17 regression tests pass**, gồm train-only preprocessing/weights, group split, train sampler, streamed episode targets, finite horizon, paired gate, prefix budget, protocol hash và explicit smoke config. Kết quả thực tế có đúng shape `[3, 2]` hoặc `[3, 20]` cho mọi mode, không NaN/Inf; source/config/data/metadata hash khớp, episode split không giao nhau. Xem [smoke verification](../logs/pro_smoke_four_3seed_streamed_20261005/verification.json) và [pilot verification](../logs/pro_pilot_four_3seed_20261005/verification.json).

Panel online validation: reset seeds 1.810.000–1.810.019, dùng chung giữa mode và training seed để tính chênh lệch paired. Không chạy lệnh `test`, không có kết quả online test trong lượt này. Kiểm tra identity và tests chống leakage không tương đương chứng minh mọi dạng contamination đều không thể xảy ra; phạm vi audit trước đó được ghi trong [paper review](TALP10_PRO_PAPER_REVIEW_20261005.md).

## Kết quả chính

Raw return trung bình trên 3 × 20 rollout; `task` là BC trung bình action của 3 head, `bc1` là head đầu tiên cố định. `guard_p10` dùng cùng BC task và thêm can thiệp qua gate. Không chọn BC head tốt nhất sau khi xem evaluation.

| Dataset | BC một head (`bc1`) | BC ensemble (`task`) | PRO (`guard_p10`) | Δ raw vs task |
|---|---:|---:|---:|---:|
| Hopper-medium | 2047,48 | 1132,56 | 1105,99 | −26,58 |
| Walker2d-medium | 1164,15 | 1453,51 | 1885,29 | +431,78 |
| HalfCheetah-medium | 123,31 | 106,26 | 109,50 | +3,24 |
| Ant-medium | 1918,38 | 2485,13 | 1973,47 | −511,66 |

Điểm chuẩn hóa dùng reference constants có sẵn trong core để biểu diễn độ lớn trên từng môi trường. Δ dưới đây là **điểm chuẩn hóa**, không phải phần trăm tăng tương đối; không coi là trực tiếp tương đương leaderboard chạy protocol khác.

| Dataset | Δ norm vs task | 95% seed-bootstrap interval | Seed tốt hơn / 3 | Actual edit rate |
|---|---:|---|---:|---:|
| Hopper-medium | −0,817 | [−4,272; +4,924] | 1 | 8,48% |
| Walker2d-medium | +9,406 | [−4,080; +29,605] | 2 | 8,82% |
| HalfCheetah-medium | +0,026 | [−0,308; +0,291] | 2 | 9,20% |
| Ant-medium | −12,167 | [−39,120; +5,680] | 1 | 8,91% |

| Dataset | Δ norm seed 501 | Seed 502 | Seed 503 |
|---|---:|---:|---:|
| Hopper-medium | −4,272 | −3,102 | +4,924 |
| Walker2d-medium | −4,080 | +2,692 | +29,605 |
| HalfCheetah-medium | +0,096 | +0,291 | −0,308 |
| Ant-medium | +5,680 | −39,120 | −3,060 |

Interval lấy training seed làm đơn vị, **có điều kiện trên panel reset cố định**. Ba seed quá ít để ước lượng uncertainty ổn định; 60 rollout không được coi là 60 lần training độc lập. Chưa điều chỉnh multiple comparisons và không dùng interval này như một kiểm định confirmatory.

## Đối chứng và ý nghĩa cho paper

Đủ 10 mode nằm trong [CSV kết quả](../logs/pro_pilot_four_3seed_20261005/figures/pilot_summary.csv), [biểu đồ tương tác](../logs/pro_pilot_four_3seed_20261005/figures/pilot_effects.html) và các raw JSON trong cùng thư mục run. HTML cần truy cập CDN để tải thư viện Vega; CSV và Vega-Lite JSON đọc được độc lập. Matplotlib cài trên máy bị thiếu module, nên exporter đã dùng Altair.

| Δ norm vs task | Hopper | Walker2d | HalfCheetah | Ant |
|---|---:|---:|---:|---:|
| `random_p10` | −1,015 | +5,679 | −0,046 | −7,659 |
| `wvta_p10` | +0,064 | +7,201 | −0,102 | −8,572 |
| `planq_p10` | −1,770 | +9,223 | −0,165 | −6,639 |
| `plan_p10` | +0,115 | +7,816 | −0,139 | −10,353 |
| `guard_p10` | −0,817 | +9,406 | +0,026 | −12,167 |
| `guard_all` | −1,769 | +6,627 | −0,080 | −8,026 |
| `wvta_all` | −17,414 | −26,777 | +4,345 | −53,295 |
| `plan_all` | −16,772 | −26,323 | +1,702 | −47,268 |

1. **Baseline là ưu tiên đầu tiên.** BC một head tốt hơn task ensemble rất nhiều trên Hopper; PRO vẫn thấp hơn BC một head ở Hopper và HalfCheetah. Cần kiểm tra chất lượng BC/head averaging bằng validation độc lập và budget hợp lý trước khi claim lợi ích của planner. Pilot chưa chứng minh lý do nhân quả của chênh lệch này.
2. **Walker2d có tín hiệu để nghiên cứu tiếp, chưa cô lập lợi ích gate.** Random intervention cũng tăng +5,679 điểm; direct-Q đạt +9,223, gần guard +9,406. Cần đo chênh lệch trực tiếp, paired, với direct-Q và random khi khớp actual edit rate/compute.
3. **Gate chưa bảo vệ khỏi giảm hiệu năng.** Trên Ant, guard giảm −12,167 điểm dù edit rate dưới 9%; seed 502 giảm mạnh. Prefix budget giới hạn số lần sửa action, không đảm bảo safe policy improvement.
4. **Can thiệp dày thường gây hại trong pilot này**, nhưng HalfCheetah có mẫu khác. Không được đổi mode thắng theo từng dataset rồi báo thành phương pháp duy nhất. Chất lượng nền HalfCheetah còn thấp nên cần budget/data đầy đủ hơn trước khi diễn giải.
5. **Chưa đủ dữ liệu để đánh giá termination calibration.** Offline validation subset chỉ có 1 terminal transition trên Hopper/Ant và 0 trên Walker2d/HalfCheetah; Brier nhỏ không đủ chứng minh calibration ở trạng thái do policy mới tạo ra.

Vòng tiếp theo nên khóa một baseline BC đủ mạnh, tăng data/budget và số training seed, rồi làm ablation direct-Q/world rollout/gate ở cùng mức can thiệp. Nếu thay đổi thiết kế dựa trên pilot này, ghi nhận là exploratory; chỉ dùng panel test riêng sau khi chốt protocol. Không so số trong bảng này với runner cũ để kết luận v2.2 hơn v1/v2.1: data subset, budget, preprocessing và protocol khác nhau.

## Tái lập

Từ thư mục `talp_mujoco/`:

```powershell
python -m pytest code/test_talp10_pro.py -q
python code/talp10_pro.py train --smoke --config research/pro_configs/pilot_four_3seed.json --device cpu --out logs/smoke_four_new
python code/talp10_pro.py train --config research/pro_configs/pilot_four_3seed.json --device cpu --out logs/pilot_four_new
python code/summarize_talp10_pro.py --results logs/pilot_four_new --out logs/pilot_four_new/figures
```

[Protocol snapshot](../logs/pro_pilot_four_3seed_20261005/protocol_snapshot.json) được tạo sau run và đối chiếu với signature của cả 4 kết quả; đây không phải đăng ký trước hoặc frozen confirmation. Pilot signature: `3d4160d577fe5306c5e644d91b7025f733a387abe929b3d362b7d0d7919dd843`. Smoke signature: `36d46c69c871308d969069a305bf45d121ca5027d19215fc4d2945ed5f23cc0d`.

[Gói source v2.2](../archives/talp10_pro_v22_source_20261005.zip) chứa code/config/report và raw validation JSON của hai run, kèm SHA256 manifest; không chứa corpus hoặc checkpoint. Checkpoint được giữ trong thư mục logs tương ứng. Các tài liệu lịch sử liên kết ngoài package vẫn nằm trong workspace.
