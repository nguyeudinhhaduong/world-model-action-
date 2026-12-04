# Smoke, pilot, confirmation và đọc log

## Trước run

- Lưu config/source/checkpoint/data SHA256, package/environment versions, split
  selection và seeds. Source snapshot giúp replay khi code tiếp tục thay đổi.
- Tách training seed, offline group split seed và online reset seed. Nhiều reset
  của cùng checkpoint không tạo thêm training seed. Giữ episodes/content/reset
  groups trùng trong cùng split; fit mọi scaler/prior trên train.
- Chọn control loại được giải thích thay thế: BC mạnh (single head và ensemble
  nếu averaging yếu), direct-Q/proposal, ablation bỏ thành phần, random cùng
  actual edits, compute/extra-training control khi thay budget.
- Ghi finite horizon, reward objective, panel chưa dùng, primary duy nhất và
  quy tắc dừng trước khi nhìn score. Chọn quy mô theo tài nguyên thật; không
  áp một số task/seed/episode cố định cho tất cả công trình.

## Log và kiểm trong run

Lưu raw returns dạng `[training_seed, reset_episode]`, lengths, terminated,
truncated, actual edit counts, wall time, progress và lỗi; giữ mapping ID.
Name `p10` không bảo đảm 10% actual edits. Nếu có prefix budget, kiểm sau mỗi
live prefix. Log grad/loss/target scale, action clipping, gate rejection và
signal phù hợp giả thuyết thay vì mọi tensor.

Technical smoke chỉ kiểm thực thi. Pilot dùng checkpoint đã học vẫn exploratory
dù nhiều reset. Không đổi primary/threshold khi run đang diễn ra rồi gọi frozen.
Tái chạy check khi code/config thay đổi hoặc có failure; không lặp tests/run
nặng chỉ để có thêm đầu ra.

Với simulator branching, restore full state, derived caches, wrapper elapsed
steps và RNG. Replay một reference step phải khớp reward/observation/done trước
khi dùng oracle. Oracle một edit rồi baseline tới horizon là label chẩn đoán;
không lấy label đó fit/tune một method rồi gọi pure offline. Có thể tính expected
random advantage trên đúng accepted states để so selector, nhưng đó không phải
return của random closed-loop policy.

## Coverage và compute

Replaying acceptance times chỉ khớp khi cả trajectories còn sống; log count
differences, đừng gọi exact matched nếu khác. Cùng action count cũng chưa khớp
perturbation magnitude hoặc proposal family. Báo cả controls với cùng candidates
và random-noise controls. Nếu method giảm edits, cần control loại hiệu ứng giảm
coverage trước claim ranking tốt hơn.

Cùng thực hiện depth/forward calls cho controls cho phép so rule với compute
ngang nhau, nhưng che mất latency thực của baseline ngắn. Báo cả cấu hình control
đã chạy và estimate forward counts rõ là chưa phải wall time production đo được.

## Thống kê và quyết định

Tính paired delta trên cùng reset IDs **trong từng training seed**, rồi bootstrap
hoặc CI ở cấp seed theo estimand. Task aggregate cần weighting/report rõ; không
pool các episode như độc lập để phóng đại độ chắc chắn. Ba seed chỉ cho tín hiệu
thô; percentile CI degenerate với một seed không phải uncertainty hợp lệ.

Trình bày raw return, normalization reference, paired seed deltas/CI, tail loss,
termination và coverage. p05 hoặc worst seed là mô tả, không tự gọi CVaR guarantee.
Đối chiếu missing episodes/NaN/hash trước mean. Các panel đã xem dùng cho phát
triển; confirmation dùng fresh frozen panel và exact source/config versions.

Đủ bằng chứng thì tiếp tục vòng mới có giả thuyết mới trong budget. Tín hiệu âm
thì ghi cả control gây bác bỏ; không loại task/seed vì bất lợi. Báo riêng kết quả
âm của mechanism và giới hạn do baseline yếu, undertraining hoặc thiếu support.
