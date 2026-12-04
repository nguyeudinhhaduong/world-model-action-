# Checklist đánh giá RL

Dùng ở cổng 2 (thiết kế) và cổng 6 (quyết định). Mỗi mục trả lời Có / Không / Không áp dụng kèm lý do.

## Dữ liệu và leakage

- [ ] Chuẩn hóa observation/reward/RTG chỉ fit trên train split (lỗi từng có ở runner TALP-10 cũ).
- [ ] Mọi thống kê dùng trong loss (ví dụ `pos_weight` termination) chỉ lấy từ train.
- [ ] Split theo group: episode chung nội dung, initial state hoặc reset seed nằm cùng split. Các mức simple/medium/expert của cùng môi trường **chung reset**; nếu pool nhiều dataset thì union group trên toàn corpus trước khi split.
- [ ] Không đưa realized RTG, nhãn simulator hay oracle clone vào input/training. Oracle chỉ để chẩn đoán; nếu dùng để train thì khai báo là simulator-aided.
- [ ] Reset panel online không trùng collection seed; validation và test là hai block khác nhau.
- [ ] Chưa từng xem test panel trong vòng thiết kế này. Đã xem → vòng đó exploratory, cần panel mới.
- [ ] 10 dataset thuộc 4 họ môi trường; không gọi là 10 môi trường độc lập.

## Control bắt buộc cho phương pháp sửa action / chọn action

- [ ] **BC mạnh**: so với BC đơn (head0) và BC ensemble; BC tham chiếu không được yếu hơn mức BC đã biết (state-only BC 5k update ≈ 98 normalized trên Hopper-medium). Baseline yếu tạo headroom giả.
- [ ] **Random cùng actual coverage**: số edit thực tế khớp, cùng thời điểm hoặc cùng phân phối thời điểm. Báo edit rate thực cho mọi mode.
- [ ] **Selector đơn giản**: direct-Q (`planq`), proposal trực tiếp, reward-only.
- [ ] **Ablation bỏ đúng thành phần mới**, giữ nguyên candidate set, compute, checkpoint.
- [ ] Cùng checkpoint, cùng candidate bank, cùng reset panel giữa các mode (paired design).
- [ ] Compute-matched: nếu phương pháp dùng thêm update, control cũng được thêm update tương ứng.

## Value / world model

- [ ] Value dùng cho continuation phải là Q của policy tham chiếu (FQE), không phải MC của behavior policy, trừ khi đó là ablation.
- [ ] Horizon: dùng `tau = T_max - t`, gamma=1 khớp return episodic; gamma<1 chỉ là ablation (γ=0.99 từng làm hỏng oracle trên Hopper).
- [ ] Weighted BCE termination: hiệu chỉnh `logit(p) = logit(q) - log(w)`; báo Brier so với predictor hằng, số positive.
- [ ] Báo Bellman residual nhưng **không** coi nó là bằng chứng Q đúng; đo ranking (Spearman với true advantage trên oracle state) khi có thể.
- [ ] Kiểm tra tail/value error so với one-step world error trước khi tối ưu world model (oracle 05/10 cho thấy tail error lớn hơn 56–146 lần).

## Thống kê

- [ ] Đơn vị độc lập là **training seed**. Episode trong cùng seed không phải mẫu độc lập.
- [ ] Paired delta theo seed (mode − task trên cùng reset), bootstrap CI95 theo seed. Ghi rõ CI conditional trên reset panel cố định; nếu cần cả hai nguồn biến thiên thì dùng crossed bootstrap.
- [ ] Pilot ≥3 seed chỉ để quyết định GO/KILL; confirmation 8 seed × 100 episode.
- [ ] Tổng hợp nhiều dataset: IQM + stratified bootstrap CI (Agarwal et al., rliable, NeurIPS 2021), kèm performance profile; không chỉ báo mean.
- [ ] Nhiều so sánh: khai báo primary trước; so sánh phụ ghi là exploratory hoặc hiệu chỉnh (Holm).
- [ ] Báo cả lower tail: p05 episode delta, tỷ lệ termination, số seed tệ hơn baseline.
- [ ] Normalized score dùng REFS trong `talp10_core.py`; số literature chỉ để tham khảo, không phải matched comparison.

## Tái lập

- [ ] SHA256 source/config/data + package versions trong output.
- [ ] Return thô từng episode, không làm tròn.
- [ ] Lệnh tái lập chạy được từ thư mục gốc repository.
- [ ] Output dir mới, không ghi đè; source snapshot đi kèm run.
