# TALP-C11: vòng cải thiện tự động có giới hạn, 06/10/2026

User yêu cầu tiếp tục nghiên cứu/smoke khi đi ngủ; khi hết cải thiện thì xuất
một file Python tự chứa code và settings cho Kaggle, tránh lỗi argv notebook.
Không có file C11 hiện hữu trong source/archive filenames đã kiểm; tên C11
ở đây chỉ bản kế tiếp của PRO, không giả định một thuật toán chưa được cung cấp.

## Mục tiêu và điều kiện dừng

Không coi smoke là phép xác nhận SOTA. Đối chiếu GFP/FQL từ paper sơ cấp để thấy
khoảng cách, không gọi kết quả subset/ít update là benchmark tương đương.
Ngân sách phát triển tối đa 4 vòng cơ chế (không tính sửa bug), 90 phút CPU;
dừng khi 2 vòng cơ chế liên tiếp không thắng control liên quan hoặc khi hết
budget, rồi hoàn thành file standalone và kiểm notebook/CLI/resume.
Không quét tham số vô hạn. Test reset 2.810.000+ giữ nguyên.

## Vòng 0: baseline có headroom thật

Giữ checkpoints pilot v2.2, 4 medium dataset, 128 episode subset, seed501–503,
hidden64 depth2. Tiếp tục task thêm15.000 updates batch128 (đã có5.000), world
thêm6.000 (đã có2.000); cố định training seed samplers riêng, ghi salt và budget.
So head0 với ensemble BC trên panel **8.810.000–8.810.005**. Không chọn head bằng
online returns; anchor mặc định head0 cho mọi task. Giữ ensemble như control.

## Vòng 1: khởi tạo critic và horizon conditioning

Đóng băng cùng task/world foundation, reset Q về cùng initialization.
Mỗi variant cùng6.000 critic updates và1.500 proposal updates, batch128:

- `plain`: FQE6.000 updates, target policy chính xác head0, gamma1 finite horizon.
- `mc_init`: MC2.000 updates chỉ khởi tạo, rồi FQE4.000 updates; final target là
  frozen task FQE, không đánh tráo behavior MC thành giá trị task.
- `potential`: FQE6.000 updates với Q=Phi(tau)+U; Phi=mean reward TRAIN × geometric
  remaining duration, residual target giữ nguyên reward/discount/termination.

Primary của vòng: `mc_init` guard vs task/head0 và `plain` guard, metric paired
normalized return theo training seed. `potential` là control conditioning, không
claim reward shaping/MC initialization là novelty. Dev panel **9.810.000–9.810.005**.
Modes mỗi variant: bc1/task, bc_ensemble, random_p10, proposal_p10, planq_p10,
guard_p10. Tất cả selectors cùng schedule và prefix budget0.1. Ghi actual edits;
khác coverage thì không claim ranking improved nhờ so random.

## Vòng 2 (nếu chẩn đoán cho phép): duration/residual critic

Q=mu*L+U, L là expected discounted alive duration under same frozen task policy,
U là centered reward return. Train1+gamma*alive*Lnext và (r-mu)+gamma*alive*Unext;
L(tau=0)=U(tau=0)=0. Mu chỉ TRAIN. Cùng update budget; thêm critic hai output raw
làm capacity control nếu phát sinh tín hiệu tốt. Dev panel **10.810.000–10.810.005**.
Đây là cấu trúc candidate cần so successor features/reward-centering prior art,
không tuyên bố chưa ai làm.

## Vòng 3 / validation mới

Chỉ thêm cơ chế nếu log chỉ ra lỗi mới phân biệt được; ghi amendment trước run.
Best development variant được so lại control trên panel **11.810.000–11.810.009**
(validation đã dành trước, không final test). Khác việc chọn variant trên dev với
confirmation frozen độc lập. Nếu local signal yếu, xuất C11 với controls và
claim status rõ thay vì tự gắn nhãn SOTA.

## File Kaggle và kiểm bắt buộc

Một `.py` chứa dataset catalog, grouped audit/split, train-only preprocessing,
models/training/evaluation, config/profile, data discovery, logs/PASTE, resume.
Không import bất kỳ module TALP/local source nào, không argparse/đọc sys.argv.
Cho phép import stdlib/PyTorch/NumPy/h5py/Gymnasium/MuJoCo; auto-install chỉ khi
setting bật trên Kaggle, không cài lại torch CPU thay torch CUDA.
Kiểm exec pasted cell không __file__, argv có `-f kernel.json`, chạy từ thư mục
không chứa module TALP, config unknown keys, partial/completed resume signature,
boundary horizon, train-only potential/scale và FQE target identity.

Lưu SHA256/source snapshot/config/data/packages, raw seed×episode returns,
edit/termination, phase progress và lỗi. Không ghi đè pilot/checkpoints cũ.

## Amendments trước run

1. Trước khi xem kết quả vòng 1 đầy đủ: thêm probe trên reset **13.810.000**, time20,
   mỗi seed501–503 của 4 medium. Khóa candidate bank bằng proposal `plain`; mọi
   critic chấm cùng action. Clone MuJoCo integration/cache/wrapper/RNG, thử một
   action rồi tiếp tục đúng head0 tới horizon thực. Oracle chỉ chẩn đoán, không
   đưa reward/label vào training hoặc tune tham số. Ghi rank, true selected
   advantage, world-vs-tail error và repeat-restoration assertion. Block mới
   không phải validation 12.810.000+ hoặc test 2.810.000+.
2. Kiểm tra resume ngoài tiến trình phát hiện fingerprint v1 phụ thuộc thứ tự
   `frozenset` trong bytecode constants/PYTHONHASHSEED. V2 canonicalize constants;
   đây là sửa infrastructure, không đổi training loss hay selector. Giữ nguyên
   source/checkpoint/log v1 đã chạy, xác minh same-source bằng SHA256 đầy đủ khi
   so variants. Không sửa checkpoint cũ để giả nhận signature v2.
3. Trước vòng 2: chạy cả `plain`, `mc_init`, `duration`, `double_raw` trên panel
   10.810.000–10.810.005. `mc_init` là control có thang Q tốt nhất của vòng 1;
   plain/capacity control cùng6.000 FQE updates; MC2.000+FQE4.000. Foundation
   và proposal1.500 giữ nguyên. Phiên bản v2 sửa fingerprint và kiểm config khi
   evaluate; không đổi loss/selector của plain hoặc MC. Không so chênh lệch
   giữa panel 9.810.000 và10.810.000 như paired improvement.
4. Trước khi xem vòng2 đầy đủ: thêm **baseline-support control** cho HalfCheetah
   vì task chỉ khoảng3–6 normalized, MC behavior trên offline validation khoảng
   5.616 raw nhưng actual task khoảng132–470 raw (khác policy/state distribution).
   Chạy BC từ cùng initialization, hidden64 depth2, batch128,20.000 updates,
   seed501–503, toàn bộ corpus train vs subset128; không world/Q/proposal training.
   Mọi preprocessing train-only; modes task/head0 và ensemble, paired panel mới
   **14.810.000–14.810.005**. Primary: full-data task vs subset task.
   Đây là kiểm headroom/support, không claim data scale là method novelty và
   không tính như một sweep sửa gate. Không dùng kết quả này để tune selector.
5. Khóa validation trước khi xem panel11.810.000+: chỉ evaluate checkpoint
   vòng2 `plain`, `mc_init`, `duration`, `double_raw`, không thêm training hoặc
   chọn best seed/head/dataset.10 reset×3 seeds,6 modes,4 datasets. Primary vẫn
   MC guard vs task và plain guard; duration/capacity là contrasts secondary.
   Báo toàn bộ bảng, không coi CI bootstrap3 seeds là confirmation/SOTA.
   Sau vòng2 và validation này dừng thiết kế mechanism mới nếu không có primary
   vượt task và controls; hoàn tất file, test và report. Final test2.810.000 chưa xem.
6. Sau khi đã xem development-validation: bản giao v4 chọn `duration` làm
   candidate mặc định vì tránh collapse Walker của MC/critic raw. Đây là
   **lựa chọn exploratory sau validation**, không biến duration secondary thành
   primary confirmatory. MC-primary vẫn báo thất bại, mọi control vẫn có trong
   file; không tuyên bố duration thắng BC mạnh hoặc có novelty đã xác minh.
