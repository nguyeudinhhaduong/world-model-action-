# Nghiên cứu TALP Closure: dùng gì, đổi mới ở đâu, đã chứng minh được gì?

Ngày 24/09/2026. Trạng thái: **giả thuyết nghiên cứu đang kiểm chứng**. Đây là phương pháp `closure` đã chạy trong `nghien_cuu_talp_mujoco.py`, không phải đề xuất chưa triển khai. Kết quả hiện tại chưa đủ để tuyên bố phương pháp mới hơn về mặt học thuật, cải thiện ổn định, an toàn hoặc đạt SOTA.

## 1. Câu hỏi nghiên cứu

Trong pure-offline RL, ta chỉ biết kết quả của hành động đã được ghi ở mỗi trạng thái. Khi policy đề xuất một hành động khác, giá trị của nó do critic hoặc world model **ước lượng**, chứ không có nhãn phản thực để kiểm tra trực tiếp. TALP Closure thử một nguyên tắc duy nhất: **chỉ can thiệp khi chênh lệch giá trị Q giữa hành động đề xuất và hành động nền phù hợp với chênh lệch Bellman một bước do world model dự báo, và điểm số này cải thiện liên tiếp trên đường hành động sẽ thực thi**.

Phương pháp học hoàn toàn từ Minari `mujoco/invertedpendulum/medium-v0` (99.075 transition). MuJoCo chỉ được chạy **sau huấn luyện để đánh giá**; return từ mô phỏng không tạo nhãn, cập nhật mạng, chọn checkpoint hoặc chỉnh ngưỡng gate. Đây là ràng buộc pure-offline của nghiên cứu.

## 2. Hệ thống đang dùng những gì?

| Thành phần | Vai trò cụ thể trong mã | Nguồn tín hiệu |
|---|---|---|
| Task policy | Behavior cloning hành động trong dataset; cho hành động nền `a₀`. | Hành động đã ghi |
| Shared encoder và bản EMA | Mã hóa quan sát, hành động trước, reward trước thành trạng thái ẩn `h`; EMA làm neo chậm thay đổi. Gradient của các objective policy không đi vào encoder. | Transition đã ghi |
| Hai critic và hai target critic | Học TD trên hành động đã ghi; đánh giá chênh lệch Q cho hành động đề xuất bằng target critic. | Reward và transition đã ghi |
| World model một bước | Dynamics, reward và xác suất kết thúc được học trên transition thật trong dataset; dự báo `h'`, `r`, `done`. | Transition đã ghi |
| Worldview head và TALP direction | Sinh hành động đề xuất từ trạng thái ẩn; hướng TALP dịch trạng thái ẩn để tạo đề xuất khác. | Objective policy dựa trên các mạng đã học |
| Closure gate | So chênh lệch Q với chênh lệch Bellman của đề xuất; chọn mức trộn trên đường hành động rời rạc. | Dự đoán của critic và world model |

Hành động được chuẩn hóa trong `[-1,1]`, rồi đổi đúng sang giới hạn môi trường khi thực thi. Đề xuất được chặn trong bán kính RMS `0,5` so với task action. Những chi tiết này kiểm soát biên độ can thiệp; chúng không phải đóng góp mới riêng lẻ.

### Luồng quyết định, từng bước

1. Encoder tạo `h`; task head tạo hành động nền `a₀`. Target critic chấm một tập ứng viên gồm `a₀`, worldview action và các hành động nhiễu gần `a₀`.
2. Độ mong manh của quyết định được ước lượng từ khoảng cách giữa các ứng viên đứng đầu, tỷ lệ ứng viên gần tốt nhất và độ bất đồng của critic. TALP direction dịch `h` một lượng tỉ lệ với độ mong manh để **sinh** worldview proposal. Proposal còn được trộn 75% từ worldview và 25% từ ứng viên tốt nhất.
3. Proposal được giới hạn trong bán kính hành động. Gate dựng đường `a(β)=a₀+β(proposal−a₀)` với `β` từ `0` đến `0,35`, mặc định có 4 đoạn bằng nhau.
4. Với từng điểm trên đường, gate tính điểm Closure ở **biểu diễn gốc chưa bị dịch**. Nó lấy tiền tố dài nhất mà mỗi đoạn đều cải thiện điểm số hơn margin. Nếu đoạn đầu thất bại hoặc điểm không hữu hạn, `β=0` và hành động thực thi đúng bằng `a₀`.

Lưu ý: mode `fixed` cố định `β=0,35`; `endpoint` chỉ xét điểm cuối dương; `no_talp` tắt dịch ẩn nhưng vẫn giữ worldview proposal và gate; `task` chỉ dùng `a₀`. Chúng là các phép tháo thành phần để phân tích, không phải những phương pháp được chọn từ kết quả mô phỏng.

## 3. Công thức Closure hoạt động thế nào?

Gọi `a₀` là hành động task và `a` là một điểm trên đường đề xuất. Với hai target critic đánh giá ở `h` và neo EMA `h̄`, mã lấy **giá trị nhỏ nhất của bốn chênh lệch cùng cặp hành động**:

```text
g_Q(h,a) = min_{s∈{h,h̄}, j∈{1,2}} [Q_j(s,a) − Q_j(s,a₀)]
```

World model tạo Bellman backup một bước:

```text
B(h,a) = r̂(h,a) + γ[1 − p̂_done(h,a)] · min_j Q_j(ĥ_next(h,a), π_task(ĥ_next(h,a)))
g_B(h,a) = B(h,a) − B(h,a₀)
D(h,a) = |g_Q(h,a) − g_B(h,a)|
C(h,a) = g_Q(h,a) − D(h,a)
```

Trong bản chạy này `γ=0,99`. `C` là **điểm Closure**, còn `D` là sai khác giữa hai phép xếp hạng hành động. So sánh *chênh lệch với cùng `a₀`* giúp triệt tiêu một phần sai lệch cộng chung của giá trị tuyệt đối. Nó không triệt tiêu sai lệch phụ thuộc hành động.

Ví dụ: nếu critic dự báo `g_Q=+0,08`, model dự báo `g_B=+0,06`, thì `C=+0,06`. Nếu critic vẫn dự báo `+0,08` nhưng model dự báo `−0,02`, thì `C=−0,02`; gate có lý do từ chối dù critic thích hành động đó. Ngược lại, nếu cả critic và model cùng sai theo một hướng, `C` vẫn có thể dương. Vì thế Closure là **bộ lọc dựa trên mô hình học được**, không phải chứng nhận an toàn hay chênh lệch return phản thực thực tế.

Gate kiểm tra **mức tăng `C` giữa hai điểm liên tiếp**, không chỉ việc `C` ở điểm cuối có dương hay không. Điều này chặn một đề xuất mà đường đi qua đoạn bị mô hình chấm xấu rồi mới phục hồi. Ngưỡng `path_margin=0,001`, `β_max=0,35`, `path_steps=4` là siêu tham số thực nghiệm.

## 4. Nó được huấn luyện ra sao? Có phải chỉ ghép các module?

Các mạng nền học từ dữ liệu đã ghi: task head bằng behavior cloning; encoder, dynamics, reward, done và critic bằng các loss factual/TD. Bản EMA và target critic cập nhật sau optimizer step hợp lệ. Policy objective không được sửa encoder; critic và model được giữ cố định **đối với gradient của policy objective**.

Closure dùng **cùng điểm `C`** cho ba chỗ liên quan trực tiếp đến hành động được thực thi:

1. Worldview head được tối ưu để tăng `C` của điểm cuối so với `a₀`, kèm phạt lệch quá xa task action.
2. TALP direction được tối ưu theo mức tăng `C` của proposal có dịch ẩn so với proposal không dịch ẩn, với decoder đóng băng trong nhánh direction.
3. Gate chọn tiền tố tăng `C` trên đường hành động thực thi.

Ngoài ra có loss kéo `g_Q` về `g_B` bằng Smooth L1. Vì vậy, phát biểu chính xác là **một đại lượng xếp hạng hành động liên kết mục tiêu đề xuất với luật chọn hành động**, chứ không phải toàn bộ mô hình được huấn luyện chỉ bằng một loss duy nhất. Điểm cũng được tính tại `h` và `h̄` gốc, dù TALP đã dịch ẩn để sinh proposal; nhờ đó direction không thể làm critic thích một hành động chỉ bằng cách đổi trạng thái mà critic nhìn thấy. Nó vẫn có thể khai thác sai số của critic hoặc world model thông qua chính hành động được đề xuất.

Đây là **giả thuyết cơ chế có thể bác bỏ**: nếu dùng cùng điểm cho train và gate thật sự cải thiện quyết định, Closure phải tăng return hoặc giảm can thiệp có hại hơn các nhánh tháo thành phần và baseline tương đương. Chỉ việc gắn thêm EMA, ensemble, world model và gate với nhau không đủ làm bằng chứng novelty.

## 5. Đổi mới nằm ở đâu, và ranh giới với nghiên cứu trước?

**Ứng viên đóng góp của bản triển khai này** là đặt sai khác critic–Bellman ở mức **chênh lệch của một hành động can thiệp so với hành động task tại cùng trạng thái**, dùng cùng điểm đó để học proposal và kiểm tra *tiền tố đường hành động thực thi*, trong khi dịch ẩn chỉ được dùng để sinh proposal. Đây là cách tổ chức một giả thuyết kiểm định, chưa phải tuyên bố rằng tổ hợp hoặc công thức này chưa từng xuất hiện trong tài liệu.

Các thành phần riêng lẻ đều có tiền lệ. [MOBILE (ICML 2023)](https://proceedings.mlr.press/v202/sun23q.html) đã dùng bất nhất Model–Bellman để lượng hóa bất định và phạt tối ưu hóa offline RL. Closure hiện so **hai chênh lệch hành động** từ target critic và backup của **một** world model rồi dùng nó làm gate theo đường; MOBILE đánh giá bất nhất Bellman qua **ensemble mô hình dynamics**. Sự khác nhau về vị trí đặt bất nhất và luật quyết định là đề xuất cần thử nghiệm đối chứng, chưa đủ để tự gọi là một đóng góp phương pháp đã được xác nhận.

[Foster và cộng sự (COLT 2022)](https://proceedings.mlr.press/v178/foster22a.html) chỉ ra các rào cản cơ bản của offline RL khi thiếu giả định đủ mạnh về độ phủ dữ liệu và biểu diễn. Closure không khắc phục rào cản nhận dạng phản thực đó. Các công trình như [MAC (ICLR 2026)](https://proceedings.iclr.cc/paper_files/paper/2026/hash/1056d17e239b7f82fbfe47170cced506-Abstract-Conference.html) cũng đã nghiên cứu giảm tích lũy lỗi mô hình qua nhiều bước. Do đó thêm một loss rollout hoặc thêm một veto đơn lẻ không tự tạo ra novelty.

Muốn có tuyên bố mới vững hơn, cần chứng minh **vì sao điểm can thiệp này phân biệt được thứ hạng hành động đúng hơn khi critic và model có thể cùng thiên lệch**. Điều đó đòi hỏi ablation tách `g_Q`, `g_B`, penalty bất nhất, luật prefix; kiểm định nhiều task, nhiều seed huấn luyện; và phân tích vùng dữ liệu có đủ overlap. Nếu không có các bằng chứng này, tên “Closure” chỉ nên chỉ cơ chế thử nghiệm trong dự án.

## 6. Bằng chứng thực nghiệm hiện có

### Pilot 800 bước: phản ví dụ quan trọng

Ba seed huấn luyện `7/17/27`, mỗi checkpoint đánh giá 20 episode ghép cặp. Ở seed 17, `task=128,55`, `closure mixed=95,40`, chênh `−33,15`; **cả 20 episode đều thua**. Hai seed còn lại gần như không can thiệp, nên mixed và task bằng nhau. Đây là bằng chứng trực tiếp rằng điểm Closure hiện tại **không nhận diện đáng tin mọi can thiệp có hại**, đặc biệt khi mạng còn non. Dữ liệu: `runs_talp_closure_pilot_20260924/report.json`.

### Sau 10.000 bước: tốt hơn task, nhưng lợi ích riêng của Closure còn nhỏ

Ba seed được huấn luyện cùng ngân sách 10.000 bước. Bảng dưới dùng **100 seed môi trường mới 2107–2206** cho mỗi checkpoint; chỉ đánh giá sau khi checkpoint đã cố định. Trung bình và SD là **theo ba seed huấn luyện**, không phải độ bất định chỉ theo episode. Nguồn: `runs_talp_fresh_eval_20260924/summary.json`.

| Phương pháp | Mixed return theo seed 7 / 17 / 27 | Mixed trung bình ± SD seed | Mixed − task | Mixed − no-TALP |
|---|---:|---:|---:|---:|
| Legacy | 121,02 / 155,82 / 150,87 | 142,57 ± 18,83 | +7,79 | +1,87 |
| Transport | 119,49 / 530,12 / 175,21 | 274,94 ± 222,74 | +142,22 | +5,06 |
| Closure | 119,87 / 154,14 / 167,93 | 147,31 ± 24,75 | +14,13 | +0,92 |

Với Closure, `mixed−task` theo seed là `+14,17 / +10,21 / +18,02`; `mixed−no_talp` là `+0,61 / +0,54 / +1,61`. Như vậy proposal và gate có liên quan tới cải thiện so với task, nhưng phần tăng thêm đo được do perturbation TALP rất nhỏ trên bài này. Closure mixed không thua task ở 300 episode đánh giá mới của ba checkpoint đã huấn luyện đầy đủ; điều đó **không** phủ nhận thất bại ở pilot và không phải bảo đảm cho episode hay checkpoint khác.

Closure trừ Transport mixed theo ba seed mới là `+0,38 / −375,98 / −7,28`; Closure **chưa vượt** biến thể Transport mạnh nhất của nghiên cứu này. Trung bình Transport bị kéo mạnh bởi seed 17 và có biến thiên lớn, nên cần xem phân phối episode và seed, không chỉ lấy một con số trung bình. So sánh chi tiết và protocol nằm trong `TALP_FULL_COMPARISON_20260924.md`. Việc chọn `fixed`, `endpoint` hay ngưỡng gate từ return MuJoCo sau khi thấy bảng này sẽ phá ràng buộc pure-offline của nghiên cứu.

### Chẩn đoán cơ chế

Audit rollout **trên hành động thật đã ghi** cho thấy world model seed 17 sau 10.000 bước có RMSE latent khoảng `0,026` ở 1 bước nhưng `986,37` ở 20 bước. Sai số ngắn hạn nhỏ không chứng minh khả năng xếp hạng hành động thay thế đúng. Audit hành động lân cận ở pilot seed 17 cũng chỉ thấy khoảng cách gần nhất của task/mixed là `0,01491/0,01536` trong thang chuẩn hóa; phép đo gần hàng xóm này không chứng minh overlap nhân quả hoặc chất lượng Q. Các kiểm tra nằm trong `talp_rollout_audit.py` và `talp_support_audit.py`.

## 7. Kết luận và phép thử tiếp theo

Closure hiện là **một giả thuyết thống nhất, đã triển khai và có phản ví dụ**, chứ chưa phải phát hiện cho thấy độ chính xác hoặc novelty vượt các phương pháp trước. Điểm có giá trị nghiên cứu là buộc đề xuất và gate trả lời cùng một câu hỏi về **chênh lệch hành động thực thi**. Điểm yếu chính là critic và world model học từ cùng transition factual, nên chúng có thể cùng xếp hạng sai những hành động chưa được quan sát.

Phép thử quyết định tiếp theo phải giữ pure-offline: dựng ước lượng độ hỗ trợ hành động và độ tin cậy **chỉ từ train split**, so các ablation có cùng kiến trúc/ngân sách trên nhiều task và nhiều seed; khóa mọi lựa chọn trước khi chạy MuJoCo. Tiêu chí chính nên là return ghép cặp và biến thiên theo seed huấn luyện; validation loss, agreement và `selected_factual_gap` trong log chỉ là dự đoán nội bộ, không phải nhãn đúng cho hành động phản thực.

Để chạy lại pilot và xem mã nguồn:

```powershell
python code/nghien_cuu_talp_mujoco.py selftest
python code/talp_closure_experiment.py --steps 800 --episodes 20 --seeds 7 17 27 --out logs/runs_talp_closure_pilot_repeat
```

Bản mã dùng cho thí nghiệm 10.000 bước được lưu tại `runs_talp_full_source_20260924/nghien_cuu_talp_mujoco_v2_2.py` (SHA256 `5e7bc6f08c527bde3d6f5a9b15c64470b39df3d67c38e896fb537f87e0e76256`). `closure` là tùy chọn; `legacy` vẫn là mặc định trong CLI.
