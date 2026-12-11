# Tái lập nghiên cứu Minari trên Kaggle

Studio Lab dùng Git để giữ mã và protocol, dùng máy cá nhân để gửi job, và dùng Kaggle để train. Mỗi job có một dataset, một training seed và một thuật toán. Máy mới cần Git, Python 3.11 trở lên và tài khoản Kaggle của người chạy. Các lệnh Minari `smoke` và `train` chỉ yêu cầu `NvidiaRtxPro6000`. Trước khi tải dữ liệu hay cài thư viện, runner kiểm tên GPU bằng `nvidia-smi`. Trainer kiểm lại tên thiết bị JAX trước khi cập nhật trọng số. Tài khoản và notebook Minari cần được Kaggle cấp RTX PRO 6000. Lượt đã xác minh cho cuộc thi Generalist Gaming Agent dùng notebook riêng. [Hướng dẫn RTX PRO 6000](../../kaggle/gga-rtx-pro6000/README.md)

## Từ máy mới

```sh
git clone https://github.com/nguyeudinhhaduong/world-model-action-.git
cd world-model-action-/research/minari-eight
python -m venv .venv
```

Trên PowerShell, chạy `.\.venv\Scripts\Activate.ps1`. Trên Linux hoặc macOS, chạy `. .venv/bin/activate`. Sau đó dùng cùng các lệnh sau.

```sh
python -m pip install kaggle==2.2.5 kagglesdk==0.1.38
kaggle auth login
python kaggle_job.py audit
```

Job CPU đóng gói cả 100 cặp return và tắt Internet. Lệnh gửi in ra `OWNER/SLUG/VERSION`. Dùng mã đó để xem trạng thái và lấy file kết quả bằng Kaggle CLI. Để tự kiểm tra 100 vận tốc bằng simulator, dùng Python 3.12 và lệnh bên dưới trong cùng thư mục.

```sh
kaggle kernels status OWNER/SLUG/VERSION
kaggle kernels output OWNER/SLUG/VERSION -p result
python -m pip install numpy==1.26.4 gymnasium==1.2.3 mujoco==3.2.3
python audit.py --check-gym
```

## Kết quả phát triển trên Hopper-medium

Checkpoint GFP seed 2101 đã train 1.000.000 bước. Bảng sau tái tính từ return thô của 100 episode ghép cặp. Gate chỉ dùng dấu vận tốc ngang ở trạng thái ban đầu rồi chọn một policy cho cả episode. Dấu và ngưỡng được ghi trước khi ghép đặc trưng với return. Hai giá trị ứng viên bên dưới là phép tái ghép log. [Đề xuất](proposal.md) · [Dữ liệu gốc](hopper-2101.json) · [Kết quả tái tính](replay.json)

| Policy hoặc quy tắc | Điểm chuẩn hóa |
|---|---:|
| Actor suốt episode | 59,23 |
| VaBC suốt episode | 63,36 |
| Đổi theo đồng thuận hai critic mỗi bước | 58,41 |
| Chọn Actor nếu vận tốc ban đầu dương | 61,03 |
| Đối chứng đảo dấu | 61,56 |

Gate chọn Actor ở 51/100 reset, hơn Actor 1,80 điểm và kém VaBC 2,33 điểm. Cận dưới bootstrap một phía đã hiệu chỉnh cho hai so sánh lần lượt là −2,03 và −5,28. Ngưỡng đã định là hơn cả hai policy ít nhất 2 điểm với cả hai cận dưới dương. Kết quả dừng gate vận tốc ở vòng phát triển. Các cận này dùng episode trong cùng một training seed và có thể nhạy với phụ thuộc trong vector slot. Job Kaggle CPU `huudung12/minari8-audit-79ffc199/1` đã hoàn tất. JSON kết quả khớp lần tái tính độc lập sau khi đối chiếu 100 trạng thái với Gymnasium. [Kết quả lấy từ Kaggle](audit.json)

## Kiểm tra toán bằng Lean

Cài `elan`, rồi chạy tại thư mục chứa `lean-toolchain`. Lệnh đầu tải đúng toolchain, lệnh thứ hai kiểm toàn bộ tệp. [Cài Lean](https://lean-lang.org/install/manual/)

```sh
elan toolchain install leanprover/lean4:v4.8.0
lean Selector.lean
```

Với từng cặp return cùng một đơn vị nguyên, gọi A là tổng Actor trừ VaBC trên các episode gate chọn Actor và B là tổng đó trên các episode còn lại. Lean kiểm tra chênh lệch tổng so với VaBC bằng A, chênh lệch so với Actor bằng −B, và thắng cả hai tương đương A > 0 và B < 0. Một phép trộn chọn policy độc lập với trạng thái, có trọng số hữu tỉ, bị chặn trên bởi policy cố định tốt hơn. File in các axiom phụ thuộc để kiểm tra. Điểm thực nghiệm bên trên được tính trực tiếp trên return dấu phẩy động. [Chứng minh](Selector.lean)

## Full training 8 dataset × 8 seed

Sau phản biện hai lượt, phép thử tiếp theo được chốt là cố định mỗi trạng thái ban đầu và lặp lại với bốn policy RNG độc lập. Dùng hai lần lặp để chọn policy, hai lần kia để chấm. Điểm trung bình trên phần chấm ước lượng hiệu năng của quy tắc có hai mẫu để chọn. Oracle biết giá trị kỳ vọng thật ở từng trạng thái có thể đạt cao hơn. Định lý `gate_le_oracle` kiểm tra quan hệ thứ tự này khi các giá trị kỳ vọng đã cho cùng đơn vị nguyên. Một critic chỉ chấm hành động đầu dưới một continuation policy khác cũng chưa cung cấp giá trị cam kết với Actor hoặc VaBC cho cả episode.

Panel gồm Hopper, Walker2d và HalfCheetah ở mức medium và simple, thêm Hopper và Walker2d ở mức expert. Seed 3101–3108 dành cho xác nhận. Có **64 cặp dataset–seed** cho mỗi thuật toán, **128 lượt train** khi chạy GFP và FQL. Mỗi lượt dùng toàn bộ dữ liệu, 1 triệu bước, batch 1024, 100 episode đánh giá cuối. Từng dataset có hash SHA-256 của HDF5, metadata và revision cố định. [Protocol và điểm paper theo từng tập](protocol.json)

```sh
python kaggle_job.py list
python kaggle_job.py panel
python kaggle_job.py smoke --slot 0
python kaggle_job.py train --slot 0 --emit job.py
```

`list` in ánh xạ slot 0–127. `smoke` gửi lượt kiểm tra 8 bước trên GPU, dừng ở bước 4 rồi đọc lại trạng thái optimizer và RNG. `--emit` xuất nội dung script để kiểm tra trước. Để train một cấu hình, dùng lệnh bên dưới với số slot tương ứng. Khi Kaggle trả `complete`, tải output và xem `run/paper_seed.json`. Trường `status` phải là `complete`, `step` phải là `1000000` và `provenance.check_only` phải là `false` mới tính là một seed hoàn tất.

`panel` dùng Kaggle CPU có Internet để đọc đủ 8 tệp HDF5, 8 metadata và kiểm các lệnh native cho 128 cấu hình. Output `panel-preflight.json` ghi hash và lệnh theo từng seed. Để resume một lượt PRO 6000, dùng đúng commit Git đã gửi lượt đó vì hash toàn bộ protocol nằm trong checkpoint. Các checkpoint từ T4 thuộc cấu hình cũ.

Trong một lượt Minari, metadata do Kaggle trả về ghi `NvidiaRtxPro6000` trong khi `nvidia-smi` ghi hai Tesla T4. Lượt đó thoát trước bước cài đặt. Dòng `Verified Kaggle GPU` trong log xác nhận phần cứng được cấp, còn trường `provenance.gpu` trong `run/paper_seed.json` xác nhận thiết bị JAX của lượt train hoàn tất.

Ngày 11/12/2026, lần kiểm trên Kaggle phát hiện hai ký tự bị đảo trong hash metadata Walker2d-medium. Sau khi đối chiếu với Git blob ở revision nguồn, chạy lại `panel` đã khớp cả 16 hash và đủ 128 lệnh. Smoke Hopper-medium GFP seed 3101 trên Tesla T4 hoàn tất ở bước 8, artifact ghi `from_step=4` và có hai episode cho mỗi policy Actor và Flow. Notebook full training dùng cùng entrypoint với ngân sách trong protocol. [Metadata nguồn của Walker2d-medium](https://huggingface.co/datasets/farama-minari/mujoco/blob/8e62dc7f7fcb4a19f8f869c65402d4bb60049117/walker2d/medium-v0/data/metadata.json)

```sh
python kaggle_job.py train --slot 0
kaggle kernels output OWNER/SLUG/VERSION -p result
```

Trainer ghi checkpoint mỗi 20.000 bước. Nếu output có `status=partial`, gắn output job trước và tiếp tục đúng slot. Dùng đúng notebook nguồn vừa chạy, giữ nguyên phiên bản nguồn trong khi resume. Trainer kiểm tra dataset, seed, GPU, phiên bản thư viện, hash source và protocol trước khi phục hồi. Nếu Kaggle kết thúc bất ngờ trước khi phát hành output, chỉ checkpoint đã tải hoặc đã nằm trong output của phiên hoàn thành mới dùng tiếp được.

```sh
python kaggle_job.py train --slot 0 --resume-source OWNER/SLUG
```

Khi một lượt ở `queued` đủ 10 phút, xem **Active Events** của đúng notebook, hủy đúng phiên, đợi Kaggle xác nhận rồi gửi lại cùng slot. Dùng mã của phiên mới để theo dõi. Runner in tên riêng cho mỗi lần gửi.

## So sánh với paper

Đối chiếu GFP Table 12 và VRD Table 5 theo đúng dataset. Trên panel này, lấy trung bình các task trong mỗi họ rồi trung bình đều ba họ cho GFP Actor 104,38 và VRD-Q 108,48. Đây là số tổng hợp từ paper. Điểm 61,03 trên Hopper thuộc một seed phát triển riêng. [GFP Table 12](https://arxiv.org/html/2512.03973v2) · [VRD Table 5](https://arxiv.org/html/2610.29075v2)

Điều kiện so SOTA là tái chạy baseline mạnh tương ứng, khóa cùng preprocessing, ngân sách tuning, số bước, checkpoint và cách chuẩn hóa. Báo chênh lệch từng dataset ghép theo training seed và khoảng bất định trên training seed. Việc nhiều episode trên cùng checkpoint chỉ giúp ước lượng điểm của checkpoint đó. Runner hiện hỗ trợ GFP và FQL. Phải xác minh recipe VRD tương ứng trước khi dùng mốc paper để phát biểu vượt SOTA. [GFP upstream ở commit đã khóa](https://github.com/Simple-Robotics/guided-flow-policy/tree/1abbd5f0e287caf9bda70e7bc655d0a499ac8401) · [VRD upstream](https://github.com/Jack10843/VRD-master)
