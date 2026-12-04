# CAR-RL (*Counterfactual Action Ranking in Offline RL*)

Dự án nghiên cứu cách **dùng mô hình thế giới để quyết định khi nào nên thay hành động của policy tham chiếu** trong Offline Continuous Control (Minari / MuJoCo), và đặc biệt là **chẩn đoán nguồn gốc sai lệch xếp hạng phản thực** giữa dự đoán mô hình thế giới một bước và critic ước lượng giá trị phần đuôi. Nhánh lịch sử **Parallel World RL** từng thử nghiệm học song song policy và mô hình thế giới trên BabyAI KeyCorridor; nhánh **TALP-C11** học từ dữ liệu offline Minari và đánh giá trên MuJoCo.

**Kết quả chính.** Trên Hopper-medium, proposal cải thiện **+315,7 raw return** so với behavior cloning (BC) head0 ở cả 8 training seed. Thêm world-model guard chưa cho thấy lợi ích so với proposal trên tập này và làm giảm return trên Hopper-expert và Walker2d-medium. Pilot hiệu chỉnh factual TD dừng theo tiêu chí đã định trước (**NO-GO cho full**). [Báo cáo nghiên cứu và tiềm năng](docs/research-report.md)

## Kiến trúc TALP-C11 / CAR-RL

```mermaid
flowchart TD
    D["Episode offline từ Minari"] --> S["Chia theo nhóm episode<br/>Fit chuẩn hóa chỉ trên train"]
    S --> B["BC head0 đóng băng<br/>Policy tham chiếu"]
    S --> W["Ensemble mô hình thế giới<br/>Trạng thái kế tiếp, reward, termination"]
    S --> Q["Critic FQE có horizon<br/>Q = μL + U trong cấu hình duration"]
    B --> Q
    B --> P["Proposal điều chỉnh action BC"]
    W --> P
    Q --> P
    P --> C["Candidate bank<br/>BC, nội suy tới proposal, nhiễu"]
    B --> C
    C --> G["Guard chấm chênh điểm so với BC<br/>theo từng world member"]
    W --> G
    Q --> G
    G --> E["Chọn action trong ngân sách edit<br/>Quay về BC khi không được duyệt"]
    B --> E
    E --> M["MuJoCo ghi return, termination<br/>và số edit thực tế"]
```

Critic ước lượng giá trị khi đi tiếp bằng BC head0. Guard dùng reward và termination dự đoán sau một bước, cộng giá trị phần còn lại từ critic. Các mode `task`, `bc_ensemble`, `proposal_p10`, `planq_p10`, `random_p10` và `guard_p10` dùng chung panel reset khi đánh giá. Nhóm `p10` có ngân sách sửa tối đa 10% ở mỗi tiền tố trajectory, nên tỷ lệ sửa thực tế có thể thấp hơn. [Mã TALP-C11 v6](src/car_rl/talp_c11_kaggle.py)

## Cấu trúc thư mục

| Thư mục / Tệp | Nội dung |
|---|---|
| `src/car_rl/` | Mã nguồn chính (`talp_c11_kaggle.py`, `talp_c11_calibration_pilot.py`, `probe_talp_c11.py`, công cụ phân tích và `legacy_talp10/`) |
| `tests/` | Bộ unit test kiểm chứng regression và diagnostic (`test_*.py`, `conftest.py`) |
| `kaggle/` | Entrypoint và hướng dẫn chạy trên Kaggle ([kaggle/README.md](kaggle/README.md)) |
| `docs/` | Báo cáo tổng hợp ([research-report.md](docs/research-report.md)), lịch sử ([TALP_HISTORY.md](docs/TALP_HISTORY.md)), `figures/` và `research/` (sổ thí nghiệm, prereg, báo cáo chi tiết) |
| `experiments/` | Kết quả chạy `runs/`, báo cáo audit `audits/` và `logs/` lưu trữ |
| `archive/` | Lưu trữ nhánh cũ `legacy_parallel_world_rl/` và `talp_mujoco_archives/` |
| `.agents/` & `.claude/` | Quy tắc tác tử (`AGENTS.md`, `CLAUDE.md`) và các skill nghiên cứu / git workflow |

## Đã làm được gì

| Mốc | Kết quả và bằng chứng |
|---|---|
| Parallel World RL | Pipeline BC và dự báo offline, A2C online, đối chứng coupling và SDO. Audit một training seed trên KeyCorridor cho tín hiệu ban đầu. [Mã lưu trữ](archive/legacy_parallel_world_rl/runs/kaggle_v2_smoke/package/parallel_world_rl.py) · [Audit](archive/legacy_parallel_world_rl/runs/kaggle_v2_smoke/package/ICML_LOG_AUDIT_AND_V2.md) |
| TALP-10 PRO | Sửa leakage preprocessing, bổ sung group split, FQE và đánh giá theo training seed. Thử residual transport và paired Bellman defect, ghi lại các đối chứng khiến penalty hiện tại bị bác bỏ. [Sổ thí nghiệm](docs/research/EXPERIMENT_LEDGER.md) |
| TALP-C11 v6 | Runner Kaggle một file có discovery folder/ZIP, checkpoint và resume. Bản chạy GPU đã kiểm chứng gồm 5 dataset × 8 training seed × 100 reset × 6 mode, tổng cộng **24.000 rollout development**. [Audit dữ liệu gốc](docs/research/TALP_C11_KAGGLE_NOVELTY_20261103.md) |
| Pilot hiệu chỉnh factual TD | 2 dataset × 8 checkpoint seed × 20 reset × 7 mode, tổng cộng **2.240 rollout**. Gate không đạt tiêu chí đi tiếp lên full vì hiệu quả so với các policy BC chưa ổn định. [Báo cáo pilot](docs/research/TALP_C11_CALIBRATION_RESULTS_20261103.md) |

![So sánh paired raw return của C11 guard và gate hiệu chỉnh, cùng khoảng bootstrap 95% theo training seed](docs/figures/c11-paired-returns.png)

## Tiềm năng nghiên cứu (CAR-RL)

Hướng rõ nhất là **đo vì sao selector xếp sai thứ hạng action thay thế**. Tại cùng một trạng thái MuJoCo, có thể khóa candidate bank và so ba phép đo gồm world model + critic, simulator một bước + cùng critic, và rollout thật đến hết horizon. Phép đo này tách sai số advantage thành phần dự báo một bước và phần giá trị còn lại:

$$\Delta Q_{\text{model}} - \Delta Q_{\text{oracle}} = (\Delta Q_{\text{model}} - \Delta Q_{\text{realTail}}) + (\Delta Q_{\text{realTail}} - \Delta Q_{\text{oracle}})$$

Cần đối chiếu với proposal trực tiếp, direct-Q và random matched-coverage chọn từ cùng candidate bank ở cùng mức can thiệp. [Giả thuyết, đối chứng và tiêu chí đi tiếp](docs/research-report.md#tiềm-năng-nghiên-cứu)

## Chạy và kiểm tra

### Kaggle

Tạo Python Notebook, bật Internet, rồi chạy smoke Hopper-medium bằng CPU. Hướng dẫn có cell tải mã, gắn hoặc tải corpus Minari, chạy pilot/full trên GPU và resume. [Hướng dẫn Kaggle](kaggle/README.md) · [Script khởi chạy](kaggle/run_talp_c11.py)

### Tính lại thống kê từ dữ liệu đã lưu

Từ thư mục gốc, cài NumPy và chạy script phân tích:

```powershell
python -m pip install numpy
python -X utf8 experiments/runs/kaggle_run_c11_20261103/analyze_raw.py
```

### Smoke TALP-C11 trên CPU

Với PyTorch đã cài, tải Hopper-medium từ Minari vào thư mục dữ liệu của dự án, rồi chạy một lượt smoke:

```powershell
python -m pip install -r requirements.txt 'minari[hf]==0.5.3'
$env:MINARI_DATASETS_PATH = Join-Path (Get-Location) 'data_minari'
minari download mujoco/hopper/medium-v0
$env:TALP_C11_CFG = @{ profile='smoke'; device='cpu'; data_root=$env:MINARI_DATASETS_PATH } | ConvertTo-Json -Compress
python -X utf8 -u src/car_rl/talp_c11_kaggle.py
```

Đánh giá trên Kaggle cần gắn corpus theo [runbook C11](docs/research/TALP_C11_KAGGLE_RUNBOOK_20261006.md). Git lưu mã, tài liệu, cấu hình, split manifest và JSON rollout đã chọn. Corpus, checkpoint, ZIP và các lần chạy đầy đủ nằm ở nguồn dữ liệu hoặc bản lưu cục bộ. Một số tài liệu lịch sử tham chiếu các tệp cục bộ đó. [Minari](https://minari.farama.org/)

## Tài liệu

| Tài liệu | Nội dung |
|---|---|
| [Hướng dẫn Agent (AGENTS.md)](AGENTS.md) | Kiến trúc CAR-RL, quy tắc bất biến khoa học, quy trình Git/PR và lệnh kiểm chứng |
| [Báo cáo nghiên cứu](docs/research-report.md) | Kết quả, chẩn đoán, prior art và phép thử tiếp theo |
| [Lịch sử TALP-MuJoCo](docs/TALP_HISTORY.md) | Mã, runbook và phiên bản lịch sử |
| [Sổ thí nghiệm](docs/research/EXPERIMENT_LEDGER.md) | Các vòng thử, kết quả âm và registry của reset panel |
| [Parallel World RL](archive/talp_mujoco_archives/README_parallel_world_rl_legacy_20261005.md) | Dữ liệu KeyCorridor, lệnh chạy và protocol ablation |
