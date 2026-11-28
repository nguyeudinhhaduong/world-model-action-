# TALP-C11 standalone cho Kaggle

Chỉ copy **[talp_c11_kaggle.py](../code/talp_c11_kaggle.py)**. File chứa catalog,
audit/split, preprocessing, networks, train/evaluate, settings, logs và resume.
Không cần `talp10_core.py`, `talp10_protocol.py`, `talp10_pro.py`, probe hoặc
summarizer. Thư viện runtime vẫn là PyTorch/NumPy/h5py/Gymnasium/MuJoCo;
runner không cài lại PyTorch để tránh thay bản CUDA của Kaggle.

## Chạy một cell

1. Bật GPU trong Kaggle; bật Internet nếu cần cài Gymnasium/MuJoCo đúng phiên bản.
2. Attach corpus Minari10: ZIP hoặc đã giải nén, có các file dạng
   `.../mujoco/hopper/medium-v0/data/main_data.hdf5` và `metadata.json`.
   Runner tự tìm dưới `/kaggle/input`, kể cả có thư mục wrapper bên ngoài;
   v6 tự giải nén ZIP vào output cache khi cần.
3. Dán **toàn bộ** file vào một cell mới và chạy. Không thêm command-line flags.
   Trên Kaggle mặc định `profile="full"`; trên Windows/local mặc định smoke.

Không dùng argparse hoặc đọc `sys.argv`; `-f kernel.json` không ảnh hưởng.
Không cần `__file__` khi paste. Mọi setting ở `CFG`/`PROFILES` đầu file;
`main({...})` và biến môi trường JSON `TALP_C11_CFG` là các cách override tùy chọn.
Unknown keys bị từ chối để bắt lỗi gõ sai tên setting.

Nếu nhiều corpus khác nhau cùng dataset id được attach, đặt root cụ thể:

```python
# Sửa trong CFG trước khi chạy toàn bộ file:
"data_root": "/kaggle/input/ten-dataset/minari_mujoco10",
```

Đường dẫn corpus người dùng cung cấp cho notebook hiện tại là
`/kaggle/input/datasets/duong125/mujicoco/minari_mujoco10`.
Sau cell v6 vừa lỗi discovery, trong cùng kernel có thể chạy trực tiếp:

```python
main({
    "data_root": "/kaggle/input/datasets/duong125/mujicoco/minari_mujoco10",
    "out_dir": "/kaggle/working/talp_c11_v6_mujicoco",
})
```

Cell chỉ đổi đường dẫn data/output, giữ các setting học đã cấu hình. Kernel
mới cần chạy toàn bộ file để có `main`; có thể điền hai đường dẫn trong CFG
trước khi chạy nếu muốn dùng một cell.

V6 nhận folder chứa corpus (kể cả wrapper) hoặc đường dẫn ZIP trực tiếp;
`auto_extract_zip=True` là default. ZIP dùng layout Minari chuẩn `mujoco/.../data/`.
Folder đổi tên được nhận theo `dataset_id` trong metadata. Runner chỉ extract
HDF5/metadata được yêu cầu; cache theo archive SHA256. Nếu corpus chưa attach hoặc
thiếu task, xem `data_discovery.json` và thêm đúng corpus bằng `Add Input`.

[Chi tiết lỗi FileNotFoundError và bản sửa v6](../result%20research/TALP11_KAGGLE_DATA_FIX_20261006.md).

## Cấu hình mặc định v6 (giữ settings học của v5 audited)

Audit mới và thay đổi: [setting/paper comparison](../result%20research/TALP11_KAGGLE_AUDIT_20261006.md),
[novelty review](../result%20research/TALP11_NOVELTY_REVIEW_20261006.md).
V5 sửa loss/clipping riêng từng training seed, duration boundary và reserved-panel
overlap; giữ bản v4 để tái lập lịch sử. H5py pin3.15.1 cùng project requirements.

| Setting | Full Kaggle | Pilot | Technical smoke |
|---|---:|---:|---:|
| Datasets | 10 tập | 4 medium | Hopper-medium |
| Training seeds | **501–508 (8 seed)** | 501–503 | 501–502 |
| Offline corpus | tất cả episode, group split train/validation/test | cap128 hoàn chỉnh | cap16 |
| Hidden/depth | 256/3 | 64/2 | 16/1 |
| Batch | 1024 | 128 | 8 |
| BC/world | 150k/60k | 20k/8k | 4/4 |
| Total critic/proposal | 60k/30k | 6k/1.5k | 8/4 |
| Eval episodes/seed/mode | **100** | 6 | 2 |
| Wall-time budget | 11,3 giờ | 1,5 giờ | 0,2 giờ |

Default `critic_variant="duration"`: `Q=mu*L+U`, mu chỉ fit TRAIN;
L là discounted alive duration, với L(tau1)=1 và L(tau0)=0; U là centered reward return. Cả hai dùng
continuation đúng frozen task/head0 và giữ nguyên return gốc. Gamma1 và boundary
tau0 nhất quán với finite horizon. Đây là **candidate exploratory**, được chọn
sau development-validation; không phải method/SOTA đã xác nhận.

Controls có trong cùng file: `plain`, `mc_init`, `potential`, `double_raw`.
`value_mc` là budget slot: với `mc_init` nó là MC warm-start, sau đó FQE `value`;
với các variant khác nó được cộng vào FQE. Mọi target cuối đều task-FQE.
Mu, observation normalizers, reward/return scales và termination prior chỉ TRAIN.

Modes mặc định: task/head0, ensemble BC, random, proposal, direct-Q và paired
world guard. Các mode p10 dùng chung schedule và prefix budget0,1. Actual edits
có thể khác nhau do abstention hoặc episode length; không coi cùng schedule là
matched coverage. Ensemble spread không phải confidence interval của advantage.

## Artifacts và resume

Outputs v6 ở `/kaggle/working/talp_c11_v6`:

- `run.log`, `progress.jsonl`: phase, update, loss và tiến độ.
- `manifest.json`, `talp_c11_source.py`: config/packages/device/code fingerprint/source.
- `data_discovery.json`: inputs, sources, corpus IDs và missing tasks;
  `dataset_cache/`: HDF5/metadata từ ZIP; `startup_error.json`: lỗi discovery.
- `splits/*.json`: nhóm episode, hashes, fitted train-only statistics, env/action bounds.
- `<dataset>.pt`: model, phase/update, optimizer và sampler states khi còn partial.
- `<dataset>.json`: raw training-seed × episode return/length/termination/edit và summary.
- `<dataset>_eval_partial.json`: các chunk rollout đã hoàn thành.
- `PASTE.txt`: bảng ngắn; raw JSON là nguồn để tính lại statistics.

Budget dừng tại update hoặc đầu một evaluation chunk, lưu trạng thái để tiếp tục.
Chạy lại **cùng source/config/data/packages** và output directory sẽ resume hoặc
xác minh rồi skip phần đã hoàn tất. Config, dataset hoặc source mismatch bị từ
chối; dùng output directory mới cho protocol mới. Thay time budget/log cadence
được phép. RNG device CPU/CUDA bị bind riêng để tránh restore generator sai loại.

Qua phiên Kaggle mới, attach outputs trước dưới `/kaggle/input`; `resume_search`
default tìm checkpoint tương thích ở đó. Phải giữ cùng profile/seeds/steps/panel
và thư viện. Snapshot source của experiment v1/v2/v3/v4 được giữ trong logs/audit;
không dùng source version mới để resume signature cũ. V6 dùng output mới mặc
định `/kaggle/working/talp_c11_v6`. `warmstart_dir` chỉ chuyển task/world
và reset critic/proposal, khác với exact partial resume.

`job="evaluate"` cần checkpoint complete tại `<out_dir>/<dataset>.pt` và giữ các
setting model khớp checkpoint; có thể dùng panel development mới. Input checkpoint
SHA được bind trong signature evaluation. Foundation checkpoint chỉ dùng BC modes.
Runner này không có job mở final test; block2.810.000+ vẫn giữ cho protocol riêng.

## Kiểm tra thực tế và giới hạn

Đã chạy thật technical smoke bằng pasted-cell namespace không `__file__`, argv có
`-f` và extra flags, trong thư mục không chứa module TALP khác; sau đó resume từ
script ở process mới. Partial resume tại update105 trên CPU cho parameters và
raw rollouts bitwise giống chạy liên tục. Fingerprint kiểm qua hai hash seeds.
Suite gồm horizon/termination identities, heldout mutation và các regression cũ.

Các nghiên cứu CPU đầy đủ hơn có [báo cáo](TALP_C11_RESEARCH_20261006.md).
Audit v5 chạy70 tests và pasted-cell8 seeds×2 resets×6 modes,96 technical rollout;
raw arrays[8,2] verified. GPU Kaggle/full10/8seeds×100episodes chưa chạy trong session này.
V6 data fix có47 C11 tests pass và96 technical rollout từ ZIP thật; parameters
và raw episode arrays bitwise bằng v5 dưới cùng smoke config.
Default full là kế hoạch
exploratory cho GPU; không tự nâng score smoke thành SOTA hoặc paper rank A.
8 seeds×100 episodes khớp số replica/evaluation của paper reference; mạng, gamma,
data split và training budget vẫn khác. Seeds501–503 đã dùng development; không
gọi full501–508 là tám seed chưa dùng chọn thiết kế. Final test cần protocol riêng.

Chạy local từ root project, không cần CLI settings:

```powershell
python -X utf8 -u talp_mujoco/code/talp_c11_kaggle.py
```

Default Windows dùng fallback WMI process-local để tránh lỗi runtime đã chẩn
đoán ở workspace; không sửa service/library. Nếu muốn pilot, sửa CFG/profile
hoặc dùng JSON environment override trước khi chạy.
