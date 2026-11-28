# <Chủ đề>: <kết luận ngắn> — <DD/MM/YYYY>

**Kết luận (2–3 câu, in đậm phần quyết định).** Trạng thái: GO / KILL / cần thêm dữ liệu. Mức bằng chứng: pilot / confirmed.

Prereg: `research/prereg/<file>.md`. Ledger: dòng #<n>.

## Thiết lập thực sự đã chạy

Code + SHA256, config, dataset, training seed, reset panel, budget, số episode, nơi chạy, thời gian thực đo được. Ghi mọi lệch so với prereg.

## Kết quả chính

| Dataset | task | control… | primary | Δ norm vs task | CI95 theo seed | Seed thắng / N | Edit rate thực | Termination |
|---|---:|---:|---:|---:|---|---:|---:|---:|

CI theo training seed, conditional trên reset panel cố định (ghi rõ nếu dùng crossed bootstrap).

## Control và ablation

So primary với từng control trong prereg; nói rõ control nào chưa vượt.

## Chẩn đoán

Oracle, ranking, Bellman residual, calibration; ghi kích thước mẫu và giới hạn.

## Điểm yếu có bằng chứng

1. …

## Novelty và prior art

| Nguồn (mức đọc) | Đã có | Khác cần chứng minh |
|---|---|---|

## Claim ledger

| Claim | Mức (audited / derived / tested / pilot / confirmed / unsupported) | Bằng chứng |
|---|---|---|

## Bước tiếp theo

Tối đa 3 việc, xếp ưu tiên, mỗi việc có điều kiện dừng.

## Artifacts và tái lập

Đường dẫn logs, source snapshot, lệnh chạy từ `talp_mujoco/`.
