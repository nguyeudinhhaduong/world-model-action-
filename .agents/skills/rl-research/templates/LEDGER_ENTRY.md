# Mẫu dòng ledger

Thêm vào cuối bảng trong `talp_mujoco/research/EXPERIMENT_LEDGER.md`:

```
| <#> | <DD/MM> | <chủ đề> | <tập, seed, budget, số episode> | <kết luận một câu kèm số chính> | <REJECTED/OPEN/EXPLORATORY/FACT/INFRA/CONFIRMED> | [<TÊN>](<file>.md) |
```

Quy tắc:
- Một câu kết luận phải có số (Δ, CI hoặc tỷ lệ thắng), không viết "có vẻ tốt".
- REJECTED phải nêu control đã thua hoặc tiêu chí KILL bị chạm.
- Nếu dùng reset block mới, cập nhật Panel registry cùng lúc.
- Bài học mới không lặp lại → thêm vào mục "Bài học rút ra".
