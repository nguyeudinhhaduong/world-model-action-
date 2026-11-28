# Novelty và toán RL

## Đọc prior art theo cơ chế

Tra paper gốc, proceedings, official code; kiểm đúng title/authors/version/date
trên landing page. Search snippet có thể gán sai arXiv ID. Ghi ngày tìm và mức
đã đọc (`abstract`, `method`, `full`). Mỗi ứng viên cần bảng:

| Claim định làm | Paper gần nhất + link | Cơ chế/phương trình trùng | Khác biệt đo được | Control cần chạy |
|---|---|---|---|---|

Tìm theo phương trình và objective, không chỉ tên method. Với action repair,
kiểm relative pessimism, frozen BC reranking, model-based value expansion,
Bellman inconsistency, advantage/ranking learning và safe policy improvement.
Các điểm vào TALP đã đọc ngày 05–06/10/2026, **cần kiểm lại khi dùng**:

- [ARMOR](https://arxiv.org/abs/2211.04538): relative pessimism so baseline.
- [MVE](https://arxiv.org/abs/1803.00101) và
  [STEVE](https://arxiv.org/abs/1807.01675): rollout expansion và multi-horizon.
- [MOBILE](https://proceedings.mlr.press/v202/sun23q.html): model-Bellman inconsistency.
- [RankQ](https://arxiv.org/abs/2605.11151): TD cộng action ranking loss.
- [Decoupling Policy Extraction](https://arxiv.org/abs/2608.20909): frozen BC
  proposal và critic reranking. Inference reranking không phải claim mới tự thân.

Không chép performance literature vào cùng bảng chạy lại nếu data, budget,
version môi trường, split hoặc evaluation objective khác.

## Audit phương trình trước code

Viết rõ Q của policy nào: behavior, frozen BC, improved policy hoặc optimal.
Một edit rồi BC và nhiều edit lặp lại có continuation khác nhau. Kiểm reward
units, scaler train-only, termination odds correction, action bounds/support,
gamma, finite horizon và target-network lag. Với gamma=1 finite horizon, Q/V
ở tau=0 phải bằng 0; không dùng định lý contraction gamma<1 nguyên xi.

Distinguish termination và time-limit truncation theo objective. Không bootstrap
sang episode mới; early truncation cần target đã định nghĩa, không tự đoán.
Behavior MC return không phải BC-policy FQE chỉ vì cả hai dùng dữ liệu offline.
Potential shaping, dueling/advantage decomposition và random ensembles đều có
prior art; cải tiến conditioning là control trước khi nâng thành novelty.

Một chứng minh cần assumptions và statement cụ thể. Telescoping trong learned
model là identity, chưa phải bound trên true environment. Muốn bound ranking
phải nối model/critic error tại counterfactual states với support và xác suất;
các critic cùng sai vẫn có thể đồng thuận hoàn toàn.

## Paper readiness

Chọn câu hỏi trung tâm có khả năng bác bỏ, một cơ chế và các ablation quyết định.
Hướng method cần baseline mạnh, nhiều task/seed độc lập, gain vượt simple/random
controls và chi phí rõ. Hướng analysis cần hiện tượng tái lập, lý giải có dự đoán
mới và thí nghiệm phân biệt. Audit-only không biến thành algorithm novelty.
Tra venue cụ thể và hệ thống rank mà người dùng dùng; nếu chưa rõ, giữ đánh giá
chất lượng khoa học riêng với rank. Không coi CORE A và journal Q1 là cùng hệ.
