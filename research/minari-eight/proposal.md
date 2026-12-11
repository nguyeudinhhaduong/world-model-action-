# Chọn một policy cho cả episode

Trên Hopper-medium, checkpoint GFP seed 2101 có hai policy. VaBC đạt 63,36 điểm, Actor đạt 59,23 và đổi policy từng bước khi hai critic đồng ý đạt 58,41. Câu hỏi phát triển là liệu trạng thái ban đầu có cho biết khi nào nên giữ Actor suốt episode.

Phép thử rẻ dùng đúng một đặc trưng có trước hành động đầu tiên, vận tốc ngang ban đầu của thân robot. Với qvel[0] > 0 chọn Actor, còn lại chọn VaBC. Đây là giả thuyết thăm dò cố định trước khi ghép vận tốc với return. Chiều đang chuyển động có thể thuận lợi cho actor ít bị ràng buộc bởi behavior. Dấu ngược là đối chứng được báo riêng. Không dùng return để fit ngưỡng, chọn dấu hay chọn checkpoint. Các điều kiện ban đầu MuJoCo rất gần nhau, nên khả năng đặc trưng này ít tín hiệu là đáng kể.

Đơn vị của pilot là episode reset ghép cặp. So sánh với hai policy cố định, tính điểm chuẩn hóa và bootstrap ghép cặp có phân tầng theo vector slot. Ước lượng từ hai bảng rollout cũ là phép tái ghép mô tả. Thời điểm sinh noise trong evaluator vector hóa có thể khác khi chạy policy hỗn hợp. Điều kiện làm lượt rollout mới là hơn cả hai policy ít nhất 2 điểm và cận dưới 95% đồng thời của hai chênh lệch dương. Lượt mới phải chạy policy hỗn hợp thật, trên reset và seed chưa nhìn thấy. Một seed phát triển không quyết định SOTA.

Gọi A là tổng (return Actor trừ VaBC) trên các episode chọn Actor và B là tổng đó trên phần còn lại. Lợi thế của selector so với VaBC bằng A, so với Actor bằng −B. Điều kiện thắng cả hai trên cùng panel là A > 0 và B < 0. Một hỗn hợp độc lập với trạng thái có kỳ vọng là tổ hợp lồi của hai giá trị policy. Lean sẽ kiểm tra mệnh đề trên tổng hữu hạn dùng số nguyên theo một đơn vị điểm cố định. Định lý không giả định critic chính xác và không khẳng định các bất đẳng thức xảy ra trên Minari.

Kế hoạch xác nhận dùng 8 dataset Minari locomotion và 8 training seed 3101–3108, GFP và FQL, 1 triệu bước mỗi model, batch 1024, 100 episode cuối. GFP Table 12 và VRD Table 5 là mốc công bố. Cần tái chạy baseline mạnh nhất với protocol tương thích trước claim SOTA. Đề nghị phản biện độc lập về thiết kế, toán, confound và một phương án thay thế.
