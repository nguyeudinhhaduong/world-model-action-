# Ý tưởng: vừa hiểu thế giới, vừa ra quyết định song song

## Ý chính của tôi

Tôi muốn xây dựng một hệ thống có thể vừa hành động để làm xong việc, vừa liên tục hiểu xem thế giới xung quanh đang vận hành như thế nào.

Hai việc này diễn ra song song và trao đổi với nhau. Một bên tập trung vào câu hỏi: “Bây giờ nên làm gì để đạt mục tiêu?”. Bên còn lại tập trung vào: “Chuyện gì đang xảy ra, và nếu làm như vậy thì tiếp theo có thể xảy ra chuyện gì?”.

Hệ thống không cần đợi hiểu hết mọi thứ mới hành động. Nhưng nó cũng không chỉ lặp lại cách làm quen thuộc mà bỏ qua những thay đổi của hoàn cảnh.

## Hình dung bằng chuyện lái xe

Khi lái xe trên con đường quen thuộc, tôi có thể giữ làn, giữ tốc độ và đi về phía đích mà không phải nghĩ lại từng động tác. Đó là phần quyết định theo kinh nghiệm và nhiệm vụ trước mắt.

Trong lúc ấy, tôi vẫn quan sát: đường có trơn không, xe phía trước có đang giảm tốc không, người đi bộ bên đường có định băng qua không. Tôi hình dung điều gì có thể xảy ra nếu tiếp tục chạy như hiện tại hoặc nếu giảm tốc. Đó là phần xây dựng và sử dụng mô hình thế giới.

Hai việc cùng phục vụ một lần lái xe. Nếu mọi thứ vẫn bình thường, tôi tiếp tục cách lái đang dùng. Nếu nhìn thấy một quả bóng lăn ra đường, phần hiểu tình huống có thể đặt ra khả năng rằng một đứa trẻ sẽ chạy theo. Thông tin đó khiến tôi xem lại quyết định giữ tốc độ.

Ví dụ này chỉ để hình dung kiến trúc, không phải khẳng định hệ thống hiện tại đã có khả năng lái xe an toàn.

## Hai nhánh có vai trò khác nhau

### Nhánh quyết định: tập trung làm việc

Nhánh này biết mục tiêu đang cần đạt và đưa ra hành động phù hợp với những gì đã học. Nó giúp hệ thống phản ứng kịp thời, nhất là trong các tình huống quen thuộc.

Ví dụ, robot đang mang một cốc nước đến bàn. Nhánh quyết định chọn hướng đi, cách cầm cốc và tốc độ di chuyển để hoàn thành việc đó.

### Nhánh mô hình thế giới: hiểu tình huống và nghĩ đến hệ quả

Nhánh này theo dõi môi trường, hành động đã thực hiện và kết quả thực tế. Nó hình thành cách hiểu về những mối liên hệ: đẩy vật thì vật có thể di chuyển, nghiêng cốc thì nước có thể đổ, đi nhanh trên nền trơn thì có thể mất thăng bằng.

Nó không chỉ nói “hành động này được điểm cao hơn”. Nó cần cố gắng trả lời: “Nếu làm vậy, điều gì sẽ thay đổi, vì sao, và phần nào mình chưa biết chắc?”.

Với robot mang cốc nước, nhánh này có thể dự đoán rằng đường ngắn nhất đang có vật cản, hoặc động tác đổi hướng quá nhanh có thể làm đổ nước. Từ đó, nó đưa ra cảnh báo hoặc gợi ý một cách làm khác.

## Song song nhưng không tách rời

Cả hai nhánh cùng nhận thông tin về tình huống hiện tại. Nhánh quyết định đưa ra phương án hành động; nhánh thế giới vừa cập nhật hiểu biết, vừa xem xét hệ quả của phương án đó và các lựa chọn khác.

```text
                    Quan sát tình huống
                           |
              +------------+------------+
              |                         |
       Nhánh quyết định         Nhánh mô hình thế giới
       “Nên làm gì?”            “Làm vậy sẽ ra sao?”
              |                         |
              +------ Trao đổi ---------+
                           |
                   Chọn hành động thực
                           |
                   Quan sát kết quả
                           |
               Cập nhật lại cả hai nhánh
```

“Song song” ở đây trước hết là hai chức năng cùng tồn tại trong vòng hành động và học hỏi. Không nhất thiết có nghĩa là chúng luôn chạy đúng cùng một thời điểm trên hai bộ xử lý khác nhau.

## Khi hai nhánh không đồng ý

Tôi không muốn mặc định rằng nhánh mô hình thế giới luôn đúng và có quyền sửa mọi quyết định. Nó cũng có thể dự đoán sai, nhất là khi gặp hoàn cảnh chưa từng thấy.

Nếu nhánh quyết định muốn đi thẳng nhưng nhánh thế giới cho rằng phía trước có thể có vật cản, hệ thống cần xem xét căn cứ của sự khác biệt đó. Có thể chọn đi chậm lại, đổi hướng hoặc quan sát thêm trước khi quyết định.

Điều quan trọng là điều chỉnh theo tình huống, không phải lúc nào cũng trộn hai phương án theo một tỷ lệ cố định. Hai hành động riêng lẻ có vẻ hợp lý cũng không có nghĩa lấy trung bình của chúng sẽ tạo ra hành động hợp lý.

## Hiểu thế giới phải bám vào điều thực sự xảy ra

Tôi muốn giữ một nguyên tắc: hệ thống không được thay đổi cách hiểu thực tế chỉ để làm cho quyết định mình muốn chọn trông có vẻ đúng.

Ví dụ, robot muốn đi nhanh không có nghĩa là nó được tự coi nền nhà đang trơn thành nền khô. Nó có thể thử nghĩ đến nhiều phương án, nhưng những điều đã quan sát được vẫn phải là căn cứ để đánh giá các phương án ấy.

Sau khi hành động, hệ thống so sánh dự đoán với kết quả thật. Nếu cốc vẫn bị đổ dù trước đó nó nghĩ là không, phần hiểu thế giới cần được sửa lại. Phần quyết định cũng cần học rằng cách di chuyển vừa rồi chưa phù hợp.

Mục tiêu không phải là hai nhánh luôn đồng ý. Mục tiêu là chúng giúp nhau phát hiện sai lầm và dần hành động phù hợp hơn với thực tế.

## Điều tôi muốn kiểm chứng

Tôi muốn biết liệu hệ thống có thực sự làm việc tốt hơn khi có hai nhánh này hay không: gặp thay đổi thì thích nghi tốt hơn, nhận ra hệ quả trước khi hành động tốt hơn, và bớt lặp lại những quyết định sai.

Muốn kiểm chứng, cần so sánh với cùng một hệ thống chỉ dùng nhánh quyết định. Nếu thêm mô hình thế giới mà kết quả không tốt hơn, phải xem lại nó đang hiểu sai điều gì hoặc can thiệp sai lúc nào. Không thể coi việc có thêm một nhánh là thành công sẵn.

## Phân biệt ý tưởng với bản code hiện tại

Đây là hướng kiến trúc tôi muốn theo đuổi. Bản code hiện tại mới thử nghiệm một phần: có biểu diễn chung, dự đoán một số kết quả của môi trường, nhánh hành động và cơ chế điều chỉnh quyết định.

Nhánh mang tên `worldview` trong code hiện vẫn chủ yếu đề xuất hành động dựa vào mạng ước lượng giá trị. Chỉ có tên đó chưa có nghĩa là nó đã hiểu thế giới hoặc dự đoán được đầy đủ một chuỗi hệ quả. Các cơ chế như TALP hay cách chọn tỷ lệ can thiệp là những cách thử hiện thực hóa ý tưởng, không phải bản thân ý tưởng cốt lõi.

## Tóm lại

Tôi muốn một hệ thống **vừa biết làm việc, vừa hiểu hoàn cảnh mình đang làm việc trong đó**. Phần quyết định giúp nó hành động kịp thời; phần mô hình thế giới giúp nó nhìn trước hệ quả và xem lại lựa chọn khi cần. Hai phần hoạt động song song, trao đổi với nhau và cùng học từ kết quả thực tế.
