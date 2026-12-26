# Thiết kế nghiên cứu dự kiến

Bảng 4 của bài ViLexNorm khảo sát phát hiện ngôn ngữ thù ghét trên ViHSD. Đồ án dùng ViHOS với hai lớp ở mức bình luận. Các điểm số giữa hai bài toán không so sánh trực tiếp được.

1. Xây dựng từ điển và tinh chỉnh BARTpho trên train của ViLexNorm. Chọn cấu hình trên dev, đo Error Reduction Rate trên test.
2. Tinh chỉnh PhoBERT trên train gốc của ViHOS. Nhãn 1 khi danh sách vị trí có phần tử, nhãn 0 khi rỗng. Chọn ngưỡng trên dev gốc rồi giữ cố định.
3. Với cùng một mô hình, cùng ngưỡng và cùng ID bình luận, so sánh E0 (gốc), E1 (từ điển), E2 (BARTpho), E3 (Transformer chọn cách sửa theo ngữ cảnh). Dùng cùng quy trình tách từ cho PhoBERT sau mỗi cách xử lý. Không dùng nhãn ViHOS làm đầu vào mô hình. Kiểm tra trùng lặp dữ liệu giữa các tập trước khi đánh giá.
4. Đo Macro-F1, tỷ lệ cảnh báo nhầm trong bình luận sạch, tỷ lệ bỏ sót trong bình luận độc hại và thời gian toàn quy trình. Đối chiếu từng cặp E0–E1, E0–E2 và E0–E3, đếm trường hợp sai thành đúng và đúng thành sai. Kiểm tra thủ công một số câu bị đổi nghĩa. Không giả định trước chuẩn hóa sẽ tốt hơn.

## Tài liệu tham khảo

[1] Thanh-Nhi Nguyen, Thanh-Phong Le, Kiet Nguyen: [ViLexNorm: A Lexical Normalization Corpus for Vietnamese Social Media Text](https://aclanthology.org/2024.eacl-long.85/). EACL 2024: 1421–1437.

[2] Phu Gia Hoang, Canh Duc Luu, Khanh Quoc Tran, Kiet Van Nguyen, Ngan Luu-Thuy Nguyen: [ViHOS: Hate Speech Spans Detection for Vietnamese](https://aclanthology.org/2023.eacl-main.47/). EACL 2023: 652–669.
