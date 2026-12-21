# Thiết kế nghiên cứu dự kiến

Việc che và khôi phục thực thể có giảm tỷ lệ sửa sai thông tin quan trọng so với BARTpho thông thường mà vẫn duy trì chất lượng chuẩn hóa hay không?

| Mốc | Phương pháp dự kiến |
|---|---|
| M0 | Giữ nguyên đầu vào |
| M1 | Thay từ theo từ điển xây dựng từ tập train |
| M2 | Tinh chỉnh BARTpho trên các cặp gốc và chuẩn |
| M3 | Che các thực thể bằng ký hiệu riêng, chuẩn hóa rồi khôi phục |
| M4 | Như M3, kiểm tra mỗi ký hiệu xuất hiện đúng một lần, không có ký hiệu lạ và đúng thứ tự trước khi khôi phục. Nếu lỗi, trả lại câu gốc và ghi nhận |

Giữ nguyên phân chia ViLexNorm. Chọn cấu hình trên dev, khóa cấu hình trước khi đánh giá trên test. Với M3 và M4 dùng chung mô hình, bộ nhận diện và dữ liệu để tách ảnh hưởng của bước kiểm tra.

- Đo chất lượng chuẩn hóa bằng ERR theo quy trình của ViLexNorm. Báo cáo thêm tỷ lệ sửa nhầm các từ vốn đã đúng.
- Đánh dấu thủ công những chuỗi cần giữ trên mẫu kiểm thử độc lập với bộ nhận diện. Không mặc định dữ liệu gốc có nhãn thực thể. Báo cáo số mẫu và tỷ lệ giữ nguyên chính xác theo từng loại.
- Ghi tỷ lệ trả lại câu gốc để phát hiện trường hợp điểm bảo toàn cao do ít chỉnh sửa. Kiểm tra riêng lỗi thay đổi phủ định hoặc ý nghĩa trên mẫu đọc tay.

## Tài liệu nền

Thanh-Nhi Nguyen, Thanh-Phong Le, Kiet Nguyen: ViLexNorm: A Lexical Normalization Corpus for Vietnamese Social Media Text. EACL 2024: 1421–1437. https://aclanthology.org/2024.eacl-long.85/
