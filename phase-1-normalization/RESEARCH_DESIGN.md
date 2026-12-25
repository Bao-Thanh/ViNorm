# Thiết kế đánh giá Phase 1

Giữ nguyên ba tập ViLexNorm. Chỉ học từ train, chọn cấu hình bằng dev, nạp lại checkpoint tốt nhất rồi đo trên test khi có --test.

- E0 giữ nguyên đầu vào.
- E1 dùng SequenceMatcher căn chỉnh theo token viết thường. Cặp thay thế một từ thành một hay nhiều từ phải xuất hiện ít nhất hai lần. Các trường hợp không thể căn chỉnh đơn giản bị bỏ qua. Nếu hai cách thay phổ biến nhất có số lần bằng nhau, E1 giữ nguyên từ gốc. Chọn ngưỡng tần suất có điều kiện từ 0,4 đến 0,9 dựa trên số phép sửa còn lại trên dev.
- E2 dùng BARTpho-syllable-base. Chọn epoch có loss trung bình mỗi token trên dev thấp nhất.
- E3 là thí nghiệm bổ sung. Transformer encoder hai lớp, bốn đầu chú ý, kích thước 64, học từ đầu. Nhiệm vụ là chọn giữ nguyên hoặc thay bằng một trong ba ứng viên từ train. Mỗi cửa sổ tối đa 128 token. Chọn epoch theo số phép sửa còn lại trên dev. Ghi riêng E3 và E2 khi phân tích kết quả.

## Cách đọc metrics.json

Tách chuỗi bằng khoảng trắng, giữ nguyên hoa thường và dấu câu. Tính khoảng cách Levenshtein giữa từng câu và câu tham chiếu, rồi cộng trên cả tập. Gọi tổng trước và sau chuẩn hóa là B và A. Khi B khác 0, edit_reduction_pct bằng 100 × (B − A) / B. Khi B bằng 0, trường này là null. exact_match_pct là tỷ lệ phần trăm câu có dãy token trùng hoàn toàn với tham chiếu.

Đây là cách đo nội bộ dựa trên khoảng cách chỉnh sửa. Không đối chiếu trực tiếp với ERR công bố khi chưa xác minh cùng quy trình tách từ và chấm điểm. Chỉ số Phase 1 không kết luận về hiệu quả phân loại độc hại ở Phase 2.

[Thiết kế chung và tài liệu tham khảo](../RESEARCH_DESIGN.md)
