# Báo cáo cục bộ

Mỗi lần chạy src/test.py in đường dẫn đến một thư mục mới trong `results/raw/<split>/<thời điểm>/`. Khi giới hạn số câu, chỉ chạy một số nhánh hoặc có lỗi, tên split có thêm hậu tố `_partial`.

- **report.html** mở bằng trình duyệt, không cần server. Chọn nhánh rồi lọc theo ID, từ khóa, sai thành đúng, đúng thành sai, cảnh báo nhầm, bỏ sót hoặc văn bản thay đổi.
- **metrics.json** lưu cấu hình, ngưỡng, lịch sử dev, số nội dung trùng, lỗi từng nhánh, ma trận nhầm lẫn và thời gian. Các tỷ lệ nằm trong [0,1]. delta_pp là chênh lệch Macro-F1 tính bằng điểm phần trăm so với E0. FPR hoặc FNR là null khi thiếu lớp tương ứng. F1 của lớp có mẫu số bằng 0 được quy ước bằng 0.
- **predictions.jsonl** lưu nhãn thật và văn bản, xác suất lớp độc hại, dự đoán theo từng phương pháp cho cùng ID. Xác suất softmax chưa được hiệu chỉnh.

Thời gian đo gồm nạp riêng từng bộ chuẩn hóa và xử lý đến dự đoán, loại trừ nạp PhoBERT chung. Lần đầu tách từ có thể tốn thời gian khởi tạo. Báo cáo chứa bình luận thật, giữ cục bộ và chỉ công bố số liệu tổng hợp đã kiểm tra.
