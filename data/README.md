# Dữ liệu ViLexNorm

- raw/ chứa CSV đã giải nén. Cần đúng một tệp cho mỗi tập train, dev và test. Có thể dùng valid, val hoặc validation thay dev. Ví dụ train.csv hoặc ViLexNorm_train.csv. Mỗi tệp UTF-8 cần hai cột original và normalized.
- process/ chứa mã chuyển đổi và kiểm thử. Chạy generate.py bằng nút Run Python File hoặc từ thư mục gốc theo README.
- experiment/ chứa train.jsonl, dev.jsonl, test.jsonl và manifest.json. Mỗi dòng JSONL có id theo tập và thứ tự, original và normalized. Manifest ghi tên tệp nguồn và số cặp. Chạy lại sẽ thay các tệp cùng tên sau khi kiểm tra đầu vào.

Git bỏ qua raw/ và experiment/. Sau khi clone, tự tạo raw/ nếu chưa có. Không chỉnh sửa dữ liệu gốc. Không gộp các tập để huấn luyện.
