# Dữ liệu ViHOS

Tải các tệp train.csv, dev.csv và test.csv bằng liên kết trong [README của phase](../README.md). Chép vào raw/ hoặc giữ cấu trúc thư mục con của tác giả. Chỉ sử dụng phiên bản có cột content và index_spans. Không sử dụng các tệp BIO.

Chạy process/generate.py để ghi train.jsonl, dev.jsonl, test.jsonl và manifest.json vào experiment/. Mỗi dòng JSONL gồm id, content, index_spans và label. Danh sách rỗng cho nhãn 0, có vị trí cho nhãn 1. Các vị trí chỉ dùng cho câu gốc.

Ví dụ tự tạo với bình luận sạch

```json
{"id":"train-000001","content":"Giao hàng chậm","index_spans":[],"label":0}
```

Mỗi lần chạy thay thế các tệp cùng tên sau khi xác thực đủ ba tập. Không commit dữ liệu hoặc kết quả dự đoán từng câu.
