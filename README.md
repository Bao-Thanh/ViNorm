# ViNorm

**Nghiên cứu phương pháp chuẩn hóa văn bản tiếng Việt phi chuẩn dựa trên Transformer kết hợp cơ chế bảo toàn thực thể**

Nguyễn Lê Bảo Thanh · 26848206 · UIT · CS2205.AUG2026

Mục tiêu là chuẩn hóa cách viết tắt, tiếng lóng và lỗi viết trong bình luận tiếng Việt, đồng thời giữ nguyên thông tin người dùng cần bảo vệ.

| Ví dụ tự tạo | Nội dung |
|---|---|
| Đầu vào | mik ko đổi đơn DH-082 đâu nha |
| Đầu ra mong muốn | mình không đổi đơn DH-082 đâu nha |
| Mã cần giữ | DH-082 |

## Bắt đầu trong VS Code

Mở thư mục ViNorm. Dùng Python 3.10 trở lên. Tải các CSV train, dev và test từ [ViLexNorm](https://github.com/ngxtnhi/ViLexNorm) vào data/raw/. Có thể giữ thư mục con. Trong terminal tại thư mục gốc, chạy lần lượt

```powershell
python -m unittest discover -s data/process -v
python data/process/generate.py
```

Lệnh đầu chỉ kiểm tra bằng dữ liệu giả trong thư mục tạm. Lệnh sau tạo các tệp JSONL và thống kê ở data/experiment/. Xem [quy ước dữ liệu](data/README.md).

## Thư mục

| Đường dẫn | Công việc |
|---|---|
| data/ | Lưu nguồn, xử lý và xuất các tập dữ liệu |
| src/ | Cài đặt phương pháp, huấn luyện và đánh giá |
| notebooks/ | Khảo sát dữ liệu, phân tích lỗi |
| results/ | Bảng tổng hợp, biểu đồ và dự đoán cục bộ trong raw/ |
| dashboard/ | Demo so sánh kết quả |
| prompts/ | Hướng dẫn hỗ trợ viết đề cương |
| docs/ | Đề cương, slide và poster |

Xem [thiết kế nghiên cứu](RESEARCH_DESIGN.md) và [tiến độ](PROGRESS.md). Hiện chỉ phần chuẩn bị dữ liệu có mã chạy được.
