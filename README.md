# ViNorm-Toxicity

**Nghiên cứu ảnh hưởng của chuẩn hóa văn bản đến hiệu quả phát hiện nội dung độc hại trong bình luận tiếng Việt**

Nguyễn Lê Bảo Thanh · 26848206 · Cao học Khoa học máy tính UIT · CS2205.AUG2026

Khi người dùng viết “nv tư vấn nguuu quá”, việc đổi “nv” thành “nhân viên” và “nguuu” thành “ngu” có giúp phát hiện lời xúc phạm không? Nghiên cứu cũng đo xem chuẩn hóa có làm tăng số lần cảnh báo nhầm bình luận sạch hay không.

## Hai phần nghiên cứu và một ứng dụng

| Thư mục | Công việc dự kiến | Dữ liệu | Paper |
|---|---|---|---|
| [01 · Chuẩn hóa](phase-1-normalization/) | Xây dựng từ điển và tinh chỉnh BARTpho | [ViLexNorm](https://github.com/ngxtnhi/ViLexNorm/tree/main/data) | [EACL 2024](https://aclanthology.org/2024.eacl-long.85.pdf) |
| [02 · Phát hiện nội dung độc hại](phase-2-toxic-detection/) | Tinh chỉnh PhoBERT và so sánh bốn cách xử lý đầu vào | [ViHOS](https://github.com/phusroyal/ViHOS/tree/master/data) | [EACL 2023](https://aclanthology.org/2023.eacl-main.47.pdf) |
| [03 · Ứng dụng demo](phase-3-demo/) | So sánh dự đoán trên cùng một bình luận | Dùng kết quả hai phase trước | Chưa triển khai |

## Chạy trên máy cá nhân

Dùng Python 3.10 trở lên. Hai chương trình chuẩn bị dữ liệu chỉ dùng thư viện chuẩn. Mở README từng phase để tải đúng ba CSV vào thư mục `data/raw/` tương ứng. Từ thư mục gốc của repo, chạy các lệnh sau khi đã có dữ liệu.

```powershell
python phase-1-normalization/data/process/generate.py
python phase-2-toxic-detection/data/process/generate.py
```

Mỗi phase ghi train.jsonl, dev.jsonl, test.jsonl và manifest.json vào **data/experiment/** của chính nó. Git bỏ qua dữ liệu nguồn, dữ liệu xuất, dự đoán thô và checkpoint. Chỉ các tệp .gitkeep được giữ để tạo thư mục khi clone.

Nếu bạn dùng bản ViNorm cũ, hãy sao lưu dữ liệu cục bộ trước khi cập nhật. Sau khi cập nhật, chuyển CSV ViLexNorm từ data/raw/ cũ vào phase-1-normalization/data/raw/. Không trộn CSV hai bộ dù chúng trùng tên.

## Kiểm thử không cần tải dataset

```powershell
python -m unittest discover -s phase-1-normalization/data/process -v
python -m unittest discover -s phase-2-toxic-detection/data/process -v
```

Xem [thiết kế nghiên cứu](RESEARCH_DESIGN.md), [bối cảnh](PROJECT_CONTEXT.md) và [tiến độ](PROGRESS.md). Cả ba phase có cùng cấu trúc. Tài liệu của từng phase nằm trong docs/proposal, docs/slides và docs/poster của phase đó.

## Dùng lại bộ chuẩn hóa trong Phase 2

Xem [cách train và lưu](phase-1-normalization/README.md) và [cách nạp từ Phase 2](phase-2-toxic-detection/README.md). Các lệnh sau chạy tại thư mục gốc sau khi đã chuẩn bị ViLexNorm. E1 chỉ cần thư viện chuẩn Python.

```powershell
python phase-1-normalization/src/train.py --method E1
python phase-2-toxic-detection/src/normalize.py --methods E1 --text "mình ko biết"
```

Các mô hình nằm ngoài Git trong phase-1-normalization/checkpoints/. E3 là thí nghiệm bổ sung, tách biệt với BARTpho E2.
