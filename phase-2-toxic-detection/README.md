# Phase 2 · Phát hiện nội dung độc hại

Tinh chỉnh PhoBERT để phân loại bình luận gốc. Giữ cố định bộ phân loại để so sánh E0, E1 và E2 theo thiết kế chung.

## ViHOS và bài báo

[Dataset gốc](https://github.com/phusroyal/ViHOS/tree/master/data) · [Paper EACL 2023](https://aclanthology.org/2023.eacl-main.47/) · [PDF](https://aclanthology.org/2023.eacl-main.47.pdf)

Tải ba tệp vào `data/raw/` của phase này.

- [train.csv](https://raw.githubusercontent.com/phusroyal/ViHOS/master/data/Span_Extraction_based_version/train.csv)
- [dev.csv](https://raw.githubusercontent.com/phusroyal/ViHOS/master/data/Span_Extraction_based_version/dev.csv)
- [test.csv](https://raw.githubusercontent.com/phusroyal/ViHOS/master/data/Test_data/test.csv)

## Chạy từ thư mục phase

```powershell
python -m unittest discover -s data/process -v
python data/process/generate.py
```

Xem [định dạng đầu ra](data/README.md). Phần huấn luyện chưa triển khai.

[Thiết kế chung](../RESEARCH_DESIGN.md) · [Tiến độ phase](PROGRESS.md)

## Sử dụng mô hình chuẩn hóa từ Phase 1

Chạy từ thư mục phase-2-toxic-detection. E1 chỉ cần Python. E3 và E2 cần các thư viện của [Phase 1](../phase-1-normalization/). Giữ checkpoint trong phase-1-normalization/checkpoints/. Không cần sao chép trọng số sang Phase 2.

```powershell
python src/normalize.py --methods E1 E3 --text "mình ko thích cách nói chuyện này"
python data/process/generate.py
python src/normalize.py --split dev --methods E1 E3
```

Lệnh một chạy một câu. Lệnh hai đọc ViHOS từ data/raw/ViHOS/. Lệnh ba tạo data/experiment/dev_normalized.jsonl, giữ id, label và E0 (câu gốc), thêm E1 và E3. Để đối chiếu với BARTpho đã tinh chỉnh, thêm E2 vào danh sách. Chọn --split test khi đã khóa cấu hình. Mỗi lần chạy cùng split sẽ thay tệp _normalized.jsonl tương ứng, nên liệt kê đầy đủ phương pháp cần so sánh.

Tệp nguồn vẫn giữ nguyên. Vị trí ký tự của câu gốc không được áp đặt lên văn bản mới. Bước này chỉ chuẩn bị đầu vào cho PhoBERT, chưa huấn luyện bộ phân loại.
