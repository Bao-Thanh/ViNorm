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
