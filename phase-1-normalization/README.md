# Phase 1 · Chuẩn hóa văn bản tiếng Việt

Xây dựng từ điển từ tập train, tinh chỉnh BARTpho và đánh giá ERR. Giữ văn bản gốc để đối chiếu trước khi chuyển kết quả sang Phase 2.

## ViLexNorm và bài báo

[Dataset gốc](https://github.com/ngxtnhi/ViLexNorm/tree/main/data) · [Paper EACL 2024](https://aclanthology.org/2024.eacl-long.85/) · [PDF](https://aclanthology.org/2024.eacl-long.85.pdf)

Tải ba tệp vào `data/raw/` của phase này.

- [train.csv](https://raw.githubusercontent.com/ngxtnhi/ViLexNorm/main/data/train.csv)
- [dev.csv](https://raw.githubusercontent.com/ngxtnhi/ViLexNorm/main/data/dev.csv)
- [test.csv](https://raw.githubusercontent.com/ngxtnhi/ViLexNorm/main/data/test.csv)

## Chạy từ thư mục phase

```powershell
python -m unittest discover -s data/process -v
python data/process/generate.py
```

Xem [định dạng đầu ra](data/README.md). Phần huấn luyện chưa triển khai.

[Thiết kế chung](../RESEARCH_DESIGN.md) · [Tiến độ phase](PROGRESS.md)
