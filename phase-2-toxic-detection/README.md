# Phase 2 · Phát hiện nội dung độc hại

Tinh chỉnh PhoBERT để phân loại bình luận gốc. Giữ cố định bộ phân loại để so sánh E0, E1, E2 và E3 theo thiết kế chung.

## ViHOS và bài báo

[Dataset gốc](https://github.com/phusroyal/ViHOS/tree/master/data) · [Paper EACL 2023](https://aclanthology.org/2023.eacl-main.47/) · [PDF](https://aclanthology.org/2023.eacl-main.47.pdf)

Tải ba tệp vào `data/raw/` của phase này.

- [train.csv](https://raw.githubusercontent.com/phusroyal/ViHOS/master/data/Span_Extraction_based_version/train.csv)
- [dev.csv](https://raw.githubusercontent.com/phusroyal/ViHOS/master/data/Span_Extraction_based_version/dev.csv)
- [test.csv](https://raw.githubusercontent.com/phusroyal/ViHOS/master/data/Test_data/test.csv)

## Chạy bằng Python 3.12 trên Windows

Mở PowerShell tại phase-2-toxic-detection, dùng lại môi trường của Phase 1. Các dòng sau dùng đường dẫn trực tiếp để tránh Code Runner chọn nhầm Python.

```powershell
$py = "..\phase-1-normalization\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py data\process\generate.py
```

Có thể giữ nguyên cây thư mục tải về ở `data/raw/ViHOS/`. Mỗi tên train.csv, dev.csv, test.csv phải xuất hiện đúng một lần. Xem [định dạng](data/README.md). Bình luận có index_spans khác rỗng được gán 1, còn lại là 0. Đây là nhãn suy ra ở cấp bình luận, không dự đoán vị trí từ độc hại.

### Chuẩn bị PhoBERT

Đăng nhập và chấp nhận điều kiện trên [vinai/phobert-base](https://huggingface.co/vinai/phobert-base). Chọn một cách sau.

- **Tải thủ công** từ [Files and versions](https://huggingface.co/vinai/phobert-base/tree/main). Đặt trực tiếp config.json, vocab.txt, bpe.codes và pytorch_model.bin vào `pretrained/phobert-base/`. Nếu dùng bản model.safetensors tương ứng thì chỉ cần một tệp trọng số. Mã ưu tiên thư mục cục bộ và báo thiếu tệp nếu chưa đủ.
- **Tự tải** bằng cách để trống thư mục trên, giữ .gitkeep và chạy `& $py -c "from huggingface_hub import login; login()"` với token đọc của tài khoản đã được cấp quyền. Không đưa token vào repo.

### Train, kiểm tra và nhập thử

```powershell
& $py src\train.py
& $py src\test.py
& $py src\predict.py
```

Trong VS Code, chọn **Python: Select Interpreter** trỏ tới python.exe ở trên, mở từng tệp rồi bấm **Run Python File in Terminal**. Cả ba tệp đều có cấu hình mặc định. predict.py chờ nhập một bình luận.

1. Train chỉ cần train.jsonl, dev.jsonl và PhoBERT. Tinh chỉnh một lần trên văn bản gốc, tách từ bằng Underthesea sau chuẩn NFC. Mặc định 3 epoch (sửa EPOCHS trong src/train.py), batch 8, AdamW với learning rate 2e-5, seed 42, tối đa 128 token kể cả token đặc biệt. Câu dài bị cắt. Tự dùng CUDA khi khả dụng. Nếu thiếu bộ nhớ, thử `--batch-size 2` hoặc `--device cpu`.
2. Mỗi epoch thử ngưỡng 0,05 đến 0,95 với bước 0,05 trên dev gốc, chọn Macro-F1 cao nhất, ưu tiên gần 0,5 khi hòa. Giữa các epoch đồng điểm giữ epoch sớm hơn. Mô hình, tokenizer và selection.json được lưu ở `checkpoints/phobert/`. Train lại sẽ thay checkpoint. Nếu train gián đoạn sau khi bắt đầu ghi, cần train lại để bỏ cờ phobert.incomplete.
3. Test tự nạp lại PhoBERT cục bộ và giữ nguyên ngưỡng. Với từng ID, E0 giữ nguyên, E1 dùng từ điển, E2 dùng BARTpho đã tinh chỉnh, E3 dùng Transformer chọn cách sửa theo ngữ cảnh. Mỗi nhánh bắt đầu từ cùng câu gốc. Các checkpoint E1–E3 được đọc ngay từ `../phase-1-normalization/checkpoints/`. Không cần chạy normalize.py hay sao chép mô hình. Nếu thiếu một nhánh, chương trình lưu phần chạy được rồi thoát với mã 1 và nêu lỗi. Có thể chọn riêng các nhánh đã sẵn sàng. E0 luôn được thêm để đối chiếu.
4. Xem [báo cáo](results/README.md). Soát các cảnh báo trùng văn bản trước khi kết luận. Chương trình đối chiếu chuỗi sau NFC và gộp khoảng trắng, giữ nguyên tập chia của tác giả. Trùng lặp có thể khiến điểm bị cao hơn thực tế.

## Thử nhanh trước khi đánh giá chính thức

```powershell
& $py src\test.py --split dev --limit 20 --methods E0 E1 E3
& $py src\predict.py --methods E0 E1 E3 --text "mình ko thích cách nói chuyện này"
```

Dùng dev để thử. Sau khi chốt cấu hình mới chạy test đầy đủ. Mẫu giới hạn lấy các dòng đầu tiên, chỉ dùng kiểm tra chương trình.

## Kiểm thử tự động không tải dữ liệu hay trọng số

```powershell
& $py -m unittest discover -s data/process -v
& $py -m unittest discover -s tests -v
```

Bài kiểm thử tích hợp tạo dự án tạm, mô hình ngẫu nhiên nhỏ và CSV giả. Kiểm tra chạy từ thư mục khác, train không đọc test, nạp lại checkpoint, đủ E0–E3, nhập một câu, HTML và trường hợp E2 chưa hoàn tất. Các điểm số giả không dùng trong đề cương.

[Thiết kế chung](../RESEARCH_DESIGN.md) · [Tiến độ phase](PROGRESS.md)
