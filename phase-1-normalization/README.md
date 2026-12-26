# Phase 1 · Chuẩn hóa văn bản tiếng Việt

Xây dựng từ điển từ tập train, tinh chỉnh BARTpho và đánh giá ERR. Giữ văn bản gốc để đối chiếu trước khi chuyển kết quả sang Phase 2.

## ViLexNorm và bài báo

[Dataset gốc](https://github.com/ngxtnhi/ViLexNorm/tree/main/data) · [Paper EACL 2024](https://aclanthology.org/2024.eacl-long.85/) · [PDF](https://aclanthology.org/2024.eacl-long.85.pdf)

Tải ba tệp vào `data/raw/` của phase này.

- [train.csv](https://raw.githubusercontent.com/ngxtnhi/ViLexNorm/main/data/train.csv)
- [dev.csv](https://raw.githubusercontent.com/ngxtnhi/ViLexNorm/main/data/dev.csv)
- [test.csv](https://raw.githubusercontent.com/ngxtnhi/ViLexNorm/main/data/test.csv)

## Chạy từ thư mục phase-1-normalization

Dùng Python 3.10–3.12. Đặt ba CSV trong `data/raw/ViLexNorm/data/` như khi giải nén kho ViLexNorm. Mỗi tập chỉ được xuất hiện một lần trong raw. Nếu đã có checkpoint, có thể chuyển thẳng sang bước nạp mô hình.

### Bấm Run trong VS Code

Chọn đúng môi trường Python, cài `python -m pip install -r requirements.txt` và chạy `data/process/generate.py` trước. Sau đó mở `src/train.py` và nhấn **Run Python File**. Không cần tham số.

- E0 đánh giá nguyên văn trên dev, chỉ lưu metrics.json.
- E1 học từ điển. E3 huấn luyện Transformer nhỏ trong 8 epoch trước khi tải E2.
- E2 tinh chỉnh BARTpho trong 3 epoch. Cần có quyền tải model gốc như hướng dẫn bên dưới.
- Mỗi lần chạy thành công sẽ thay thư mục checkpoint của phương pháp tương ứng. Lỗi ở một phương pháp không ngăn chạy các phương pháp còn lại. Khi có lỗi, Summary hiển thị FAILED và chương trình trả mã 1. Nếu lần train gần nhất lỗi hoặc bị ngắt, test.py báo lỗi cho phương pháp đó thay vì chấm nhầm checkpoint cũ. Chạy lại phương pháp bị lỗi để xóa cờ .incomplete tự động.
- Để chỉ dùng các model đã tải, bấm Run ở `src/test.py` thay vì `train.py`. Nếu chỉ cần chạy lại E2 dùng `python src/train.py --method E2`.
- Có thể sửa số epoch riêng tại `DEFAULT_EPOCHS` trong train.py. Nếu truyền --epochs khi chạy ALL thì E2 và E3 cùng dùng số epoch đó.

### E1 · Từ điển học từ dữ liệu

```powershell
python data/process/generate.py
python src/train.py --method E1 --test
```

Không cần cài thư viện khác. Kết quả nằm ở `checkpoints/E1/dictionary.json`.

### E3 · Transformer nhỏ chạy trên CPU (thí nghiệm bổ sung)

```powershell
python -m pip install -r requirements.txt
python src/train.py --method E3 --device cpu --epochs 8 --test
```

Giữ cả `config.json` và `model.safetensors` trong `checkpoints/E3/`. E3 chọn giữ nguyên hoặc chọn một trong tối đa ba cách viết đã gặp trong train. E3 không sinh cách viết mới ngoài các lựa chọn trên.

### E2 · Tinh chỉnh BARTpho

**Tải thủ công để chạy offline.** Đăng nhập [VinAI trên Hugging Face](https://huggingface.co/vinai/bartpho-syllable-base/tree/main), đọc điều kiện truy cập và chỉ chấp nhận nếu đồng ý. Lưu đúng bốn tệp sau trong `phase-1-normalization/pretrained/bartpho-syllable-base/`.

- [config.json](https://huggingface.co/vinai/bartpho-syllable-base/resolve/main/config.json?download=true)
- [pytorch_model.bin](https://huggingface.co/vinai/bartpho-syllable-base/resolve/main/pytorch_model.bin?download=true)
- [dict.txt](https://huggingface.co/vinai/bartpho-syllable-base/resolve/main/dict.txt?download=true)
- [sentencepiece.bpe.model](https://huggingface.co/vinai/bartpho-syllable-base/resolve/main/sentencepiece.bpe.model?download=true)

Giữ nguyên tên và đuôi file. Bấm Run ở train.py sẽ tự đọc thư mục trên dù mở VS Code từ thư mục cha. Không cần đăng nhập terminal khi đủ file. Nếu tải dở, E2 báo tên file thiếu. Không đặt các tệp này vào checkpoints/E2/ vì đó là nơi lưu mô hình sau fine-tuning.

**Tải tự động nếu muốn.** Khi thư mục trên trống hoặc chỉ có .gitkeep, chương trình dùng Hugging Face Hub. Đăng nhập một lần với tài khoản có quyền truy cập bằng `python -c "from huggingface_hub import login; login()"`. Không ghi token vào mã hoặc Git.

Kiểm tra CUDA bằng `python -c "import torch; print(torch.cuda.is_available())"`. Có thể dùng --device cpu nhưng sẽ lâu. Nếu đã tải mô hình gốc về máy, dùng --base-model kèm đường dẫn thư mục để nạp cục bộ. Khi thiếu bộ nhớ giảm --batch-size xuống 1.

Mô hình, tokenizer và cấu hình được lưu ở `checkpoints/E2/`. Chỉ sử dụng thư mục do BARTpho đã huấn luyện tạo ra cho E2. Huấn luyện cắt câu ở 256 token. Khi suy luận, đầu vào vượt giới hạn ngữ cảnh của mô hình sẽ báo lỗi, đầu ra giới hạn 255 token mới.

### Nạp mô hình từ Phase 2

Từ thư mục Phase 1, chạy lệnh dưới đây sau khi có E1 và E3. Thêm E2 vào --methods khi đã huấn luyện BARTpho.

```powershell
python ../phase-2-toxic-detection/src/normalize.py --methods E1 E3 --text "mình ko thích cách nói chuyện này"
```

Các checkpoint được nạp offline. Mỗi lần train sẽ cập nhật thư mục tương ứng. Sao lưu thư mục trước nếu muốn giữ lần chạy cũ. Mặc định chỉ báo điểm dev. Thêm --test để đo trên test sau khi cố định cấu hình. Điểm nằm ở metrics.json trong từng thư mục checkpoint. Git bỏ qua toàn bộ checkpoints.

### Kiểm thử

```powershell
python -m unittest discover -s data/process -v
python -m unittest discover -s src -v
```

Xem [phương pháp đo](RESEARCH_DESIGN.md) và [hướng dẫn tích hợp](src/README.md).

## Kiểm tra test.jsonl và đánh giá lại mà không train

Chạy từ phase-1-normalization. Bấm Run ở src/test.py để kiểm tra toàn bộ test.jsonl cho E0, E1, E2, E3. E2 và E3 tự chọn CUDA nếu có, nếu không thì dùng CPU. E0 dùng trực tiếp câu gốc. Báo cáo mặc định nằm trong `results/raw/test/E0-E1-E2-E3/report.html`.

Nếu một phương pháp bị lỗi, báo cáo vẫn có kết quả các phương pháp còn lại. Bảng tổng hợp ghi rõ phương pháp chưa đánh giá, metrics.json liệt kê lỗi trong errors và tiến trình kết thúc với mã 1. Chỉ coi kết quả đầy đủ khi cả bốn mục trong Summary đều OK.

```powershell
# Kiểm tra JSON, ID trùng, trường thiếu hoặc rỗng
python src/test.py --check-only

# Kiểm tra toàn bộ file, chỉ dự đoán 5 câu đầu
python src/test.py --methods E1 E3 --limit 5

# Chạy toàn bộ test với các checkpoint có sẵn
python src/test.py

# Chọn riêng mô hình
python src/test.py --method E3
```

Mở report.html theo đường dẫn in ở cuối terminal để so sánh câu gốc, câu chuẩn và từng dự đoán. Có thể tìm từ khóa và lọc riêng các câu chưa khớp. Điểm được lưu ở metrics.json cạnh báo cáo. Các lần chạy lại cùng nhóm phương pháp thay thế báo cáo trong results/raw/test/ hoặc results/raw/preview/ nếu có --limit. Các tệp này không được đưa lên Git. Lệnh không thay đổi checkpoint hay metrics.json khi train.
