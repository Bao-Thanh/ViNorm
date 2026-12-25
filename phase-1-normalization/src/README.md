# Nạp mô hình mà không huấn luyện lại

Khi chạy Python từ thư mục này, có thể gọi trực tiếp giao diện sau.

```python
from vinorm import Normalizer

model = Normalizer("E1")
print(model("mình ko thích cách nói chuyện này"))
print(model.batch(["ko biết", "được rồi"]))
```

Khởi tạo một lần rồi dùng lại. E0 giữ nguyên câu. E1 chỉ cần Python. E2 dùng BARTpho đã lưu cục bộ. E3 dùng Transformer nhỏ học từ ViLexNorm. Hàm batch giữ thứ tự. Đường dẫn mặc định dựa trên vị trí mã nguồn. Để thay đổi, truyền root là đường dẫn tới thư mục chứa E1, E2 hoặc E3.

- train.py quản lý huấn luyện, đánh giá và xuất checkpoint.
- vinorm.py chứa cách căn chỉnh câu, xây dựng từ điển, tính điểm và API chung.
- bartpho.py tinh chỉnh mô hình sinh chuỗi.
- context_model.py chọn cách thay từ dựa trên ngữ cảnh.
- test_normalization.py kiểm thử offline, gồm một mô hình mBART rất nhỏ khởi tạo ngẫu nhiên trong thư mục tạm.
