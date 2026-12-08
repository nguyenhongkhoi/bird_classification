# BirdCLEF 2024

Phân loại tiếng chim từ Log-Mel với Random Forest, KNN, MLP PyTorch và CRNN.

## Chuẩn bị

- Dùng Python 3.11 hoặc 3.12 trong venv riêng. Cài thư viện bằng `python -m pip install -r requirements.txt` từ venv.
- Đặt `birdclef-2024.zip` ở gốc repo hoặc giải nén âm thanh vào `dataset/train_audio/`. Để notebook tự tải, chấp thuận điều khoản BirdCLEF 2024 và cấu hình Kaggle API.

## Chạy

1. Chạy [00_preprocess.ipynb](notebooks/00_preprocess.ipynb) để tạo Log-Mel và chia theo clip (80/10/10). Các tập có thể chứa clip khác nhau từ cùng file gốc. Đặt `SPLIT_BY = "recording"` để giữ mỗi file gốc trong đúng một tập.
2. Chạy các notebook trong [notebooks/models/](notebooks/models/) để huấn luyện và đo kết quả validation.
3. Chạy [06_compare.ipynb](notebooks/06_compare.ipynb) để so sánh Accuracy, Macro Precision, Recall và F1. MLP và CRNN chạy đủ 30 epoch với dropout bằng 0. Biểu đồ dùng đường ngang để tham chiếu điểm KNN và Random Forest.

Để chạy toàn bộ, mở PowerShell tại gốc repo trên máy train và dùng lệnh bên dưới.

```powershell
& (Resolve-Path .venv\Scripts\python.exe) scripts\run_notebooks.py --run-id birdclef-v1
```

Dùng `--run-id` mới cho mỗi lần chạy. Notebook đã chạy, ảnh và CSV nằm trong `result/<run-id>/`. Thêm `--final-test` khi đã chốt cấu hình để đánh giá mô hình đứng đầu trên test.
