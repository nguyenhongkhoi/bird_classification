# Phân loại tiếng chim BirdCLEF 2024

Dự án so sánh Random Forest, KNN, MLP scikit-learn, MLP PyTorch và CRNN trên một tập con BirdCLEF 2024. Các mô hình nhận cùng đặc trưng Log-Mel và cùng cách chia theo file ghi âm.

## Cấu trúc

```text
bird_classification/
├── notebooks/
│   ├── 00_preprocess.ipynb
│   ├── models/
│   │   ├── 01_random_forest.ipynb
│   │   ├── 02_knn.ipynb
│   │   ├── 03_sklearn_mlp.ipynb
│   │   ├── 04_pytorch_mlp.ipynb
│   │   └── 05_crnn.ipynb
│   └── 06_compare.ipynb
├── bird_pipeline/   # Đọc/ghi dữ liệu, đánh giá và vòng lặp PyTorch dùng chung
├── dataset/         # Âm thanh gốc, giải nén khi cần
├── artifacts/       # Dữ liệu đã xử lý, kết quả validation và mô hình
└── requirements.txt
```

## Môi trường và dữ liệu

- **Jupyter hoặc VS Code:** mở cả thư mục repo và chọn kernel của venv riêng dùng Python 3.11 hoặc 3.12. Cài thư viện vào venv bằng `python -m pip install -r requirements.txt`.
- **Colab:** đưa cả repo vào runtime, chuyển thư mục làm việc tới gốc repo và dùng chung thư mục `artifacts/` giữa các notebook. Nếu dùng runtime khác, sao chép dữ liệu và kết quả trong `artifacts/` sang runtime đó trước khi tiếp tục. Có thể dùng GPU cho hai notebook PyTorch.
- Đặt sẵn `dataset/train_audio/<mã_loài>/` hoặc `birdclef-2024.zip` ở gốc repo. Nếu cần tải qua notebook, chấp thuận điều khoản cuộc thi và xác thực Kaggle trước. Với Colab, thêm secret `KAGGLE_API_TOKEN` và cấp quyền truy cập, rồi cài lệnh `kaggle` nếu runtime chưa có. [Cuộc thi BirdCLEF 2024](https://www.kaggle.com/competitions/birdclef-2024)

## Thứ tự chạy

1. Chạy `notebooks/00_preprocess.ipynb`. Notebook trích xuất Log-Mel, chia xấp xỉ 60/20/20 **theo số file trong từng loài**, fit bộ chuẩn hóa trên train, rồi lưu các tập vào `artifacts/processed/<dataset_id>/`. File `artifacts/active_dataset.json` trỏ đến lần tiền xử lý hiện hành.
2. Chạy các notebook cần dùng trong `notebooks/models/`, theo thứ tự bất kỳ. Mỗi notebook chỉ tải train và validation. Phần xử lý riêng của mô hình nằm ngay trong notebook của nó, chẳng hạn CRNN đưa vector Log-Mel về tensor dạng ảnh trước khi vào CNN. Kết quả lưu vào `artifacts/results/<dataset_id>/`. Nếu chạy lại tiền xử lý, chạy lại các model muốn so trên bộ dữ liệu mới.
3. Chạy `notebooks/06_compare.ipynb` để tổng hợp kết quả hiện có trên validation. Sau khi đã chốt các mô hình và cấu hình, bật `RUN_FINAL_TEST` trong cell cuối để test mô hình đứng đầu theo Macro F1 validation.

## Chạy cả bộ trên máy train

Từ gốc repo, chạy bằng Python của venv trên máy train. Ví dụ PowerShell khi venv nằm tại `.venv/`.

```powershell
& (Resolve-Path .venv\Scripts\python.exe) scripts\run_notebooks.py --run-id birdclef-v1
```

Mỗi lần chạy dùng một `--run-id` riêng. Runner ghi các notebook có output dưới cell vào `result/<run-id>/notebooks/`. Cùng thư mục `result/<run-id>/` có bảng `validation.csv` và `validation.png`, cùng biểu đồ theo epoch `convergence.png` và dữ liệu `convergence.csv`. Dữ liệu đã xử lý và checkpoint nằm trong `artifacts/runs/<run-id>/`.

Thêm `--final-test` khi chạy bản chốt để xuất thêm `test_confusion_matrix.png`. Mặc định runner chỉ dùng validation.

## Đọc bảng so sánh

- Ba mạng neural dùng cùng giới hạn epoch, batch size và patience. Checkpoint được chọn theo Macro F1 validation. Random Forest và KNN dùng cấu hình cố định.
- Bảng validation so sánh Accuracy, Macro Precision, Macro Recall và Macro F1 của cả năm mô hình. Biểu đồ Accuracy theo epoch chỉ dùng cho ba mạng neural. Điểm hình thoi đánh dấu checkpoint được chọn theo Macro F1.
- `Fit (s)` đo thời gian fit. `Chọn ckpt (s)` đo phần chấm validation và giữ checkpoint trong lúc học. `Val ms/clip` là trung bình dự đoán theo batch trên validation. Đặt `TORCH_DEVICE = "cpu"` trong cả hai notebook PyTorch nếu muốn đo tất cả trên CPU.
- `Quy mô` ghi số tham số cho mạng neural, số nút cây cho Random Forest và dung lượng dữ liệu train KNN giữ lại. Thời gian fit và dự đoán cho biết chi phí trên thiết bị đã dùng.
