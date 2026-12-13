# BirdCLEF 2024

Phân loại tiếng chim từ Log-Mel với Random Forest, KNN, MLP PyTorch và CRNN.

## Cách chạy

Dùng Python 3.11 hoặc 3.12 trong `.venv` và cài `requirements.txt`. Sweep và ablation cần PyTorch có CUDA. Đặt `birdclef-2024.zip` ở gốc repo hoặc giải nén `train_audio` vào `dataset/`. Có thể để notebook tải từ Kaggle sau khi chấp thuận điều khoản cuộc thi và cấu hình Kaggle API trên máy chạy.

Chạy [notebook tiền xử lý](notebooks/00_preprocess.ipynb), một [notebook mô hình](notebooks/models) hoặc chạy cả bộ từ PowerShell ở gốc repo.

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python scripts/run_notebooks.py --run-id birdclef-v1
```

Dùng `--run-id` mới cho mỗi lần chạy. Các tệp đầu ra nằm trong `result/<run-id>/`. Cách chia theo đoạn 80/10/10 dùng trong báo cáo có thể đưa các đoạn khác nhau của cùng bản ghi vào nhiều tập. Đặt `SPLIT_BY = "recording"` nếu muốn chia theo bản ghi.

Để thử các cấu hình và chạy ablation trên cùng GPU, dùng một lần sweep làm nguồn dữ liệu và checkpoint CRNN cho CNN.

```powershell
& $python scripts/run_notebooks.py --run-id birdclef-sweep --sweep
$lr = (Import-Csv result/birdclef-sweep/best_validation.csv | Where-Object model_id -eq 'crnn').value
& $python -m scripts.run_cnn_ablation --run-id birdclef-cnn --dataset-run-id birdclef-sweep --reference-run-id birdclef-sweep --learning-rate $lr
```

## Kết quả

- [Ảnh kết quả](run_images) gồm các lượt huấn luyện, sweep validation, test của lần chạy trước và ablation CNN–CRNN.
- [CSV và JSON](https://github.com/nguyenhongkhoi/bird_classification/tree/results/run_data) lưu số liệu gốc theo mã lần chạy. Kết quả sweep và ablation trong báo cáo đều lấy từ validation.
