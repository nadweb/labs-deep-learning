# Cat vs Dogs Classification – Transfer Learning (PyTorch)

## 1. Giới thiệu

Dự án xây dựng và so sánh ba mô hình **ResNet-18, VGG-16 và DenseNet-121** cho bài toán phân loại ảnh mèo và chó (*Cats vs Dogs Classification*) bằng phương pháp **Transfer Learning**.

Các mô hình sử dụng pretrained weights từ Torchvision. Dự án triển khai pipeline huấn luyện, fine-tuning, thử nghiệm hyperparameters và đánh giá để tìm cấu hình phù hợp cho từng mô hình.

## 2. Cấu trúc thư mục

```text
Cat_Dog_Classification/
│
├── data/                              # Dataset
│
├── models/                            # Các kiến trúc model
│   ├── resnet18.py
│   ├── vgg16.py
│   └── densenet121.py
│
├── notebooks/
│   ├── 01_data_preparation.ipynb      # EDA và chuẩn bị dữ liệu
│   ├── 02_model_development.ipynb     # Xây dựng và kiểm tra model
│   ├── 03_model_training.ipynb        # Fine-tuning và thử nghiệm
│   └── 04_model_evaluation.ipynb      # Đánh giá và so sánh model
│
├── checkpoints/                      # Checkpoint trong quá trình huấn luyện
├── saved_models/                     # Các model đã lưu
├── training_history/                 # Lịch sử huấn luyện (CSV/JSON)
├── runs/                             # TensorBoard logs
│
├── results/
│   ├── learning_curves/              # Learning Curves
│   ├── confusion_matrices/           # Confusion Matrix
│   ├── classification_reports/       # Classification Report
│   └── comparison_results.csv        # Bảng so sánh model
│
├── train.py                          # Pipeline huấn luyện dùng chung
├── evaluate.py                       # Pipeline đánh giá dùng chung
├── fine_tuning.py                    # Thử nghiệm hyperparameters
│
└── README.md
```

## 3. Phân công công việc

### Thành viên 1 – Collect Data & EDA

**Công việc:**
1. Sử dụng dataset đã có trong thư mục `data/`.
2. Thực hiện EDA:
   - Thống kê số lượng ảnh.
   - Phân tích phân phối dữ liệu giữa hai class (*Cats* và *Dogs*).
   - Kiểm tra và xử lý ảnh lỗi nếu có.

**File thực hiện:**
- `notebooks/01_data_preparation.ipynb`
- `data/`

### Thành viên 2 – Model Development & Baseline Training

**Công việc:**
1. Xây dựng ba class model: ResNet-18, VGG-16 và DenseNet-121.
2. Load pretrained weights từ Torchvision.
3. Tích hợp các hàm `freeze_backbone()`, `unfreeze_backbone()` và `unfreeze_last_blocks()` trong từng model.
4. Thay đổi classification head để có 2 output classes.
5. Thiết kế `Dataset`, `DataLoader` và transforms ban đầu.
6. Xây dựng `train.py` và `evaluate.py` dùng chung.
7. Train thử cả ba model với hyperparameters mặc định.
8. Kiểm tra pipeline training và evaluation.

**File thực hiện:**
- `notebooks/02_model_development.ipynb`
- `models/resnet18.py`
- `models/vgg16.py`
- `models/densenet121.py`
- `train.py`
- `evaluate.py`

### Thành viên 3 – Fine-tuning, Hyperparameter Optimization & TensorBoard

**Công việc:**
1. Tiếp nhận ba model và pipeline từ Thành viên 2.
2. Dựa trên `Dataset`, `DataLoader` và transforms ban đầu để thiết kế, điều chỉnh phục vụ fine-tuning.
3. Xây dựng `fine_tuning.py` để thử nghiệm nhiều bộ hyperparameters trên cả ba model.
4. Thử nghiệm các tham số như Learning Rate, Batch Size, Optimizer, Weight Decay và Epochs.
5. Sử dụng **TensorBoard** để theo dõi và trực quan hóa quá trình huấn luyện:
   - Training Loss và Validation Loss.
   - Training Accuracy và Validation Accuracy.
   - So sánh kết quả giữa các mô hình và các cấu hình hyperparameters.
6. Ghi lại các chỉ số huấn luyện bằng `torch.utils.tensorboard.SummaryWriter`.
7. Phân tích kết quả thử nghiệm và xác định cấu hình phù hợp cho từng model.
8. Huấn luyện lại ba model với cấu hình đã chọn.
9. Lưu best model, checkpoint, training history và TensorBoard logs.
10. Tổng hợp Learning Curves từ kết quả huấn luyện.

**File thực hiện:**
- `notebooks/03_model_training.ipynb`
- `fine_tuning.py`
- `training_history/`
- `runs/`
- `saved_models/`
- `checkpoints/`
- `results/learning_curves/`

**Chạy TensorBoard:**

```bash
tensorboard --logdir=runs
```

Sau đó mở địa chỉ:

```text
http://localhost:6006
```

### Thành viên 4 – Model Evaluation & Comparison

**Công việc:**
1. Load ba model đã được tối ưu và lưu bởi Thành viên 3.
2. Load Test Set và áp dụng preprocessing phù hợp.
3. Đưa dữ liệu vào model để dự đoán (*prediction*).
4. So sánh predictions với ground-truth labels.
5. Tính các chỉ số:
   - Test Loss.
   - Accuracy.
   - Precision.
   - Recall.
   - F1-score.
6. Vẽ Confusion Matrix và tạo Classification Report.
7. Tổng hợp bảng so sánh hiệu suất của ba model.

**File thực hiện:**
- `notebooks/04_model_evaluation.ipynb`
- `results/confusion_matrices/`
- `results/classification_reports/`
- `results/comparison_results.csv`

## 4. Quy trình thực hiện

1. **Data Preparation & EDA:** Kiểm tra dataset và phân tích dữ liệu.
2. **Model Development:** Xây dựng ba model pretrained và pipeline dùng chung.
3. **Baseline Training:** Huấn luyện thử với cấu hình mặc định để kiểm tra pipeline.
4. **Fine-tuning & Hyperparameter Experiments:** Thử nghiệm các hyperparameters và chọn cấu hình phù hợp.
5. **TensorBoard Monitoring:** Theo dõi, trực quan hóa và so sánh quá trình huấn luyện.
6. **Final Training:** Huấn luyện lại và lưu best model.
7. **Evaluation & Comparison:** Đánh giá trên Test Set và so sánh kết quả.

## 5. Kết quả đầu ra

- Ba model đã huấn luyện và lưu trong `saved_models/`.
- Checkpoints trong `checkpoints/`.
- Training history trong `training_history/`.
- TensorBoard logs trong `runs/`.
- Learning Curves trong `results/learning_curves/`.
- Confusion Matrix trong `results/confusion_matrices/`.
- Classification Report trong `results/classification_reports/`.
- Bảng so sánh kết quả tại `results/comparison_results.csv`.
