# Phân loại hình ảnh FashionMNIST với PyTorch

Dự án này tập trung vào việc xây dựng và huấn luyện một mạng nơ-ron tích chập (CNN) sử dụng thư viện **PyTorch** để phân loại các hình ảnh trang phục từ bộ dữ liệu **FashionMNIST**.

## 1. Giới thiệu tổng quan
Mục tiêu của dự án là thực hiện đầy đủ quy trình xây dựng mô hình Deep Learning:
- Tải và tiền xử lý dữ liệu (Sử dụng `KaggleHub`, `DataLoader`, `TensorDataset`).
- Áp dụng kỹ thuật tăng cường dữ liệu (Data Augmentation) trực tiếp trên GPU.
- Xây dựng kiến trúc mạng CNN (`nn.Module`).
- Huấn luyện và đánh giá mô hình.
- Trực quan hóa kết quả (Loss, Accuracy, Confusion Matrix).

## 2. Cấu trúc thư mục
```text
lab01/
├── README.md               # Hướng dẫn dự án
├── requirements.txt        # Các thư viện cần thiết
├── src/
│   └── model.py            # Định nghĩa kiến trúc CNN (FashionMinistCNN)
├── notebooks/
│   ├── fashion_minist_classification.ipynb  # Notebook thực hiện toàn bộ pipeline
│   ├── models/             # Lưu trữ trọng số mô hình (.pth)
│   └── results/            # Kết quả thực nghiệm
│       ├── classification_report.csv
│       └── figures/        # Biểu đồ và hình ảnh minh họa
```

## 3. Kiến trúc mô hình
Mô hình `FashionMinistCNN` bao gồm các thành phần:
- **Data Augmentation (chỉ khi training):**
    - `RandomAffine`: Xoay, dịch chuyển và thu phóng ngẫu nhiên.
    - `RandomErasing`: Xóa ngẫu nhiên một vùng nhỏ trên ảnh để tăng độ bền vững.
- **Feature Extraction (CNN Layers):**
    - **Conv Layer 1:** 1 -> 32 channels, kernel 3x3, padding 1 + ReLU + MaxPool 2x2.
    - **Conv Layer 2:** 32 -> 64 channels, kernel 3x3, padding 1 + ReLU + MaxPool 2x2.
- **Classification (Fully Connected Layers):**
    - Flatten -> Dense (128 units) + ReLU + Dropout (0.5) -> Output (10 logits).

## 4. Kết quả thực nghiệm
Mô hình đạt được kết quả ấn tượng sau quá trình huấn luyện:
- **Độ chính xác (Accuracy):** **90.72%** trên tập Test.
- **Optimizer:** Adam (Learning Rate: 0.001).
- **Kỹ thuật tránh Overfitting:** Dropout (0.5) và Data Augmentation.

### Hiệu năng theo từng lớp (F1-Score):
- **Tốt nhất:** `Bag` (98.66%), `Trouser` (98.60%), `Sandal` (98.29%).
- **Thấp nhất:** `Shirt` (70.68%) - thường bị nhầm lẫn với `T-shirt/Top` và `Coat`.

### Hình ảnh minh họa:

#### 1. Đồ thị Loss & Accuracy
![Loss Curve](notebooks/results/figures/loss_curve.png)
![Accuracy Curve](notebooks/results/figures/accuray_curve.png)

#### 2. Ma trận nhầm lẫn (Confusion Matrix)
![Confusion Matrix](notebooks/results/figures/confusion_matrix.png)

#### 3. Dự đoán thực tế
![Demo Predict](notebooks/results/figures/demo_predict.png)

## 5. Hướng dẫn cài đặt và chạy
1. **Cài đặt môi trường:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Chạy dự án:**
   Mở file `notebooks/fashion_minist_classification.ipynb` bằng VS Code hoặc Jupyter Notebook và chạy tuần tự các cell.

## 6. Thành viên thực hiện
- **Võ Thành Đoàn** - Chuyên ngành Smart Logistics.
