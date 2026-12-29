
# Phân loại hình ảnh FashionMNIST với PyTorch

Dự án này tập trung vào việc xây dựng và huấn luyện một mạng nơ-ron tích chập (CNN) sử dụng thư viện **PyTorch** để phân loại các hình ảnh trang phục từ bộ dữ liệu **FashionMNIST**.

## 1. Giới thiệu tổng quan

Mục tiêu của dự án là thực hiện đầy đủ quy trình xây dựng mô hình Deep Learning:

- Tải và tiền xử lý dữ liệu (sử dụng `KaggleHub`, `DataLoader`, `TensorDataset`).
- Áp dụng kỹ thuật tăng cường dữ liệu (Data Augmentation) trực tiếp trên GPU.
- Xây dựng kiến trúc mạng CNN (`nn.Module`).
- Huấn luyện và đánh giá mô hình.
- Trực quan hóa kết quả (Loss, Accuracy, Confusion Matrix).

## 2. Cấu trúc thư mục

```text
lab01/
├── README.md
├── requirements.txt
├── src/
│   └── model.py
└── notebooks/
    ├── fashion_minist_classification.ipynb
    ├── models/
    └── results/
        ├── classification_report.csv
        └── figures/
            ├── loss_curve.png
            ├── accuray_curve.png
            ├── confusion_matrix.png
            └── demo_predict.png
```

## 3. Kiến trúc mô hình

Mô hình `FashionMinistCNN` bao gồm các thành phần:

- **Data Augmentation (chỉ khi training):**
  - `RandomAffine`: Xoay, dịch chuyển và thu phóng ngẫu nhiên.
  - `RandomErasing`: Xóa ngẫu nhiên một vùng nhỏ trên ảnh để tăng độ bền vững.

- **Feature Extraction (CNN Layers):**
  - **Conv Layer 1:** 1 → 32 channels, kernel 3×3, padding 1 + ReLU + MaxPool 2×2.
  - **Conv Layer 2:** 32 → 64 channels, kernel 3×3, padding 1 + ReLU + MaxPool 2×2.

- **Classification (Fully Connected Layers):**
  - Flatten → Dense (128 units) + ReLU + Dropout (0.5) → Output (10 logits).

## 4. Kết quả thực nghiệm

Mô hình đạt được kết quả sau quá trình huấn luyện:

- **Độ chính xác (Accuracy):** **90.72%** trên tập Test.
- **Optimizer:** Adam (Learning Rate: 0.001).
- **Kỹ thuật tránh Overfitting:** Dropout (0.5) và Data Augmentation.

### Hiệu năng theo từng lớp (F1-Score)

- **Tốt nhất:** `Bag` (98.66%), `Trouser` (98.60%), `Sandal` (98.29%).
- **Thấp nhất:** `Shirt` (70.68%) – thường bị nhầm lẫn với `T-shirt/Top` và `Coat`.

### Hình ảnh minh họa


### Hình ảnh minh họa

#### 1. Đồ thị Loss

<p align="center">
  <img src="notebooks/results/figures/loss_curve.png" width="600" alt="Loss Curve">
</p>

#### 2. Đồ thị Accuracy

<p align="center">
  <img src="notebooks/results/figures/accuray_curve.png" width="600" alt="Accuracy Curve">
</p>

#### 3. Ma trận nhầm lẫn (Confusion Matrix)

<p align="center">
  <img src="notebooks/results/figures/confusion_matrix.png" width="650" alt="Confusion Matrix">
</p>

#### 4. Dự đoán thực tế

<p align="center">
  <img src="notebooks/results/figures/demo_predict.png" width="700" alt="Demo Predict">
</p>

## 5. Hướng dẫn cài đặt và chạy

1. **Cài đặt môi trường:**

   ```bash
   pip install -r requirements.txt
   ```

2. **Chạy dự án:**

   Mở file `notebooks/fashion_minist_classification.ipynb` bằng VS Code hoặc Jupyter Notebook và chạy tuần tự các cell.

## 6. Thành viên thực hiện

- **Võ Thành Đoàn** – Chuyên ngành Smart Logistics.
