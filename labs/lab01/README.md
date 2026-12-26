# Lab 1 — PyTorch FashionMNIST Classification (Practice 1, Chương 2)

## 1. Mục tiêu
* Làm quen quy trình đầy đủ trong PyTorch: Tensors, `Dataset`/`DataLoader`, `Transforms`, xây dựng mạng Neural Network (`nn.Module`), Autograd, Optimization Loop, Save & Load model.
* Phân loại ảnh quần áo trên tập dữ liệu **FashionMNIST** (10 lớp, ảnh xám 28×28).
* Thực hiện đầy đủ 3 yêu cầu trong mục **Tasks (Slide 19, Chương 2)**:
  1. Thử nghiệm thay đổi kiến trúc mạng và siêu tham số (hyperparameters).
  2. Trực quan hóa đồ thị Loss (và Accuracy).
  3. Hiển thị ảnh dự đoán so với nhãn thực tế (Predicted vs Actual).

## 2. Phân công công việc (1 thành viên)

| Thành viên | Chuyên ngành | Branch Git | Nhiệm vụ | File phụ trách | Trạng thái |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **Võ Thành Đoàn** | Smart logistics | `lab01/doan-fashionmnist` | Thực hiện toàn bộ pipeline FashionMNIST: load data & transforms, xây mạng `nn.Module`, vòng lặp train/eval, save/load model, thử nghiệm hyperparameter, vẽ đồ thị loss & ảnh dự đoán. | `src/data.py`, `src/model.py`, `notebooks/01_fashionmnist_classification.ipynb`, `results/figures/` | [TODO] |

> **Review chéo (Không Vibecode):** Sau khi hoàn thành, tạo Pull Request vào `main` để 1 thành viên khác trong nhóm đọc code, kiểm tra kết quả và review trước khi merge.

## 3. Cấu trúc thư mục

```text
labs/lab01/
├── README.md
├── src/
│   ├── data.py         # Tải FashionMNIST, transforms, chia train/val/test DataLoader
│   └── model.py        # Định nghĩa kiến trúc Neural Network (nn.Module)
├── notebooks/
│   └── 01_fashionmnist_classification.ipynb  # Train, thử nghiệm, save/load, vẽ biểu đồ
└── results/
    └── figures/        # Đồ thị loss và ảnh predicted vs actual
```

## 4. Cách chạy lại thực nghiệm (Local VS Code + GPU)

```powershell
# Từ thư mục gốc labs-deep-learning (đã kích hoạt .venv)
cd labs/lab01
# Mở notebooks/01_fashionmnist_classification.ipynb trong VS Code (chọn kernel .venv) và chạy tuần tự các cell
```

## 5. Kết quả thực nghiệm

| Thí nghiệm | Kiến trúc mạng | Optimizer | Learning Rate | Batch Size | Epochs | Test Accuracy (%) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| Exp 1 (Baseline) | `<vd: MLP 784->256->128->10>` | `<SGD/Adam>` | `0.001` | `64` | `10` | `<điền sau>` |
| Exp 2 (Đổi kiến trúc / LR) | `<vd: thêm Dropout / CNN 2 conv>` | `<Adam>` | `0.001` | `64` | `10` | `<điền sau>` |
| Exp 3 (Save & Load kiểm chứng) | Load lại từ `model.pth` | — | — | — | — | `<khớp Exp tốt nhất>` |

### Hình ảnh minh họa
*(Lưu ảnh vào `results/figures/` rồi mở comment các dòng dưới đây)*
* **Đồ thị Training/Validation Loss:**
  <!-- ![Loss Curve](results/figures/loss_curve.png) -->
* **Ảnh Predicted vs Actual:**
  <!-- ![Predicted vs Actual](results/figures/predicted_vs_actual.png) -->

## 6. Nhật ký lỗi & Nhận xét
* `<Ghi nhận xét về độ chính xác, các lớp dễ bị nhầm lẫn (vd: Shirt vs T-shirt/Coat), lỗi gặp phải khi tự code và cách khắc phục>`

## 7. Checklist tự kiểm tra (Không Vibecode)
- [ ] Đã kiểm tra `model.eval()` và `torch.no_grad()` khi đánh giá tập Test.
- [ ] Đã chứng minh Save (`torch.save(model.state_dict(), ...)`) và Load lại model cho ra đúng Accuracy.
- [ ] Có ít nhất 2 cấu hình kiến trúc/hyperparameter để so sánh.
- [ ] PR đã được ít nhất 1 thành viên khác review trước khi merge vào `main`.
