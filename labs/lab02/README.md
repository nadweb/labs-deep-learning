# Lab 2 — Pre-trained Neural Network Architectures (Practice 2, Chương 3)

## 1. Mục tiêu & Yêu cầu bài tập
Sử dụng bộ dữ liệu **CIFAR-10** (60.000 ảnh màu 10 lớp) và các mô hình pre-trained trong `torchvision.models` để hoàn thành 3 yêu cầu:
1. **Exercise 1:** Thử nghiệm và so sánh nhiều kiến trúc pre-trained khác nhau (`ResNet-18`, `VGG`, `DenseNet`...).
2. **Exercise 2:** Tinh chỉnh siêu tham số (`learning_rate`, `batch_size`, optimizer...) và đánh giá ảnh hưởng.
3. **Exercise 3:** Sử dụng **TensorBoard** để theo dõi quá trình huấn luyện (Loss, Accuracy, Model Graph, Sample Images).

## 2. Cấu hình thống nhất toàn nhóm (Giai đoạn 0)
*(Cấu hình thực tế đã chạy và kiểm chứng trên NVIDIA GeForce RTX 4050 Laptop GPU 6GB)*
* **Random Seed:** `42`
* **Chia tập dữ liệu:** Train `45.000` / Validation `5.000` (phân tầng đều 500 mẫu/lớp, tách transform chống rò rỉ) / Test `10.000`
* **Kích thước ảnh (`Resize`):** `128x128` (tối ưu tốc độ & VRAM 6GB cho cả ResNet, VGG và DenseNet)
* **Chuẩn hóa (`Normalize`):** ImageNet mean `(0.485, 0.456, 0.406)`, std `(0.229, 0.224, 0.225)`
* **Số Epochs mặc định:** `5` (Optimizer Baseline: `SGD(lr=0.001, momentum=0.9)`, `batch_size=64`)
* **Quy tắc đặt tên run TensorBoard:** `runs/<model>_<mode>_lr<val>_bs<val>`

## 3. Phân công công việc theo Exercise (4 thành viên)

| Thành viên | Chuyên ngành | Phần phụ trách (Slide 23) | Branch Git | Nhiệm vụ chi tiết | File phụ trách | Trạng thái |
| :--- | :--- | :--- | :--- | :--- | :--- | :---: |
| **Nguyễn Anh Duy** | Data Science & AI | **Baseline & Core Pipeline** *(Phần khó #1)* | `lab02/duy-baseline-core` | Xây khung dùng chung `src/data.py` (CIFAR-10 chia Train/Val/Test cố định seed, transforms, DataLoader GPU) và `src/engine.py` (vòng lặp train/eval GPU, 1-batch sanity check, lưu best checkpoint); chạy Baseline **ResNet-18** so sánh Freeze toàn bộ vs Fine-tune `layer4` + `fc`. | `src/data.py`, `src/engine.py`, `run_baseline.py`, `tests/test_core_pipeline.py`, `notebooks/00_baseline_resnet18.ipynb` | [DONE] |
| **Võ Thành Đoàn** | Smart logistics | **Exercise 1: Pre-trained Models** *(Phần khó #2)* | `lab02/doan-ex1-models` | Xây trọn vẹn `src/models.py` (load `ResNet`, `VGG`, `DenseNet`, tự động thay lớp cuối `fc` / `classifier[6]` / `classifier`, cơ chế freeze/unfreeze và đếm tham số); huấn luyện & so sánh **VGG16/VGG11_BN** và **DenseNet121** với Baseline **ResNet-18** trên CIFAR-10. | `src/models.py`, `notebooks/01_ex1_pretrained_models.ipynb`, `results/metrics.csv` | [TODO] |
| **Phan Lê Gia Bảo** | Smart logistics | **Exercise 2: Hyperparameter Tuning** | `lab02/bao-ex2-hyperparams` | Kế thừa khung `src/` từ Duy & Đoàn, giữ cố định 1 model chuẩn (`ResNet-18`) và chạy ma trận thay đổi từng siêu tham số: `learning_rate` (`0.01`, `0.001`, `0.0001`), `batch_size` (`32`, `64`, `128`), đối chứng `SGD` vs `Adam`; phân tích tốc độ hội tụ và overfitting. | `notebooks/02_ex2_hyperparameter_tuning.ipynb` | [TODO] |
| **Phạm Minh Trí** | Smart logistics | **Exercise 3: TensorBoard Monitoring** | `lab02/tri-ex3-tensorboard` | Xây module logging TensorBoard chuẩn (`src/tb_logger.py`: `SummaryWriter`, `add_scalar`, `add_graph`, `add_image`, `add_histogram`) theo Slide 13–15; gom `runs/` của Baseline + Ex1 + Ex2 lên cùng 1 phiên TensorBoard, chụp ảnh biểu đồ vào `results/figures/` và tổng hợp báo cáo. | `src/tb_logger.py`, `notebooks/03_ex3_tensorboard_monitoring.ipynb`, `results/figures/` | [TODO] |

## 4. Cấu trúc thư mục

```text
labs/lab02/
├── README.md
├── requirements.txt
├── run_baseline.py     # Script chạy Baseline ResNet-18 đa luồng (num_workers=2) trên Windows GPU
├── src/
│   ├── __init__.py
│   ├── data.py         # Nguyễn Anh Duy: tải & tiền xử lý CIFAR-10 chống rò rỉ (Dataset, DataLoader)
│   ├── models.py       # Võ Thành Đoàn: load ResNet/VGG/DenseNet, freeze/unfreeze, thay lớp cuối
│   ├── engine.py       # Nguyễn Anh Duy: train_one_epoch, validate/evaluate, 1-batch sanity check, checkpoint
│   └── tb_logger.py    # Phạm Minh Trí: SummaryWriter logging (scalars, graph, images, histograms)
├── tests/
│   └── test_core_pipeline.py               # Kiểm thử tự động data split, transforms, 1-batch gate & save/load
├── notebooks/
│   ├── 00_baseline_resnet18.ipynb          # Nguyễn Anh Duy (Core & Baseline — Dual Mode view/train)
│   ├── 01_ex1_pretrained_models.ipynb      # Võ Thành Đoàn (Exercise 1)
│   ├── 02_ex2_hyperparameter_tuning.ipynb  # Phan Lê Gia Bảo (Exercise 2)
│   └── 03_ex3_tensorboard_monitoring.ipynb # Phạm Minh Trí (Exercise 3)
└── results/
    ├── baseline_resnet18_summary.json      # Số liệu thực đo Baseline ResNet-18 (Freeze vs Fine-tune)
    ├── metrics.csv                         # Bảng tổng hợp kết quả tất cả các lần chạy
    └── figures/                            # Ảnh biểu đồ kết quả & TensorBoard
```

## 5. Cách chạy thực nghiệm & Mở TensorBoard (Local VS Code + GPU)

1. Kích hoạt môi trường ảo `.venv` ở thư mục gốc và chọn đúng kernel `.venv` trong VS Code.
2. Mở lần lượt các notebook trong `labs/lab02/notebooks/` để chạy các thực nghiệm.
3. Mở **TensorBoard** tại Terminal trong thư mục `labs/lab02`:
   ```powershell
   cd labs/lab02
   tensorboard --logdir=runs
   ```
   Sau đó truy cập `http://localhost:6006/` (hoặc mở tab TensorBoard ngay trong VS Code).

## 6. Tổng hợp kết quả thực nghiệm

### 6.1. So sánh Transfer Learning (Freeze) vs Fine-tuning (ResNet-18)
*(Thực đo trên NVIDIA GeForce RTX 4050 Laptop GPU | CIFAR-10 `128x128` | `SGD(lr=0.001, momentum=0.9)` | `batch_size=64` | `5 epochs` | 1-Batch Sanity Overfit Gate: `[PASS]` `2.3322 -> 0.0001`, `100.0%`)*

| Chiến lược | Lớp được train | Số tham số trainable | Thời gian/epoch TB (s) | Best Val Acc (%) | Test Loss (Reloaded) | Test Acc (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Freeze toàn bộ backbone | `fc` | `5,130` / `11,181,642` | `18.49` | `79.94` (Epoch 4) | `0.5967` | `80.10` |
| Fine-tune block cuối | `layer4` + `fc` | `8,398,858` / `11,181,642` | `23.91` | `90.50` (Epoch 5) | `0.2828` | `90.93` |

![ResNet-18 Baseline: Freeze vs Fine-tune](results/figures/baseline_resnet18_freeze_vs_finetune.png)

### 6.2. Exercise 1 — So sánh các Pre-trained Models
*(Cố định: `img_size = 128`, `lr = 0.001`, `batch_size = 64`, `epochs = 5`, chế độ Fine-tune block cuối)*

| Model | Tên lớp cuối đã thay | Tổng tham số | Tham số trainable | Thời gian/epoch (s) | Val Loss | Test Acc (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `ResNet-18` (Baseline) | `model.fc` | `11,181,642` | `8,398,858` | `23.91` | `0.2800` | `90.93` |
| `VGG16` / `VGG11_BN` | `model.classifier[6]` | `<điền>` | `<điền>` | `<điền>` | `<điền>` | `<điền>` |
| `DenseNet121` | `model.classifier` | `<điền>` | `<điền>` | `<điền>` | `<điền>` | `<điền>` |

### 6.3. Exercise 2 — Tinh chỉnh Hyperparameters
*(Cố định model: `<ResNet-18>`, `epochs = <...>`)*

| Run Name | Optimizer | Learning Rate | Batch Size | Train Loss cuối | Val Loss cuối | Test Acc (%) | Nhận xét |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `lr_0.01_bs64` | `<SGD/Adam>` | `0.01` | `64` | `<điền>` | `<điền>` | `<điền>` | `<vd: dao động/hội tụ nhanh>` |
| `lr_0.001_bs64` | `<SGD/Adam>` | `0.001` | `64` | `<điền>` | `<điền>` | `<điền>` | `<...>` |
| `lr_0.0001_bs64` | `<SGD/Adam>` | `0.0001` | `64` | `<điền>` | `<điền>` | `<điền>` | `<...>` |
| `lr_best_bs32` | `<SGD/Adam>` | `<best>` | `32` | `<điền>` | `<điền>` | `<điền>` | `<...>` |
| `lr_best_bs128` | `<SGD/Adam>` | `<best>` | `128` | `<điền>` | `<điền>` | `<điền>` | `<...>` |

### 6.4. Exercise 3 — Biểu đồ TensorBoard
*(Lưu ảnh chụp vào `results/figures/` rồi mở comment các dòng dưới đây)*
* **So sánh Train/Val Loss & Accuracy:**
  <!-- ![TensorBoard Scalars](results/figures/tensorboard_scalars.png) -->
* **Model Graph (`add_graph`):**
  <!-- ![Model Graph](results/figures/tensorboard_graph.png) -->
* **Ảnh mẫu CIFAR-10 (`add_image`):**
  <!-- ![Sample Images](results/figures/tensorboard_samples.png) -->

## 7. Nhật ký lỗi gặp phải & Bài học rút ra
* **Nghẽn cổ chai DataLoader trên Windows (`num_workers=0` vs `num_workers=2`):** Khi resize 45.000 ảnh CIFAR-10 bằng 1 luồng CPU (`num_workers=0`) ở `224x224`, tốc độ nạp chỉ đạt ~16.4s/100 batch (~2 phút/epoch riêng khâu nạp dữ liệu). Chuyển sang chạy script dưới `if __name__ == "__main__":` với `num_workers=2`, `persistent_workers=True` và `img_size=128` giúp rút xuống còn ~16–19s/epoch (sau epoch warmup) trên RTX 4050.
* **Chống rò rỉ Augmentation giữa Train và Validation:** Tạo 2 đối tượng `CIFAR10(train=True)` riêng biệt (1 bản gắn `train_transform` có `RandomHorizontalFlip`, 1 bản gắn `eval_transform` sạch) rồi dùng `Subset` phân tầng theo lớp (`seed=42`) thay vì gọi `random_split` trực tiếp trên 1 dataset chung.
* **Nhận xét Baseline ResNet-18:** Mở băng thêm `layer4` + `fc` (Fine-tune) nâng Test Accuracy từ **80.10%** lên **90.93%** (+10.83%) và giảm Test Loss từ `0.5967` xuống `0.2828` trong cùng 5 epochs, chỉ tốn thêm ~3 giây/epoch sau warmup. Freeze toàn bộ hội tụ nhanh nhưng sớm bão hòa quanh 80% do đặc trưng ImageNet cố định chưa tối ưu hoàn toàn cho ảnh CIFAR-10.

## 8. Checklist review chéo (Không Vibecode)
- [ ] Cả 4 thành viên đều có commit & PR được review trên GitHub.
- [ ] Đã kiểm tra `optimizer.zero_grad()`, `model.eval()`, `torch.no_grad()` đúng vị trí.
- [ ] Đã kiểm tra số tham số `requires_grad=True` khớp với chiến lược Freeze/Fine-tune.
- [ ] Không commit thư mục `data/`, file `.pth` hay file tạm lên repo.
- [ ] Cả 4 thành viên đều giải thích được kết quả trên biểu đồ TensorBoard.
