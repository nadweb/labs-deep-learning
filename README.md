# Deep Learning Labs

Repository lưu trữ mã nguồn, kết quả thực nghiệm và báo cáo các bài thực hành (Practice/Lab) môn **Deep Learning** — Trường Đại học Giao thông Vận tải TP.HCM (GV: TS. Nguyễn Thị Khánh Tiên).

## 1. Thông tin nhóm (6 thành viên)

| STT | Họ và tên | Chuyên ngành | Nhiệm vụ chính | Đầu việc cụ thể |
| :---: | :--- | :--- | :---: | :--- |
| 1 | Võ Thành Đoàn | Smart logistics | **Lab 1 & Lab 2** | **Lab 1:** Toàn bộ pipeline FashionMNIST bằng PyTorch.<br>**Lab 2 — Exercise 1 (Phần khó #2):** Xây `src/models.py` (load `ResNet`, `VGG`, `DenseNet`, thay lớp cuối & Freeze/Unfreeze), chạy và so sánh `VGG` & `DenseNet121` với Baseline trên CIFAR-10. |
| 2 | Nguyễn Anh Duy | Data Science & AI | **Lab 2** | **Lab 2 — Core Pipeline & Baseline (Phần khó #1):** Xây `src/data.py` (CIFAR-10 chống rò rỉ dữ liệu), `src/engine.py` (train/eval GPU, 1-batch sanity check, lưu checkpoint) và chạy Baseline `ResNet-18` (Freeze vs Fine-tune `layer4` + `fc`). |
| 3 | Phan Lê Gia Bảo | Smart logistics | **Lab 2** | **Lab 2 — Exercise 2 (Hyperparameter Tuning):** Dùng khung `src/` chạy ma trận tinh chỉnh `learning_rate` (`0.01`, `0.001`, `0.0001`), `batch_size` (`32`, `64`, `128`) và `SGD` vs `Adam` trên 1 model cố định; lập bảng so sánh & phân tích hội tụ. |
| 4 | Phạm Minh Trí | Smart logistics | **Lab 2** | **Lab 2 — Exercise 3 (TensorBoard Monitoring):** Xây `src/tb_logger.py` (`SummaryWriter`, `add_scalar`, `add_graph`, `add_image`, `add_histogram`), gom `runs/` của cả 4 người lên TensorBoard, chụp biểu đồ vào `results/figures/` và hoàn thiện báo cáo. |
| 5 | Trần Quốc Vương | OTS | **Lab 3** | Hoàn thành Exercise 1 (Sentiment Analysis với Hugging Face) và xây pipeline tải dữ liệu, tokenization (`src/preprocess.py`) cho Exercise 2. |
| 6 | Nguyễn Ngọc Việt Anh | Smart logistics | **Lab 3** | Hoàn thành Exercise 2: fine-tuning mô hình pre-trained (`distilbert-base-uncased`) với `TrainingArguments` + `Trainer`, đánh giá Accuracy/F1 và phân tích lỗi dự đoán. |

## 2. Danh sách các bài Lab

| Lab | Chương tương ứng | Chủ đề | Phụ trách | Thư mục & Báo cáo | Trạng thái |
| :---: | :--- | :--- | :--- | :--- | :---: |
| **Lab 1** | Chương 2 — Practice 1 | PyTorch FashionMNIST Classification | Võ Thành Đoàn | [labs/lab01](labs/lab01/README.md) | [TODO] |
| **Lab 2** | Chương 3 — Practice 2 | Pre-trained Models (ResNet, VGG, DenseNet) trên CIFAR-10 & TensorBoard | Nguyễn Anh Duy, Phan Lê Gia Bảo, Võ Thành Đoàn, Phạm Minh Trí | [labs/lab02](labs/lab02/README.md) | [TODO] |
| **Lab 3** | Chương 4 — Practice 3 | Hugging Face: Sentiment Analysis & Fine-tuning Binary Text Classification | Trần Quốc Vương, Nguyễn Ngọc Việt Anh | [labs/lab03](labs/lab03/README.md) | [TODO] |

## 3. Cấu trúc dự án

```text
labs-deep-learning/
├── .gitignore
├── README.md
├── requirements.txt
└── labs/
    ├── README.md           # Tổng quan 3 bài lab (Profile B — Monorepo)
    ├── lab01/              # Practice 1 (Chương 2)
    │   ├── README.md
    │   ├── requirements.txt
    │   ├── src/            # Các module .py dùng chung
    │   ├── notebooks/      # Các file .ipynb thực nghiệm
    │   └── results/
    │       └── figures/    # Biểu đồ, ảnh kết quả lưu lên GitHub
    ├── lab02/              # Practice 2 (Chương 3)
    └── lab03/              # Practice 3 (Chương 4)
```

## 4. Hướng dẫn cài đặt môi trường (Local VS Code + GPU Windows)

Mỗi thành viên tự thiết lập môi trường trên máy cá nhân:

```powershell
# 1. Clone repo về máy
git clone https://github.com/nadweb/labs-deep-learning.git
cd labs-deep-learning

# 2. Tạo và kích hoạt môi trường ảo Python
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Cài PyTorch hỗ trợ GPU (chọn đúng bản CUDA tại https://pytorch.org/get-started/locally/)
# Ví dụ với CUDA 12.4:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 4. Cài thư viện nền L0 ở gốc và thư viện của Lab bạn phụ trách
pip install -r requirements.txt
pip install -r labs/lab02/requirements.txt   # đổi thành lab01 hoặc lab03 tùy nhiệm vụ

# 5. Kiểm tra GPU đã nhận chưa (phải in ra True và tên card NVIDIA)
python -c "import torch; print('CUDA:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

> **Lưu ý trên VS Code:** Chọn Python Interpreter là `.venv\Scripts\python.exe` cho cả file `.py` và kernel của Jupyter Notebook (`.ipynb`).

## 5. Quy tắc làm việc nhóm trên GitHub (Không Vibecode)

* **Tự hiểu và tự viết code:** Không copy-paste code sinh tự động nguyên file; tham khảo slide bài giảng và tài liệu chính thức của PyTorch/Hugging Face.
* **Mỗi người 1 branch:** Không commit trực tiếp lên `main` khi đang thử nghiệm. Quy tắc đặt tên nhánh: `<lab>/<ten-thanh-vien>-<noi-dung>` (ví dụ: `lab02/memberA-resnet`).
* **Commit nhỏ, rõ nghĩa:**
  * `feat(lab02): ...` — thêm tính năng/thí nghiệm mới
  * `fix(lab02): ...` — sửa lỗi
  * `docs(lab02): ...` — cập nhật README, bảng số liệu, ảnh biểu đồ
* **Pull Request & Review chéo:** Trước khi merge vào `main`, tạo PR và nhờ ít nhất 1 thành viên khác đọc code, chạy kiểm tra và để lại nhận xét.
* **Không push file rác/file nặng:** Dữ liệu (`data/`), trọng số (`.pth`), log nặng (`runs/`) đã được chặn trong `.gitignore`. Chỉ commit code sạch, file `metrics.csv` và ảnh kết quả trong `results/figures/`.
