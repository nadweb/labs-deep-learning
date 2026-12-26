# Deep Learning Labs

Repository lưu trữ mã nguồn, kết quả thực nghiệm và báo cáo các bài thực hành (Practice/Lab) môn **Deep Learning** — Trường Đại học Giao thông Vận tải TP.HCM (GV: TS. Nguyễn Thị Khánh Tiên).

## 1. Thông tin nhóm (6 thành viên)

| STT | Họ và tên | MSSV | GitHub | Lab phụ trách | Nhiệm vụ chính |
| :---: | :--- | :--- | :--- | :---: | :--- |
| 1 | `<Tên thành viên 1>` | `<MSSV>` | `@<username-1>` | **Lab 1** | FashionMNIST Classification (PyTorch end-to-end) |
| 2 | `<Tên thành viên 2>` | `<MSSV>` | `@<username-2>` | **Lab 2** | Pipeline CIFAR-10, Training loop GPU & ResNet-18 (Freeze vs Fine-tune) |
| 3 | `<Tên thành viên 3>` | `<MSSV>` | `@<username-3>` | **Lab 2** | Exercise 1: Pre-trained VGG & DenseNet121, so sánh kiến trúc |
| 4 | `<Tên thành viên 4>` | `<MSSV>` | `@<username-4>` | **Lab 2** | Exercise 2 & 3: Hyperparameter Tuning & hệ thống TensorBoard |
| 5 | `<Tên thành viên 5>` | `<MSSV>` | `@<username-5>` | **Lab 3** | Exercise 1 (Sentiment Analysis) & Data/Tokenization cho Exercise 2 |
| 6 | `<Tên thành viên 6>` | `<MSSV>` | `@<username-6>` | **Lab 3** | Exercise 2: Fine-tuning & Evaluation với Hugging Face `Trainer` |

## 2. Danh sách các bài Lab

| Lab | Chương tương ứng | Chủ đề | Số thành viên | Thư mục & Báo cáo | Trạng thái |
| :---: | :--- | :--- | :---: | :--- | :---: |
| **Lab 1** | Chương 2 — Practice 1 | PyTorch FashionMNIST Classification | 1 thành viên (#1) | [labs/lab01](labs/lab01/README.md) | [TODO] |
| **Lab 2** | Chương 3 — Practice 2 | Pre-trained Models (ResNet, VGG, DenseNet) trên CIFAR-10 & TensorBoard | 3 thành viên (#2, #3, #4) | [labs/lab02](labs/lab02/README.md) | [IN_PROGRESS] |
| **Lab 3** | Chương 4 — Practice 3 | Hugging Face: Sentiment Analysis & Fine-tuning Binary Text Classification | 2 thành viên (#5, #6) | [labs/lab03](labs/lab03/README.md) | [TODO] |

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
