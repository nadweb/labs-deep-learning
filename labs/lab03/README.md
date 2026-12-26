# Lab 3 — Get Started with Hugging Face (Practice 3, Chương 4)

## 1. Mục tiêu & Yêu cầu bài tập (Slide 25, Chương 4)
1. **Exercise 1 — Sentiment Analysis with Hugging Face:**
   * Cài đặt thư viện `transformers`.
   * Dùng mô hình phân tích cảm xúc pre-trained từ Hugging Face Hub.
   * Tokenize câu mẫu và thực hiện phân tích cảm xúc (hiểu rõ cả cách dùng `pipeline` lẫn bước thủ công `AutoTokenizer` + `AutoModelForSequenceClassification`).
2. **Exercise 2 — Fine-tuning a Pretrained Model for Binary Text Classification:**
   * Cài đặt `transformers`, `datasets`, `evaluate` (và `accelerate`).
   * Tải bộ dữ liệu phân loại văn bản nhị phân (vd: `imdb` hoặc `glue/sst2`).
   * Tải pre-trained model và tokenizer tương ứng (vd: `distilbert-base-uncased`).
   * Tiền xử lý (tokenize, truncation, padding) dataset cho phù hợp với model.
   * Khai báo `TrainingArguments`, tạo đối tượng `Trainer` để fine-tune và đánh giá mô hình.

## 2. Phân công công việc (2 thành viên — Cân bằng khối lượng)

| Thành viên | Branch Git | Nhiệm vụ chính | File phụ trách | Trạng thái |
| :--- | :--- | :--- | :--- | :---: |
| **Thành viên 1** (`<Tên>`) | `lab03/<ten1>-sentiment-data` | • Làm trọn vẹn **Exercise 1**: Sentiment Analysis (cả `pipeline` và tokenize/inference thủ công trên nhiều câu mẫu).<br>• Làm phần **Data & Preprocessing của Exercise 2**: tải dataset nhị phân (`imdb` hoặc `sst2`), thống kê độ dài/nhãn, viết hàm tokenize + `dataset.map()` + `DataCollatorWithPadding` chuẩn cho Thành viên 2 dùng. | `notebooks/01_sentiment_analysis.ipynb`, `src/preprocess.py` | [TODO] |
| **Thành viên 2** (`<Tên>`) | `lab03/<ten2>-finetune-eval` | • Làm phần **Fine-tuning & Evaluation của Exercise 2**: load model (`AutoModelForSequenceClassification`, `num_labels=2`), viết `compute_metrics` bằng `evaluate` (`accuracy`, `f1`), cấu hình `TrainingArguments` + `Trainer`, fine-tune trên GPU local (`fp16=True`), đánh giá trước vs sau fine-tune và phân tích mẫu dự đoán sai. | `src/train_eval.py`, `notebooks/02_finetune_binary_classification.ipynb`, `results/figures/` | [TODO] |

> **Phối hợp 2 người:** Thống nhất trước tên `model_checkpoint` (gợi ý `distilbert-base-uncased` cho nhẹ VRAM GPU local), tên `dataset` và `max_length` (vd `256` hoặc `512`) ngay từ đầu để `src/preprocess.py` khớp 100% với `src/train_eval.py`.

## 3. Cấu trúc thư mục

```text
labs/lab03/
├── README.md
├── src/
│   ├── preprocess.py   # Thành viên 1: tải dataset, tokenize, tạo data collator
│   └── train_eval.py   # Thành viên 2: compute_metrics, cấu hình Trainer & đánh giá
├── notebooks/
│   ├── 01_sentiment_analysis.ipynb               # Exercise 1 (Thành viên 1)
│   └── 02_finetune_binary_classification.ipynb   # Exercise 2 (Thành viên 2)
└── results/
    └── figures/        # Đồ thị train/eval loss, confusion matrix, ví dụ dự đoán
```

## 4. Thư viện cho Lab 3 (Local VS Code + GPU)

Toàn bộ thư viện Hugging Face (`transformers`, `datasets`, `evaluate`, `accelerate`, `sentencepiece`) đã được khai báo trong [requirements.txt](requirements.txt) của riêng Lab 3. Sau khi cài PyTorch bản CUDA ở thư mục gốc, chạy:

```powershell
pip install -r labs/lab03/requirements.txt
```

## 5. Kết quả thực nghiệm

### 5.1. Exercise 1 — Sentiment Analysis trên câu mẫu
* **Pre-trained model sử dụng:** `<vd: distilbert-base-uncased-finetuned-sst-2-english>`

| Câu đầu vào | Nhãn dự đoán | Độ tin cậy (Score) | Nhận xét |
| :--- | :---: | :---: | :--- |
| `<Câu tích cực mẫu>` | `POSITIVE` | `<điền>` | `<...>` |
| `<Câu tiêu cực mẫu>` | `NEGATIVE` | `<điền>` | `<...>` |
| `<Câu khó / mỉa mai>` | `<...>` | `<điền>` | `<...>` |

### 5.2. Exercise 2 — Fine-tuning Binary Text Classification
* **Dataset:** `<vd: imdb / glue (sst2)>` (Số mẫu train/val/test: `<điền>`)
* **Pre-trained model:** `<vd: distilbert-base-uncased>`

| Giai đoạn / Cấu hình | Learning Rate | Batch Size | Epochs | Eval Loss | Eval Accuracy (%) | Eval F1 (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Trước khi fine-tune (Zero-shot / Baseline) | — | `16` | `0` | `<điền>` | `<điền>` | `<điền>` |
| Sau khi fine-tune (Run 1) | `2e-5` | `16` | `3` | `<điền>` | `<điền>` | `<điền>` |
| Thử nghiệm thêm (nếu có) | `<...>` | `<...>` | `<...>` | `<điền>` | `<điền>` | `<điền>` |

### Hình ảnh minh họa
*(Lưu ảnh vào `results/figures/` rồi mở comment các dòng dưới đây)*
* **Đồ thị Loss / Accuracy theo epoch:**
  <!-- ![Training Curve](results/figures/lab03_training_curve.png) -->
* **Confusion Matrix:**
  <!-- ![Confusion Matrix](results/figures/lab03_confusion_matrix.png) -->

## 6. Nhật ký lỗi & Nhận xét
* `<Ghi các lỗi gặp phải: hết VRAM khi max_length=512 -> giảm batch_size hoặc bật fp16=True; phân tích một số câu model phân loại nhầm>`

## 7. Checklist review chéo (Không Vibecode)
- [ ] Cả 2 thành viên đều có commit nhỏ rõ ràng và review PR chéo cho nhau.
- [ ] Hiểu rõ output của tokenizer (`input_ids`, `attention_mask`) và lý do cần `truncation=True` + `DataCollatorWithPadding`.
- [ ] Không commit thư mục checkpoint `trainer_output/` hay file trọng số `.safetensors`/`.bin` lên GitHub.
- [ ] Đã kiểm tra hiệu năng mô hình trên tập Test sau khi fine-tune.
