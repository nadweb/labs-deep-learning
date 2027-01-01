import torch


def predict(
    model,
    data_loader,
    device=None
):
    # Xác định thiết bị (GPU nếu khả dụng, ngược lại dùng CPU)
    if device is None:
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    model = model.to(device)
    model.eval()  # Chuyển model sang chế độ evaluation

    all_preds = []

    with torch.no_grad():  # Tắt tính toán gradient
        for X_batch, _ in data_loader:
            X_batch = X_batch.to(device)

            # Forward: lấy logits từ model
            logits = model(X_batch)

            # Chọn class có logit lớn nhất (0 hoặc 1)
            preds = logits.argmax(dim=1)

            # Chuyển prediction về CPU và thêm vào danh sách
            all_preds.extend(preds.cpu().numpy())

    return all_preds  # Trả về danh sách nhãn dự đoán