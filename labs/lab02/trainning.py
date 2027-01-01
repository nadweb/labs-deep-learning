
import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader


def train_model(
    model,
    train_dataset,
    val_dataset,
    optimizer_name="Adam",
    learning_rate=0.001,
    batch_size=32, # Mặc định sử dụng batch_size là 32  
    epochs=10,
    weight_decay=0.0,
    num_workers=0,
    device=None  #  Tên device sử dụng traiing 
):

    # Lựa chọn thiết bị huấn luyện
    if device is None:
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    model = model.to(device)

    # Khởi tạo DataLoader
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda")
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda")
    )

    # Khởi tạo hàm mất mát
    criterion = nn.CrossEntropyLoss()

    # Lựa chọn thuật toán tối ưu
    optimizer_name = optimizer_name.lower()

    # Lấy các tham số được phép huấn luyện
    trainable_params = [
        param for param in model.parameters()
        if param.requires_grad
    ]

    if not trainable_params:
        raise ValueError("Model không có tham số được phép huấn luyện.")

    if optimizer_name == "adam":
        optimizer = optim.Adam(
            trainable_params,
            lr=learning_rate,
            weight_decay=weight_decay
        )

    elif optimizer_name == "adamw":
        optimizer = optim.AdamW(
            trainable_params,
            lr=learning_rate,
            weight_decay=weight_decay
        )

    elif optimizer_name == "sgd":
        optimizer = optim.SGD(
            trainable_params,
            lr=learning_rate,
            momentum=0.9,
            weight_decay=weight_decay
        )

    else:
        raise ValueError(
            f"Thuật toán tối ưu không được hỗ trợ: {optimizer_name}"
        )

    # Lưu lịch sử huấn luyện
    history = {
        "train_loss": [],
        "val_loss": [],
        "train_accuracy": [],
        "val_accuracy": []
    }

    print(f"Thiết bị huấn luyện: {device}")
    print(f"Số lượng ảnh Train: {len(train_dataset)}")
    print(f"Số lượng ảnh Validation: {len(val_dataset)}")
    print(f"Thuật toán tối ưu: {optimizer_name}")
    print(f"Learning Rate: {learning_rate}")
    print(f"Batch Size: {batch_size}")
    print(f"Số Epoch: {epochs}")

    # Vòng lặp huấn luyện
    for epoch in range(epochs):

        # Giai đoạn huấn luyện
        model.train()

        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for images, labels in train_loader:

            images = images.to(device)
            labels = labels.to(device)

            # Xóa gradient cũ
            optimizer.zero_grad()

            # Lan truyền xuôi
            outputs = model(images)
            loss = criterion(outputs, labels)

            # Lan truyền ngược
            loss.backward()

            # Cập nhật trọng số
            optimizer.step()

            # Tính toán chỉ số huấn luyện
            train_loss += loss.item() * images.size(0)

            predictions = torch.argmax(outputs, dim=1)

            train_correct += (predictions == labels).sum().item()
            train_total += labels.size(0)

        train_loss /= train_total
        train_accuracy = train_correct / train_total

        # Giai đoạn đánh giá Validation
        model.eval()

        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():

            for images, labels in val_loader:

                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item() * images.size(0)

                predictions = torch.argmax(outputs, dim=1)

                val_correct += (predictions == labels).sum().item()
                val_total += labels.size(0)

        val_loss /= val_total
        val_accuracy = val_correct / val_total

        # Lưu kết quả từng Epoch
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_accuracy"].append(train_accuracy)
        history["val_accuracy"].append(val_accuracy)

        # Hiển thị kết quả
        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"| Train Loss: {train_loss:.4f} "
            f"| Train Accuracy: {train_accuracy:.4f} "
            f"| Val Loss: {val_loss:.4f} "
            f"| Val Accuracy: {val_accuracy:.4f}"
        )

    return model, history
