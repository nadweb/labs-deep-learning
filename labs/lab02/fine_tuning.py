"""Lab 2 · TV3. Tinh chỉnh lớp phân loại của ba mô hình Cats vs Dogs."""
from pathlib import Path
import copy

import matplotlib.pyplot as plt
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.tensorboard import SummaryWriter
from torchvision import datasets, transforms

from models import ResNet18Model, VGG16Model, DenseNet121Model
from trainning import train_model   # Tên file thực tế của TV2 trên nhánh lab02

ROOT = Path(__file__).resolve().parent
MODELS = {"resnet18": ResNet18Model, "vgg16": VGG16Model, "densenet121": DenseNet121Model}
SEED = 101
SIZE = 160


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def read_data(data_dir, out):
    """Đọc dữ liệu sau notebook 01. Chỉ ghi tên file test để đối chiếu với TV4."""
    transform = transforms.Compose([
        transforms.Resize((SIZE, SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    parts = {}
    rows = []
    for split, n in [("train", 1000), ("validation", 250), ("test", 250)]:
        dataset = datasets.ImageFolder(data_dir / split, transform=transform)
        if dataset.classes != ["cats", "dogs"] or any(dataset.targets.count(i) != n for i in (0, 1)):
            raise ValueError(f"Kiểm tra lại {split}. Cần {n} ảnh mỗi lớp. Không chia lại trên bộ đã chia.")
        for path, label in dataset.samples:
            rows.append((split, dataset.classes[label], Path(path).name))
        parts[split] = dataset
    files = pd.DataFrame(rows, columns=["split", "class", "filename"])
    if files.duplicated(["class", "filename"]).any():
        raise ValueError("Phát hiện tên ảnh trùng giữa các tập.")
    out.mkdir(parents=True, exist_ok=True)
    if (out / "split.csv").exists():
        if not files.equals(pd.read_csv(out / "split.csv")):
            raise ValueError("Tập ảnh khác lần trước. Hãy dùng tên lần chạy mới.")
    else:
        files.to_csv(out / "split.csv", index=False)
    return parts["train"], parts["validation"]


def get_head(net, name):
    if name == "resnet18":
        return net.model.fc
    if name == "vgg16":
        return net.model.classifier[6]
    return net.model.classifier


def prepare(name, train, val, device):
    """Kiểm tra một batch rồi lưu đặc trưng của phần mạng đã đóng băng."""
    torch.manual_seed(SEED)
    net = MODELS[name]().to(device).eval()
    head = get_head(net, name)
    trainable = [p for p in net.parameters() if p.requires_grad]
    assert {id(p) for p in trainable} == {id(p) for p in head.parameters()}
    x, y = next(iter(DataLoader(train, batch_size=4)))
    with torch.no_grad():
        logits = net(x.to(device))
        assert logits.shape == (4, 2) and torch.isfinite(logits).all()
        assert torch.isfinite(nn.functional.cross_entropy(logits, y.to(device)))

    # Thay đúng lớp cuối bằng Identity để lấy vector đầu vào của lớp đó.
    if name == "resnet18":
        net.model.fc = nn.Identity()
    elif name == "vgg16":
        net.model.classifier[6] = nn.Identity()
    else:
        net.model.classifier = nn.Identity()

    def extract(dataset):
        vectors, labels = [], []
        with torch.no_grad():
            for images, targets in DataLoader(dataset, batch_size=16):
                vectors.append(net(images.to(device)).cpu())
                labels.append(targets)
        return TensorDataset(torch.cat(vectors), torch.cat(labels))

    train_features, val_features = extract(train), extract(val)
    with torch.no_grad():
        reconstructed = head(train_features.tensors[0][:4].to(device))
        torch.testing.assert_close(reconstructed, logits, rtol=1e-3, atol=1e-4)
    return head.cpu(), train_features, val_features


# Mỗi dòng sau gốc thay đúng một yếu tố. So sánh cả số epoch từ 1 đến 6.
CONFIGS = [
    # optimizer, learning rate, batch size, weight decay
    ("Adam", 0.001,  32, 0.0),
    ("Adam", 0.0001, 32, 0.0),
    ("Adam", 0.01,   32, 0.0),
    ("Adam", 0.001,  16, 0.0),
    ("SGD",  0.001,  32, 0.0),
    ("Adam", 0.001,  32, 0.001),
]
METRICS = ["train_loss", "val_loss", "train_accuracy", "val_accuracy"]


def log_epoch(writer, row):
    for key in METRICS:
        writer.add_scalar(key, row[key], row["epoch"])
    writer.flush()


def tune(name, head, train, val, device, run):
    """Gọi đúng vòng lặp TV2 cho từng cấu hình, luôn bắt đầu từ cùng trọng số."""
    rows = []
    for i, (opt, lr, bs, wd) in enumerate(CONFIGS, 1):
        config = dict(optimizer_name=opt, learning_rate=lr, batch_size=bs, weight_decay=wd)
        torch.manual_seed(SEED)
        _, history = train_model(copy.deepcopy(head), train, val, device=device,
                                 epochs=6, **config)
        with SummaryWriter(str(ROOT / "runs" / run / name / f"trial_{i}")) as writer:
            writer.add_text("config", str(config))
            for j in range(6):
                row = dict(trial=i, epoch=j+1, **config)
                row.update({key: history[key][j] for key in METRICS})
                log_epoch(writer, row)
                rows.append(row)
    table = pd.DataFrame(rows)
    if not torch.isfinite(torch.tensor(table[METRICS].values)).all():
        raise ValueError("Loss hoặc accuracy không hữu hạn. Hãy kiểm tra cấu hình.")
    folder = ROOT / "training_history" / run
    table.to_csv(folder / f"{name}_trials.csv", index=False)
    # Ưu tiên accuracy cao, sau đó loss thấp, rồi số epoch ít hơn.
    ranked = table.sort_values(["val_accuracy", "val_loss", "epoch"],
                               ascending=[False, True, True])
    return ranked.drop_duplicates("trial").reset_index(drop=True)


def final_train(name, head, train, val, choice, device, run):
    """Huấn luyện lại từ đầu và ghi checkpoint ngay khi validation tốt hơn."""
    folder = ROOT / "training_history" / run
    for dest in ["checkpoints", "saved_models", "results/learning_curves"]:
        (ROOT / dest / run).mkdir(parents=True, exist_ok=True)

    torch.manual_seed(SEED)
    layer = copy.deepcopy(head).to(device)
    bs = int(choice["batch_size"])
    train_loader = DataLoader(train, batch_size=bs, shuffle=True)
    val_loader = DataLoader(val, batch_size=bs, shuffle=False)
    args = dict(lr=choice["learning_rate"], weight_decay=choice["weight_decay"])
    if choice["optimizer_name"] == "SGD":
        optimizer = torch.optim.SGD(layer.parameters(), momentum=0.9, **args)
    else:
        optimizer = torch.optim.Adam(layer.parameters(), **args)

    rows = []
    checkpoint = ROOT / "checkpoints" / run / f"{name}_best.pt"
    best_score = None
    with SummaryWriter(str(ROOT / "runs" / run / name / "final")) as writer:
        writer.add_text("config", str(choice))
        for epoch in range(1, int(choice["epoch"]) + 1):
            row = {"epoch": epoch}
            for phase, loader in [("train", train_loader), ("val", val_loader)]:
                training = phase == "train"
                layer.train(training)
                total_loss, correct = 0.0, 0
                with torch.set_grad_enabled(training):
                    for x, y in loader:
                        x, y = x.to(device), y.to(device)
                        if training:
                            optimizer.zero_grad()
                        logits = layer(x)
                        loss = nn.functional.cross_entropy(logits, y)
                        if training:
                            loss.backward()
                            optimizer.step()
                        total_loss += loss.item() * len(y)
                        correct += (logits.argmax(1) == y).sum().item()
                row[phase + "_loss"] = total_loss / len(loader.dataset)
                row[phase + "_accuracy"] = correct / len(loader.dataset)
            if not all(torch.isfinite(torch.tensor(v)) for v in row.values()):
                raise ValueError("Chỉ số không hữu hạn.")
            log_epoch(writer, row)
            rows.append(row)
            print(name, epoch, "val_accuracy =", row["val_accuracy"])
            score = (row["val_accuracy"], -row["val_loss"])
            if best_score is None or score > best_score:
                best_score = score
                # Phần còn lại dùng nguyên weights mặc định của Torchvision.
                torch.save({"name": name, "config": choice, "metrics": row,
                            "head": layer.state_dict(), "optimizer": optimizer.state_dict(),
                            "classes": ["cats", "dogs"], "image_size": SIZE, "seed": SEED},
                           checkpoint)
    history = pd.DataFrame(rows)
    history.to_csv(folder / f"{name}_final.csv", index=False)
    best = torch.load(checkpoint, map_location="cpu", weights_only=True)
    restore_model(name, run)
    plot_curves(name, history, run)
    return best["metrics"]


def plot_curves(name, history, run):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
    for ax, metric in zip(axes, ["loss", "accuracy"]):
        for phase, color in [("train", "#2255A4"), ("val", "#BD4511")]:
            ax.plot(history.epoch, history[f"{phase}_{metric}"], "o-", color=color,
                    label="Train" if phase == "train" else "Validation")
        ax.set(xlabel="Epoch", ylabel=metric.capitalize(), xticks=history.epoch)
        ax.grid(alpha=0.18)
        ax.legend()
    fig.suptitle(f"{name}  |  Cats vs Dogs", fontweight="bold")
    fig.savefig(ROOT / "results/learning_curves" / run / f"{name}.png", dpi=150)
    plt.close(fig)


def restore_model(name, run):
    """Ghép lớp đã học với trọng số gốc rồi lưu đầy đủ state_dict cho TV4."""
    path = ROOT / "checkpoints" / run / f"{name}_best.pt"
    saved = torch.load(path, map_location="cpu", weights_only=True)
    assert saved["name"] == name and saved["classes"] == ["cats", "dogs"]
    net = MODELS[name]().eval()
    get_head(net, name).load_state_dict(saved["head"])
    folder = ROOT / "saved_models" / run
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), folder / f"{name}.pt")


def check_batch(head, features):
    """Thử cập nhật một batch trên bản sao, không tác động vào các lần train."""
    layer = copy.deepcopy(head)
    x, y = features.tensors
    assert set(y.tolist()) == {0, 1} and torch.isfinite(x).all()
    # Dùng cả hai nhãn vì ImageFolder sắp ảnh theo tên lớp.
    ids = torch.cat([torch.where(y == i)[0][:4] for i in [0, 1]])
    optimizer = torch.optim.SGD(layer.parameters(), lr=0.001)
    optimizer.zero_grad()
    loss = nn.functional.cross_entropy(layer(x[ids]), y[ids])
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(layer.weight.grad).all()
    optimizer.step()
    assert not torch.equal(layer.weight, head.weight)
    print("Kiểm tra một batch đạt. Loss ban đầu:", round(loss.item(), 4))
