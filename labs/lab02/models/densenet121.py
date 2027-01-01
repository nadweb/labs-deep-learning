import torch.nn as nn
from torchvision import models


class DenseNet121Model(nn.Module):
    """DenseNet-121 (Feature Extraction): đóng băng toàn bộ backbone, chỉ train head."""

    def __init__(self, num_classes: int = 2, pretrained: bool = True):
        super().__init__()

        # Load trọng số pretrained từ ImageNet
        weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
        self.model = models.densenet121(weights=weights)

        # Đóng băng toàn bộ backbone trước khi thay head
        self.freeze_backbone()

        # Thay lớp phân loại cuối (mặc định có requires_grad=True)
        in_features = self.model.classifier.in_features
        self.model.classifier = nn.Linear(in_features, num_classes)

    def freeze_backbone(self):
        """Đóng băng toàn bộ trọng số của model."""
        for param in self.model.parameters():
            param.requires_grad = False

    def count_parameters(self) -> dict:
        """Thống kê số tham số tổng, được train (head) và bị đóng băng (backbone)."""
        total = sum(p.numel() for p in self.model.parameters())
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable, "frozen": total - trainable}

    def forward(self, x):
        return self.model(x)