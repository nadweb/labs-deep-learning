import torch.nn as nn
from torchvision import models


class VGG16Model(nn.Module):
    """VGG-16 (Feature Extraction): đóng băng toàn bộ backbone + classifier[0..5], chỉ train classifier[6]."""

    def __init__(self, num_classes: int = 2, pretrained: bool = True):
        super().__init__()

        # Load trọng số pretrained từ ImageNet
        weights = models.VGG16_Weights.DEFAULT if pretrained else None
        self.model = models.vgg16(weights=weights)

        # Đóng băng toàn bộ backbone và các lớp FC cũ trước khi thay head
        self.freeze_backbone()

        # CHỈ thay lớp cuối classifier[6] (mặc định có requires_grad=True)
        in_features = self.model.classifier[6].in_features
        self.model.classifier[6] = nn.Linear(in_features, num_classes)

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