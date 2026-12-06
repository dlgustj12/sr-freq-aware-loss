import torch.nn as nn
import torch.nn.functional as F


class SRCNN(nn.Module):
    """SRCNN 9-1-5 구조. LR을 bicubic으로 먼저 키운 뒤 3개 합성곱으로 보정한다."""

    def __init__(self, scale=4, channels=3):
        super().__init__()
        self.scale = scale
        self.conv1 = nn.Conv2d(channels, 64, kernel_size=9, padding=4)  # 특징 추출
        self.conv2 = nn.Conv2d(64, 32, kernel_size=1)                   # 비선형 매핑
        self.conv3 = nn.Conv2d(32, channels, kernel_size=5, padding=2)  # 복원

    def forward(self, lr):
        x = F.interpolate(lr, scale_factor=self.scale, mode='bicubic', align_corners=False)
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        return self.conv3(x)


def count_params(model):
    return sum(p.numel() for p in model.parameters())
