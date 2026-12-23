import torch
import torch.nn as nn
from torchvision import models


class PointPredictor(nn.Module):
    def __init__(self, max_points: int = 18):
        super().__init__()
        self.backbone = models.resnet18(weights='IMAGENET1K_V1')
        self.backbone.fc = nn.Identity()
        self.fc = nn.Sequential(
            nn.Linear(512, 512), nn.ReLU(),
            nn.Linear(512, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 2 * max_points)
        )

    def forward(self, x):
        x = self.backbone(x)
        return self.fc(x).view(-1, 2)   # (P,2)
