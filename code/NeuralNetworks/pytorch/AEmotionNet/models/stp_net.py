import torch
import torch.nn as nn
import torch.nn.functional as F

from pytorch.common.losses import *


class FeatureExtractor(nn.Module):
    def __init__(self, submodule, extracted_layers):
        super().__init__()
        self.submodule = submodule
        self.extracted_layers = extracted_layers

    def forward(self, data):
        x = data
        for name, module in self.submodule._modules.items():
            if len(module._modules.items()) != 0:
                for name2, module2 in module._modules.items():
                    x = module2(x)
            else:
                x = module(x)
        return x


class MaskedStatsPooling(nn.Module):
    """Mean and standard deviation along the time axis.

    The input is (B, C, F, T) and the mask is (B, T). Zero-padded frames
    produced by BatchDiskReader are excluded from the statistics.
    """

    def __init__(self, eps=1e-5, use_std=True):
        super().__init__()
        self.eps = eps
        self.use_std = use_std

    def forward(self, x, mask):
        mask = mask[:, None, None, :].float()
        denom = mask.sum(dim=3, keepdim=True).clamp(min=1.0)
        mean = (x * mask).sum(dim=3, keepdim=True) / denom
        # Checkpoints saved before the pooling ablation have no use_std field.
        if not getattr(self, "use_std", True):
            return mean
        var = (((x - mean) ** 2) * mask).sum(dim=3, keepdim=True) / denom
        std = torch.sqrt(var + self.eps)
        return torch.cat([mean, std], dim=1)


class STPNet(nn.Module):
    """Compact 2D CNN with statistical pooling for variable-length spectrograms.

    Input shape is (B, 1, 80, T) (or (B, 80, T), the channel is added inside).
    Four convolution blocks reduce the frequency axis from 80 to 5. The time
    axis has variable length, so it is replaced by mean and standard deviation
    statistics before the fully connected layers.
    """

    def __init__(self, num_classes, depth, pooling="stats"):
        super().__init__()
        self.depth = depth
        self.pooling = pooling
        self.use_std = pooling != "mean"

        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.pool = MaskedStatsPooling(use_std=self.use_std)
        pool_factor = 2 if self.use_std else 1
        self.classifier = nn.Sequential(
            nn.Linear(128 * 5 * pool_factor, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes),
        )

    def forward(self, data):
        if data.dim() == 3:
            data = data.unsqueeze(1)
        if data.dim() != 4:
            raise ValueError(
                "STPNet expects a spectrogram with shape (B, F, T) or (B, 1, F, T)"
            )

        # Padding introduced by BatchDiskReader is all-zero.
        mask = (data.abs().amax(dim=(1, 2)) > 0).float()
        features = self.conv(data)
        mask = F.max_pool1d(mask.unsqueeze(1), kernel_size=16, stride=16).squeeze(1)
        if mask.size(1) != features.size(3):
            mask = F.adaptive_max_pool1d(
                mask.unsqueeze(1), features.size(3)
            ).squeeze(1)
        pooled = self.pool(features, mask).flatten(1)
        return self.classifier(pooled)
