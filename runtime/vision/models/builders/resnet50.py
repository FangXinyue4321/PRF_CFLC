"""
ResNet-50 Builder for TinyImageNet

Responsibility:
    - Create a ResNet-50 (CIFAR-style, no initial maxpool) model structure
    - Do NOT load any pretrained weights
"""

import torch
import torch.nn as nn

from configs.dataset_config import DATASETS


# ==========================================================
# BottleneckBlock (as in training code)
# ==========================================================

class BottleneckBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, downsample=False):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=1,
                               stride=stride, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.conv3 = nn.Conv2d(out_channels, 4 * out_channels, kernel_size=1,
                               bias=False)
        self.bn3 = nn.BatchNorm2d(4 * out_channels)

        self.shortcut = nn.Sequential()
        if downsample or stride != 1 or in_channels != 4 * out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, 4 * out_channels, kernel_size=1,
                          stride=stride, bias=False),
                nn.BatchNorm2d(4 * out_channels)
            )

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)
        out = self.conv3(out)
        out = self.bn3(out)
        out += self.shortcut(residual)
        out = self.relu(out)
        return out


# ==========================================================
# ResNet50CIFAR (NO DEFAULT ARGUMENTS – all must be passed)
# ==========================================================

class ResNet50CIFAR(nn.Module):
    def __init__(self, num_classes, dropout_rate):
        super().__init__()
        self.in_channels = 64

        # Initial conv: 3x3, stride=1, no maxpool (CIFAR-style)
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1,
                               padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)

        # Stages with bottleneck blocks: [3, 4, 6, 3] blocks
        self.layer1 = self._make_layer(64, 3, stride=1)
        self.layer2 = self._make_layer(128, 4, stride=2)
        self.layer3 = self._make_layer(256, 6, stride=2)
        self.layer4 = self._make_layer(512, 3, stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(512 * 4, num_classes)   # bottleneck expands to 4*channels

        # Weight initialization (identical to training code)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out',
                                        nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, out_channels, blocks, stride):
        layers = []
        # First block may downsample
        layers.append(BottleneckBlock(self.in_channels, out_channels,
                                      stride=stride, downsample=True))
        self.in_channels = out_channels * 4
        for _ in range(1, blocks):
            layers.append(BottleneckBlock(self.in_channels, out_channels,
                                          stride=1, downsample=False))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = self.fc(x)
        return x


# ==========================================================
# Build Model (public interface)
# ==========================================================

def build_model(dataset_name: str):
    """
    Build an untrained ResNet-50 (CIFAR-style) model for the given dataset.

    Args:
        dataset_name (str):
            Dataset name defined in dataset_config.py

    Returns:
        torch.nn.Module
    """

    if dataset_name not in DATASETS:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    dataset_cfg = DATASETS[dataset_name]

    # All architecture hyperparameters are fixed here (same as training code)
    # No default values – every argument is explicitly passed
    model = ResNet50CIFAR(
        num_classes=dataset_cfg["num_classes"],
        dropout_rate=0.2,          # confirmed in original code (DROPOUT_RATE=0.2)
    )

    return model