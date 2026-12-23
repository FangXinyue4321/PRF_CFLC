"""
DenseNet-40-BC Builder

Responsibility:
    - Create a DenseNet-40-BC model structure
    - Do NOT load any pretrained weights
"""

import torch
import torch.nn as nn

from configs.dataset_config import DATASETS


# ==========================================================
# DenseBlock (as in training code, no default args)
# ==========================================================

class DenseBlock(nn.Module):
    def __init__(self, in_channels, growth_rate, num_layers):
        super().__init__()
        self.layers = nn.ModuleList()
        for i in range(num_layers):
            layer = nn.Sequential(
                nn.BatchNorm2d(in_channels + i * growth_rate),
                nn.ReLU(inplace=True),
                nn.Conv2d(in_channels + i * growth_rate, growth_rate,
                          kernel_size=3, padding=1, bias=False)
            )
            self.layers.append(layer)

    def forward(self, x):
        features = [x]
        for layer in self.layers:
            new_feature = layer(torch.cat(features, dim=1))
            features.append(new_feature)
        return torch.cat(features, dim=1)


# ==========================================================
# TransitionBlock (as in training code, no default args)
# ==========================================================

class TransitionBlock(nn.Module):
    def __init__(self, in_channels, compression):
        super().__init__()
        out_channels = int(in_channels * compression)
        self.block = nn.Sequential(
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.AvgPool2d(kernel_size=2, stride=2)
        )

    def forward(self, x):
        return self.block(x)


# ==========================================================
# DenseNet-40-BC (NO DEFAULT ARGUMENTS – all must be passed)
# ==========================================================

class DenseNet40BC(nn.Module):
    def __init__(self, num_classes, growth_rate, compression, blocks, dropout_rate):
        super().__init__()
        init_channels = 2 * growth_rate
        self.conv_init = nn.Conv2d(3, init_channels, kernel_size=3,
                                   stride=1, padding=1, bias=False)

        # DenseBlock 1
        self.dense1 = DenseBlock(init_channels, growth_rate, blocks[0])
        self.trans1 = TransitionBlock(init_channels + blocks[0] * growth_rate,
                                      compression)

        # DenseBlock 2
        in_channels = int((init_channels + blocks[0] * growth_rate) * compression)
        self.dense2 = DenseBlock(in_channels, growth_rate, blocks[1])
        self.trans2 = TransitionBlock(in_channels + blocks[1] * growth_rate,
                                      compression)

        # DenseBlock 3 (no transition after)
        in_channels = int((in_channels + blocks[1] * growth_rate) * compression)
        self.dense3 = DenseBlock(in_channels, growth_rate, blocks[2])

        # final BN + ReLU + GAP + Dropout + FC
        final_in = in_channels + blocks[2] * growth_rate
        self.final_bn = nn.BatchNorm2d(final_in)
        self.final_relu = nn.ReLU(inplace=True)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(final_in, num_classes)

        # Weight initialization (identical to training code)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out',
                                        nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.conv_init(x)
        x = self.dense1(x)
        x = self.trans1(x)
        x = self.dense2(x)
        x = self.trans2(x)
        x = self.dense3(x)
        x = self.final_bn(x)
        x = self.final_relu(x)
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
    Build an untrained DenseNet-40-BC model for the given dataset.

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
    model = DenseNet40BC(
        num_classes=dataset_cfg["num_classes"],
        growth_rate=12,
        compression=0.5,
        blocks=[12, 12, 12],          # list, matching training code
        dropout_rate=0.3,             # confirmed in original code
    )

    return model