"""
ViT-Tiny Builder

负责：
    - 创建 ViT-Tiny 模型结构
    - 不加载任何权重
"""

import timm

from configs.dataset_config import DATASETS


# ==========================================================
# Build Model
# ==========================================================

def build_model(dataset_name: str):
    """
    Build an untrained ViT-Tiny model.

    Args:
        dataset_name (str):
            Dataset name defined in dataset_config.py

    Returns:
        torch.nn.Module
    """

    if dataset_name not in DATASETS:
        raise ValueError(
            f"Unknown dataset: {dataset_name}"
        )

    dataset_cfg = DATASETS[dataset_name]

    model = timm.create_model(
        "vit_tiny_patch16_224",
        pretrained=False,

        num_classes=dataset_cfg["num_classes"],
        img_size=dataset_cfg["img_size"],

        patch_size=16,
        embed_dim=192,
        depth=12,
        num_heads=3,
        mlp_ratio=4,

        drop_rate=0.0,
        drop_path_rate=0.0,
    )

    return model