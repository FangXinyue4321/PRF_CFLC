# ============================================================
# RQ2 Experiment Configuration
# ============================================================
"""
EXPERIMENTS = [

    # ========================================================
    # ResNet18 on CIFAR-10
    # ========================================================

    {
        "dataset": "cifar10",
        "architecture": "resnet18",

        # Final fully-connected layer
        "param_name": "fc.weight",

        # Process all checkpoints under these folders
        "augmentations": [
            "aug1",
            "aug2",
        ],
    },
]
"""
"""
EXPERIMENTS = [
    # ========================================================
    # ResNet34 on CIFAR-100
    # ========================================================

    {
        "dataset": "cifar100",
        "architecture": "resnet34",

        # Final fully-connected layer
        "param_name": "fc.weight",

        "augmentations": [
            "aug1",
            "aug2",
        ],
    },

    # ========================================================
    # ViT-Tiny on TinyImageNet
    # ========================================================

    {
        "dataset": "tinyimagenet",
        "architecture": "vit_tiny",

        # Final classification head
        "param_name": "head.weight",

        "augmentations": [
            "aug1",
            "aug2",
        ],
    },

    # ========================================================
    # ViT-Small on Food101
    # ========================================================

    {
        "dataset": "food101",
        "architecture": "vit_small",

        "param_name": "head.weight",

        "augmentations": [
            "aug1",
            "aug2",
        ],
    },

]

"""

EXPERIMENTS = [

    # ========================================================
    # Vgg11 on CIFAR-10
    # ========================================================

    {
        "dataset": "cifar10",
        "architecture": "vgg11",

        # Final fully-connected layer
        "param_name": "fc.weight",

        # Process all checkpoints under these folders
        "augmentations": [
            "aug1",
            "aug2",
        ],
    },
# ========================================================
    # DenseNet40 on CIFAR-10
    # ========================================================

    {
        "dataset": "cifar10",
        "architecture": "densenet40",

        # Final fully-connected layer
        "param_name": "fc.weight",

        # Process all checkpoints under these folders
        "augmentations": [
            "aug1",
            "aug2",
        ],
    },
]