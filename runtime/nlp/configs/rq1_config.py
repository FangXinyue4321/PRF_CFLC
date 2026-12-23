"""
RQ1 Experiment Configuration

This file defines:
    - dataset
    - architecture
    - checkpoint

Layer selection is defined separately
in layer_config.py
"""

"""
EXPERIMENTS = [

    {
        "dataset": "cifar10",
        "architecture": "resnet18",
        "checkpoint": "final"
    },


    {
        "dataset": "cifar100",
        "architecture": "resnet34",
        "checkpoint": "final"
    },


    {
        "dataset": "tinyimagenet",
        "architecture": "resnet50",
        "checkpoint": "final"
    },


    {
        "dataset": "cifar10",
        "architecture": "vgg11",
        "checkpoint": "final"
    },


    {
        "dataset": "cifar100",
        "architecture": "vgg16",
        "checkpoint": "final"
    },


    {
        "dataset": "cifar10",
        "architecture": "densenet40",
        "checkpoint": "final"
    },


    {
        "dataset": "cifar100",
        "architecture": "densenet121",
        "checkpoint": "final"
    },


    {
        "dataset": "tinyimagenet",
        "architecture": "vit_tiny",
        "checkpoint": "final"
    }
   # =====================================================
    # VGG19 on Caltech101
    # =====================================================

    
    {
        "dataset": "caltech101",
        "architecture": "vgg19",
        "checkpoint": "final"
    },


    # =====================================================
    # ViT-Small on Food101
    # =====================================================

    {
        "dataset": "food101",
        "architecture": "vit_small",
        "checkpoint": "final"
    },


    # =====================================================
    # ViT-Tiny on TinyImageNet
    # =====================================================

    {
        "dataset": "tinyimagenet",
        "architecture": "vit_tiny",
        "checkpoint": "final"
    }

]
"""
EXPERIMENTS = [

    {
        "dataset": "cifar10",
        "architecture": "densenet40",
        "checkpoint": "final"
    },

    {
        "dataset": "cifar100",
        "architecture": "densenet121",
        "checkpoint": "final"
    },

    {
        "dataset": "tinyimagenet",
        "architecture": "vit_tiny",
        "checkpoint": "final"
    },
    # =====================================================
    # VGG19 on Caltech101
    # =====================================================

    {
        "dataset": "caltech101",
        "architecture": "vgg19",
        "checkpoint": "final"
    },

    # =====================================================
    # ViT-Small on Food101
    # =====================================================

    {
        "dataset": "food101",
        "architecture": "vit_small",
        "checkpoint": "final"
    },

    # =====================================================
    # ViT-Tiny on TinyImageNet
    # =====================================================

    {
        "dataset": "tinyimagenet",
        "architecture": "vit_tiny",
        "checkpoint": "final"
    }


]

ZERO_RATES = [
    0.03,
    0.04,
    0.05,
    0.06,
    0.07
]