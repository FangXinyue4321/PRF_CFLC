"""RQ2 Grounding Experiment Configuration."""

MODEL_IDS = ["model1", "model2", "model3"]
FINAL_CHECKPOINT = "final"
AUGMENTATIONS = ["aug1", "aug2"]

AUGMENTATION_EXPERIMENTS = [
    {"dataset": "cifar10", "architecture": "resnet18"},
    {"dataset": "cifar10", "architecture": "densenet40"},
    {"dataset": "cifar10", "architecture": "vgg11"},
    {"dataset": "cifar100", "architecture": "resnet34"},
    {"dataset": "tinyimagenet", "architecture": "resnet50"},
    {"dataset": "tinyimagenet", "architecture": "vit_tiny"},
]

TRAINING_EPOCH_EXPERIMENTS = [
    {"dataset": "cifar10", "architecture": "resnet18", "epochs": ["10", "20", "30"]},
    {"dataset": "cifar10", "architecture": "densenet40", "epochs": ["10", "20", "30"]},
    {"dataset": "cifar10", "architecture": "vgg11", "epochs": ["10", "20", "30"]},
    {"dataset": "cifar100", "architecture": "resnet34", "epochs": ["16", "32", "48"]},
    {"dataset": "tinyimagenet", "architecture": "resnet50", "epochs": ["24", "48", "72"]},
    {"dataset": "tinyimagenet", "architecture": "vit_tiny", "epochs": ["24", "48", "72"]},
]

LABEL_CORRUPTION_EXPERIMENTS = [
    {"dataset": "cifar10", "architecture": "resnet18"},
    {"dataset": "cifar10", "architecture": "densenet40"},
    {"dataset": "cifar10", "architecture": "vgg11"},
    {"dataset": "cifar100", "architecture": "resnet34"},
    {"dataset": "tinyimagenet", "architecture": "resnet50"},
    {"dataset": "tinyimagenet", "architecture": "vit_tiny"},
    {"dataset": "food101", "architecture": "vit_small"},
    {"dataset": "caltech101", "architecture": "vgg19"},
]
CORRUPTION_LEVELS = ["25", "50", "75"]

ARCHITECTURE_EXPERIMENTS = [
    {"dataset": "cifar10", "architectures": ["resnet18", "densenet40", "vgg11"]},
    {"dataset": "cifar100", "architectures": ["resnet34", "densenet121", "vgg16"]},
    {"dataset": "tinyimagenet", "architectures": ["resnet50", "vit_tiny"]},
]
ARCHITECTURE_AUGMENTATION = "aug1"
