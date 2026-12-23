FUNCTION_EXPERIMENTS = [

    {
        "dataset": "cifar10",
        "architecture": "resnet18",
    },

    {
        "dataset": "cifar10",
        "architecture": "densenet40",
    },

    {
        "dataset": "cifar10",
        "architecture": "vgg11",
    },

    {
        "dataset": "cifar100",
        "architecture": "resnet34",
    },

    {
        "dataset": "cifar100",
        "architecture": "densenet121",
    },

    {
        "dataset": "cifar100",
        "architecture": "vgg16",
    },

    {
        "dataset": "tinyimagenet",
        "architecture": "resnet50",
    },

    {
        "dataset": "tinyimagenet",
        "architecture": "vit_tiny",
    },
    {
        "dataset": "caltech101",
        "architecture": "vgg19",
    },
    {
        "dataset": "food101",
        "architecture": "vit_small",
    },


]


AUGMENTATIONS = [
    "aug1",
    "aug2",
]


MODEL_IDS = [
    "model1",
    "model2",
    "model3",
]


CHECKPOINT = "final"