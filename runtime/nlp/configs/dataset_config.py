# dataset_config.py

DATASETS = {

    "cifar10": {
        "num_classes": 10,
        "img_size": 32,
        "batch_size": 512,
    },

    "cifar100": {
        "num_classes": 100,
        "img_size": 32,
        "batch_size": 512,
    },

    "tinyimagenet": {
        "num_classes": 200,
        "img_size": 64,
        "batch_size": 512,
    },

    "caltech101": {
        "num_classes": 101,
        "img_size": 224,
        "batch_size": 512,
    },

    "food101": {
        "num_classes": 101,
        "img_size": 224,
        "batch_size": 256,
    },

    # =====================================================
    # NLP
    # =====================================================

    "agnews": {
        "num_classes": 4,
        "task_type": "single_text_classification",
        "max_length": 128,
        "batch_size": 128,
        "eval_batch_size": 256,
    },

    "mnli": {
        "num_classes": 3,
        "task_type": "text_pair_classification",
        "max_length": 128,
        "batch_size": 16,
        "eval_batch_size": 32,
    },
}
