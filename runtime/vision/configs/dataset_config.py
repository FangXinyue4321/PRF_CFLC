# dataset_config.py

DATASETS = {

    "cifar10":{
        "num_classes":10,
        "img_size":32,
        "batch_size":512
    },

    "cifar100":{
        "num_classes":100,
        "img_size":32,
        "batch_size":512
    },

    "tinyimagenet":{
        "num_classes":200,
        "img_size":64,
        "batch_size":512
    },

    "caltech101": {
        "num_classes": 101,
        "img_size": 224,
        "batch_size": 512
    },

    "food101": {
        "num_classes":101,
        "img_size":224,
        "batch_size":256
    }

}