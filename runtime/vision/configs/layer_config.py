LAYERS = {


    # =====================================================
    # ResNet18
    # =====================================================

    "resnet18": {

        "early": {
            "position": "Early block",
            "parameter": "layer1.0.conv2.weight"
        },

        "middle": {
            "position": "Middle block",
            "parameter": "layer2.0.conv2.weight"
        },

        "late": {
            "position": "Late block",
            "parameter": "layer4.0.conv2.weight"
        },

        "classifier": {
            "position": "Classifier",
            "parameter": "fc.weight"
        }
    },



    # =====================================================
    # ResNet34
    # =====================================================

    "resnet34": {

        "early": {
            "position": "Early block",
            "parameter": "layer1.0.conv2.weight"
        },

        "middle": {
            "position": "Middle block",
            "parameter": "layer2.0.conv2.weight"
        },

        "late": {
            "position": "Late block",
            "parameter": "layer4.0.conv2.weight"
        },

        "classifier": {
            "position": "Classifier",
            "parameter": "fc.weight"
        }
    },



    # =====================================================
    # ResNet50
    # =====================================================

    "resnet50": {

        "early": {
            "position": "Early block",
            "parameter": "layer1.0.conv3.weight"
        },

        "middle": {
            "position": "Middle block",
            "parameter": "layer2.0.conv3.weight"
        },

        "late": {
            "position": "Late block",
            "parameter": "layer4.0.conv3.weight"
        },

        "classifier": {
            "position": "Classifier",
            "parameter": "fc.weight"
        }
    },



    # =====================================================
    # VGG11
    # =====================================================

    "vgg11": {

        "early": {
            "position": "Early block",
            "parameter": "features.4.weight"
        },

        "middle": {
            "position": "Middle block",
            "parameter": "features.11.weight"
        },

        "late": {
            "position": "Late block",
            "parameter": "features.25.weight"
        },

        "classifier": {
            "position": "Classifier",
            "parameter": "fc.weight"
        }
    },



    # =====================================================
    # VGG16
    # =====================================================

    "vgg16": {

        "early": {
            "position": "Early block",
            "parameter": "features.3.weight"
        },

        "middle": {
            "position": "Middle block",
            "parameter": "features.20.weight"
        },

        "late": {
            "position": "Late block",
            "parameter": "features.40.weight"
        },

        "classifier": {
            "position": "Classifier",
            "parameter": "fc.weight"
        }
    },



    # =====================================================
    # VGG19
    # =====================================================

    "vgg19": {

        "early": {
            "position": "Early block",
            "parameter": "features.3.weight"
        },

        "middle": {
            "position": "Middle block",
            "parameter": "features.23.weight"
        },

        "late": {
            "position": "Late block",
            "parameter": "features.43.weight"
        },

        "classifier": {
            "position": "Classifier",
            "parameter": "fc.weight"
        }
    },



    # =====================================================
    # DenseNet40
    # =====================================================

    "densenet40": {

        "early": {
            "position": "Early block",
            "parameter": "conv_init.weight"
        },

        "middle": {
            "position": "Middle block",
            "parameter": "trans1.block.2.weight"
        },

        "late": {
            "position": "Late block",
            "parameter": "trans2.block.2.weight"
        },

        "classifier": {
            "position": "Classifier",
            "parameter": "fc.weight"
        }
    },



    # =====================================================
    # DenseNet121
    # =====================================================

    "densenet121": {

        "early": {
            "position": "Early block",
            "parameter": "trans1.block.2.weight"
        },

        "middle": {
            "position": "Middle block",
            "parameter": "trans2.block.2.weight"
        },

        "late": {
            "position": "Late block",
            "parameter": "trans3.block.2.weight"
        },

        "classifier": {
            "position": "Classifier",
            "parameter": "fc.weight"
        }
    },



    # =====================================================
    # ViT-Tiny
    # =====================================================

    "vit_tiny": {

        "early": {
            "position": "Early attention block",
            "parameter": "blocks.3.attn.qkv.weight"
        },

        "middle": {
            "position": "Middle attention block",
            "parameter": "blocks.5.attn.qkv.weight"
        },

        "late": {
            "position": "Late attention block",
            "parameter": "blocks.8.attn.qkv.weight"
        },

        "classifier": {
            "position": "Classifier",
            "parameter": "head.weight"
        }
    },



    # =====================================================
    # ViT-Small
    # =====================================================

    "vit_small": {

        "early": {
            "position": "Early attention block",
            "parameter": "blocks.3.attn.qkv.weight"
        },

        "middle": {
            "position": "Middle attention block",
            "parameter": "blocks.5.attn.qkv.weight"
        },

        "late": {
            "position": "Late attention block",
            "parameter": "blocks.8.attn.qkv.weight"
        },

        "classifier": {
            "position": "Classifier",
            "parameter": "head.weight"
        }
    }


}