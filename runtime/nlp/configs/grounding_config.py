# ==========================================================
# Grounding Experiments
# ==========================================================

GROUNDING_EXPERIMENTS = [

    # ======================================================
    # Experiment 1
    #
    # Augmentation
    #
    # Hypothesis:
    #
    #   same augmentation
    #          >
    #   different augmentation
    #
    # All comparisons use final checkpoints.
    #
    # Three architectures are evaluated independently:
    #
    #   resnet18
    #   densenet40
    #   vgg11
    #
    # IMPORTANT:
    # Results from different architectures are NOT mixed.
    #
    # Each architecture is defined as an independent
    # experiment configuration.
    # ======================================================


    # ======================================================
    # 1. ResNet18
    # ======================================================

    {
        "name": "augmentation",

        "dataset": "cifar10",

        "architecture": "resnet18",

        "groups": {

            # ------------------------------------------------
            # Augmentation 1
            # ------------------------------------------------

            "aug1": {

                "path": "aug1",

                "recursive": True,

                "selector": {
                    "type": "checkpoint",
                    "value": "final",
                },

            },

            # ------------------------------------------------
            # Augmentation 2
            # ------------------------------------------------

            "aug2": {

                "path": "aug2",

                "recursive": True,

                "selector": {
                    "type": "checkpoint",
                    "value": "final",
                },

            },

        },

        "comparisons": [

            # ------------------------------------------------
            # Within Augmentation 1
            #
            # Compare all final PRFs inside aug1.
            # ------------------------------------------------

            {
                "name": "within_aug1",

                "type": "within",

                "group": "aug1",
            },


            # ------------------------------------------------
            # Within Augmentation 2
            #
            # Compare all final PRFs inside aug2.
            # ------------------------------------------------

            {
                "name": "within_aug2",

                "type": "within",

                "group": "aug2",
            },


            # ------------------------------------------------
            # Between Augmentation 1 and Augmentation 2
            #
            # Compare every final PRF in aug1 with every
            # final PRF in aug2.
            # ------------------------------------------------

            {
                "name": "between_aug1_aug2",

                "type": "between",

                "group_a": "aug1",

                "group_b": "aug2",
            },

        ],

    },


    # ======================================================
    # 2. DenseNet40
    # ======================================================

    {
        "name": "augmentation",

        "dataset": "cifar10",

        "architecture": "densenet40",

        "groups": {

            # ------------------------------------------------
            # Augmentation 1
            # ------------------------------------------------

            "aug1": {

                "path": "aug1",

                "recursive": True,

                "selector": {
                    "type": "checkpoint",
                    "value": "final",
                },

            },

            # ------------------------------------------------
            # Augmentation 2
            # ------------------------------------------------

            "aug2": {

                "path": "aug2",

                "recursive": True,

                "selector": {
                    "type": "checkpoint",
                    "value": "final",
                },

            },

        },

        "comparisons": [

            # ------------------------------------------------
            # Within Augmentation 1
            # ------------------------------------------------

            {
                "name": "within_aug1",

                "type": "within",

                "group": "aug1",
            },


            # ------------------------------------------------
            # Within Augmentation 2
            # ------------------------------------------------

            {
                "name": "within_aug2",

                "type": "within",

                "group": "aug2",
            },


            # ------------------------------------------------
            # Between Augmentation 1 and Augmentation 2
            # ------------------------------------------------

            {
                "name": "between_aug1_aug2",

                "type": "between",

                "group_a": "aug1",

                "group_b": "aug2",
            },

        ],

    },


    # ======================================================
    # 3. VGG11
    # ======================================================

    {
        "name": "augmentation",

        "dataset": "cifar10",

        "architecture": "vgg11",

        "groups": {

            # ------------------------------------------------
            # Augmentation 1
            # ------------------------------------------------

            "aug1": {

                "path": "aug1",

                "recursive": True,

                "selector": {
                    "type": "checkpoint",
                    "value": "final",
                },

            },

            # ------------------------------------------------
            # Augmentation 2
            # ------------------------------------------------

            "aug2": {

                "path": "aug2",

                "recursive": True,

                "selector": {
                    "type": "checkpoint",
                    "value": "final",
                },

            },

        },

        "comparisons": [

            # ------------------------------------------------
            # Within Augmentation 1
            # ------------------------------------------------

            {
                "name": "within_aug1",

                "type": "within",

                "group": "aug1",
            },


            # ------------------------------------------------
            # Within Augmentation 2
            # ------------------------------------------------

            {
                "name": "within_aug2",

                "type": "within",

                "group": "aug2",
            },


            # ------------------------------------------------
            # Between Augmentation 1 and Augmentation 2
            # ------------------------------------------------

            {
                "name": "between_aug1_aug2",

                "type": "between",

                "group_a": "aug1",

                "group_b": "aug2",
            },

        ],

    },



    # ======================================================
    # Experiment 2
    #
    # Training Epoch
    #
    # Hypothesis:
    #
    #   similarity(10 epoch, final)
    #       <
    #   similarity(20 epoch, final)
    #       <
    #   similarity(30 epoch, final)
    #
    # Important:
    #
    # Each snapshot is compared ONLY with the final model
    # belonging to the SAME model folder / seed.
    #
    # We therefore avoid cross-seed comparisons.
    #
    # The three architectures are evaluated independently:
    #
    #   resnet18
    #   densenet40
    #   vgg11
    #
    # Results from different architectures are NOT mixed.
    # ======================================================


    # ======================================================
    # 1. ResNet18
    # ======================================================

    {
        "name": "training_epoch",

        "dataset": "cifar10",

        "architecture": "resnet18",

        "groups": {

            # ------------------------------------------------
            # 10 epoch snapshots
            # ------------------------------------------------

            "epoch10": {

                "path": "aug1",

                "recursive": True,

                "selector": {
                    "type": "checkpoint",
                    "value": "10",
                },

            },


            # ------------------------------------------------
            # 20 epoch snapshots
            # ------------------------------------------------

            "epoch20": {

                "path": "aug1",

                "recursive": True,

                "selector": {
                    "type": "checkpoint",
                    "value": "20",
                },

            },


            # ------------------------------------------------
            # 30 epoch snapshots
            # ------------------------------------------------

            "epoch30": {

                "path": "aug1",

                "recursive": True,

                "selector": {
                    "type": "checkpoint",
                    "value": "30",
                },

            },


            # ------------------------------------------------
            # Final models
            # ------------------------------------------------

            "final": {

                "path": "aug1",

                "recursive": True,

                "selector": {
                    "type": "checkpoint",
                    "value": "final",
                },

            },

        },

        "comparisons": [

            # ------------------------------------------------
            # 10 epoch vs corresponding final
            # ------------------------------------------------

            {
                "name": "epoch10_vs_final",

                "type": "matched",

                "group_a": "epoch10",

                "group_b": "final",
            },


            # ------------------------------------------------
            # 20 epoch vs corresponding final
            # ------------------------------------------------

            {
                "name": "epoch20_vs_final",

                "type": "matched",

                "group_a": "epoch20",

                "group_b": "final",
            },


            # ------------------------------------------------
            # 30 epoch vs corresponding final
            # ------------------------------------------------

            {
                "name": "epoch30_vs_final",

                "type": "matched",

                "group_a": "epoch30",

                "group_b": "final",
            },

        ],

    },


    # ======================================================
    # 2. DenseNet40
    # ======================================================

    {
        "name": "training_epoch",

        "dataset": "cifar10",

        "architecture": "densenet40",

        "groups": {

            # ------------------------------------------------
            # 10 epoch snapshots
            # ------------------------------------------------

            "epoch10": {

                "path": "aug1",

                "recursive": True,

                "selector": {
                    "type": "checkpoint",
                    "value": "10",
                },

            },


            # ------------------------------------------------
            # 20 epoch snapshots
            # ------------------------------------------------

            "epoch20": {

                "path": "aug1",

                "recursive": True,

                "selector": {
                    "type": "checkpoint",
                    "value": "20",
                },

            },


            # ------------------------------------------------
            # 30 epoch snapshots
            # ------------------------------------------------

            "epoch30": {

                "path": "aug1",

                "recursive": True,

                "selector": {
                    "type": "checkpoint",
                    "value": "30",
                },

            },


            # ------------------------------------------------
            # Final models
            # ------------------------------------------------

            "final": {

                "path": "aug1",

                "recursive": True,

                "selector": {
                    "type": "checkpoint",
                    "value": "final",
                },

            },

        },

        "comparisons": [

            # ------------------------------------------------
            # 10 epoch vs corresponding final
            # ------------------------------------------------

            {
                "name": "epoch10_vs_final",

                "type": "matched",

                "group_a": "epoch10",

                "group_b": "final",
            },


            # ------------------------------------------------
            # 20 epoch vs corresponding final
            # ------------------------------------------------

            {
                "name": "epoch20_vs_final",

                "type": "matched",

                "group_a": "epoch20",

                "group_b": "final",
            },


            # ------------------------------------------------
            # 30 epoch vs corresponding final
            # ------------------------------------------------

            {
                "name": "epoch30_vs_final",

                "type": "matched",

                "group_a": "epoch30",

                "group_b": "final",
            },

        ],

    },


    # ======================================================
    # 3. VGG11
    # ======================================================

    {
        "name": "training_epoch",

        "dataset": "cifar10",

        "architecture": "vgg11",

        "groups": {

            # ------------------------------------------------
            # 10 epoch snapshots
            # ------------------------------------------------

            "epoch10": {

                "path": "aug1",

                "recursive": True,

                "selector": {
                    "type": "checkpoint",
                    "value": "10",
                },

            },


            # ------------------------------------------------
            # 20 epoch snapshots
            # ------------------------------------------------

            "epoch20": {

                "path": "aug1",

                "recursive": True,

                "selector": {
                    "type": "checkpoint",
                    "value": "20",
                },

            },


            # ------------------------------------------------
            # 30 epoch snapshots
            # ------------------------------------------------

            "epoch30": {

                "path": "aug1",

                "recursive": True,

                "selector": {
                    "type": "checkpoint",
                    "value": "30",
                },

            },


            # ------------------------------------------------
            # Final models
            # ------------------------------------------------

            "final": {

                "path": "aug1",

                "recursive": True,

                "selector": {
                    "type": "checkpoint",
                    "value": "final",
                },

            },

        },

        "comparisons": [

            # ------------------------------------------------
            # 10 epoch vs corresponding final
            # ------------------------------------------------

            {
                "name": "epoch10_vs_final",

                "type": "matched",

                "group_a": "epoch10",

                "group_b": "final",
            },


            # ------------------------------------------------
            # 20 epoch vs corresponding final
            # ------------------------------------------------

            {
                "name": "epoch20_vs_final",

                "type": "matched",

                "group_a": "epoch20",

                "group_b": "final",
            },


            # ------------------------------------------------
            # 30 epoch vs corresponding final
            # ------------------------------------------------

            {
                "name": "epoch30_vs_final",

                "type": "matched",

                "group_a": "epoch30",

                "group_b": "final",
            },

        ],

    },


    # ======================================================
    # Experiment 3
    #
    # Label Corruption
    #
    # Hypothesis:
    #
    #   normal
    #       >
    #   25% corruption
    #       >
    #   50% corruption
    #       >
    #   75% corruption
    #
    # More precisely:
    #
    # similarity(corruption_level, normal)
    #
    # should decrease as corruption increases.
    #
    # IMPORTANT:
    # Different corruption levels are NOT compared directly.
    #
    # Each corrupted model is compared against the normal
    # final models.
    #
    # The available architectures are evaluated independently:
    #
    #   resnet18
    #   densenet40
    #
    # VGG11 is not included because no corrupted-model PRFs
    # were generated for VGG11.
    # ======================================================


    # ======================================================
    # 1. ResNet18
    # ======================================================

    {
        "name": "label_corruption",

        "dataset": "cifar10",

        "architecture": "resnet18",

        "groups": {

            # ------------------------------------------------
            # Normal final models
            # ------------------------------------------------

            "normal": {

                "path": "aug1",

                "recursive": True,

                "selector": {
                    "type": "checkpoint",
                    "value": "final",
                },

            },


            # ------------------------------------------------
            # 25% corrupted
            # ------------------------------------------------

            "corrupt25": {

                "path": "aug1/corrupt/25",

                "recursive": True,

                "selector": {
                    "type": "prf",
                },

            },


            # ------------------------------------------------
            # 50% corrupted
            # ------------------------------------------------

            "corrupt50": {

                "path": "aug1/corrupt/50",

                "recursive": True,

                "selector": {
                    "type": "prf",
                },

            },


            # ------------------------------------------------
            # 75% corrupted
            # ------------------------------------------------

            "corrupt75": {

                "path": "aug1/corrupt/75",

                "recursive": True,

                "selector": {
                    "type": "prf",
                },

            },

        },

        "comparisons": [

            # ------------------------------------------------
            # Normal vs normal
            # ------------------------------------------------

            {
                "name": "normal_vs_normal",

                "type": "within",

                "group": "normal",

                "group_A": "normal",
                "group_B": "normal",

                "augmentation_A": "aug1",
                "augmentation_B": "aug1",

                "corruption_A": "normal",
                "corruption_B": "normal",

                "checkpoint_A": "final",
                "checkpoint_B": "final",

                "model_A_architecture": "resnet18",
                "model_B_architecture": "resnet18",
            },


            # ------------------------------------------------
            # 25% corruption vs normal
            # ------------------------------------------------

            {
                "name": "corrupt25_vs_normal",

                "type": "between",

                "group_a": "corrupt25",
                "group_b": "normal",

                "group_A": "corrupt25",
                "group_B": "normal",

                "augmentation_A": "aug1",
                "augmentation_B": "aug1",

                "corruption_A": "25%",
                "corruption_B": "normal",

                "checkpoint_A": "corrupt25",
                "checkpoint_B": "final",

                "model_A_architecture": "resnet18",
                "model_B_architecture": "resnet18",
            },


            # ------------------------------------------------
            # 50% corruption vs normal
            # ------------------------------------------------

            {
                "name": "corrupt50_vs_normal",

                "type": "between",

                "group_a": "corrupt50",
                "group_b": "normal",

                "group_A": "corrupt50",
                "group_B": "normal",

                "augmentation_A": "aug1",
                "augmentation_B": "aug1",

                "corruption_A": "50%",
                "corruption_B": "normal",

                "checkpoint_A": "corrupt50",
                "checkpoint_B": "final",

                "model_A_architecture": "resnet18",
                "model_B_architecture": "resnet18",
            },


            # ------------------------------------------------
            # 75% corruption vs normal
            # ------------------------------------------------

            {
                "name": "corrupt75_vs_normal",

                "type": "between",

                "group_a": "corrupt75",
                "group_b": "normal",

                "group_A": "corrupt75",
                "group_B": "normal",

                "augmentation_A": "aug1",
                "augmentation_B": "aug1",

                "corruption_A": "75%",
                "corruption_B": "normal",

                "checkpoint_A": "corrupt75",
                "checkpoint_B": "final",

                "model_A_architecture": "resnet18",
                "model_B_architecture": "resnet18",
            },

        ],

    },


    # ======================================================
    # 2. DenseNet40
    # ======================================================

    {
        "name": "label_corruption",

        "dataset": "cifar10",

        "architecture": "densenet40",

        "groups": {

            # ------------------------------------------------
            # Normal final models
            # ------------------------------------------------

            "normal": {

                "path": "aug1",

                "recursive": True,

                "selector": {
                    "type": "checkpoint",
                    "value": "final",
                },

            },


            # ------------------------------------------------
            # 25% corrupted
            # ------------------------------------------------

            "corrupt25": {

                "path": "aug1/corrupt/25",

                "recursive": True,

                "selector": {
                    "type": "prf",
                },

            },


            # ------------------------------------------------
            # 50% corrupted
            # ------------------------------------------------

            "corrupt50": {

                "path": "aug1/corrupt/50",

                "recursive": True,

                "selector": {
                    "type": "prf",
                },

            },


            # ------------------------------------------------
            # 75% corrupted
            # ------------------------------------------------

            "corrupt75": {

                "path": "aug1/corrupt/75",

                "recursive": True,

                "selector": {
                    "type": "prf",
                },

            },

        },

        "comparisons": [

            # ------------------------------------------------
            # Normal vs normal
            # ------------------------------------------------

            {
                "name": "normal_vs_normal",

                "type": "within",

                "group": "normal",

                "group_A": "normal",
                "group_B": "normal",

                "augmentation_A": "aug1",
                "augmentation_B": "aug1",

                "corruption_A": "normal",
                "corruption_B": "normal",

                "checkpoint_A": "final",
                "checkpoint_B": "final",

                "model_A_architecture": "densenet40",
                "model_B_architecture": "densenet40",
            },


            # ------------------------------------------------
            # 25% corruption vs normal
            # ------------------------------------------------

            {
                "name": "corrupt25_vs_normal",

                "type": "between",

                "group_a": "corrupt25",
                "group_b": "normal",

                "group_A": "corrupt25",
                "group_B": "normal",

                "augmentation_A": "aug1",
                "augmentation_B": "aug1",

                "corruption_A": "25%",
                "corruption_B": "normal",

                "checkpoint_A": "corrupt25",
                "checkpoint_B": "final",

                "model_A_architecture": "densenet40",
                "model_B_architecture": "densenet40",
            },


            # ------------------------------------------------
            # 50% corruption vs normal
            # ------------------------------------------------

            {
                "name": "corrupt50_vs_normal",

                "type": "between",

                "group_a": "corrupt50",
                "group_b": "normal",

                "group_A": "corrupt50",
                "group_B": "normal",

                "augmentation_A": "aug1",
                "augmentation_B": "aug1",

                "corruption_A": "50%",
                "corruption_B": "normal",

                "checkpoint_A": "corrupt50",
                "checkpoint_B": "final",

                "model_A_architecture": "densenet40",
                "model_B_architecture": "densenet40",
            },


            # ------------------------------------------------
            # 75% corruption vs normal
            # ------------------------------------------------

            {
                "name": "corrupt75_vs_normal",

                "type": "between",

                "group_a": "corrupt75",
                "group_b": "normal",

                "group_A": "corrupt75",
                "group_B": "normal",

                "augmentation_A": "aug1",
                "augmentation_B": "aug1",

                "corruption_A": "75%",
                "corruption_B": "normal",

                "checkpoint_A": "corrupt75",
                "checkpoint_B": "final",

                "model_A_architecture": "densenet40",
                "model_B_architecture": "densenet40",
            },

        ],

    },

    # ======================================================
    # Experiment 4
    #
    # Same Architecture vs Different Architecture
    #
    # Hypothesis:
    #
    #   same architecture
    #          >
    #   different architecture
    #
    # IMPORTANT:
    # Augmentation conditions are kept separate.
    #
    # Therefore:
    #
    #   aug1:
    #       within architecture
    #       between architecture
    #
    #   aug2:
    #       within architecture
    #       between architecture
    #
    # They are NOT mixed together.
    # ======================================================

    {
        "name": "architecture",

        "dataset": "cifar10",

        "architectures": [

            "resnet18",
            "vgg11",
            "densenet40",

        ],

        "groups": {

            # ==================================================
            # ResNet18
            # ==================================================

            "resnet18_aug1": {

                "architecture": "resnet18",

                "path": "aug1",

                "recursive": True,

                "selector": {
                    "type": "checkpoint",
                    "value": "final",
                },

            },

            "resnet18_aug2": {

                "architecture": "resnet18",

                "path": "aug2",

                "recursive": True,

                "selector": {
                    "type": "checkpoint",
                    "value": "final",
                },

            },

            # ==================================================
            # VGG11
            # ==================================================

            "vgg11_aug1": {

                "architecture": "vgg11",

                "path": "aug1",

                "recursive": True,

                "selector": {
                    "type": "checkpoint",
                    "value": "final",
                },

            },

            "vgg11_aug2": {

                "architecture": "vgg11",

                "path": "aug2",

                "recursive": True,

                "selector": {
                    "type": "checkpoint",
                    "value": "final",
                },

            },

            # ==================================================
            # DenseNet40
            # ==================================================

            "densenet40_aug1": {

                "architecture": "densenet40",

                "path": "aug1",

                "recursive": True,

                "selector": {
                    "type": "checkpoint",
                    "value": "final",
                },

            },

            "densenet40_aug2": {

                "architecture": "densenet40",

                "path": "aug2",

                "recursive": True,

                "selector": {
                    "type": "checkpoint",
                    "value": "final",
                },

            },

        },

        "comparisons": [

            # ==================================================
            # AUG1
            # ==================================================

            {
                "name": "aug1_within_resnet18",

                "type": "within",

                "group": "resnet18_aug1",

                "group_A": "resnet18_aug1",
                "group_B": "resnet18_aug1",

                "augmentation_A": "aug1",
                "augmentation_B": "aug1",

                "checkpoint_A": "final",
                "checkpoint_B": "final",

                "model_A_architecture": "resnet18",
                "model_B_architecture": "resnet18",

                "architecture_A": "resnet18",
                "architecture_B": "resnet18",
            },

            {
                "name": "aug1_within_vgg11",

                "type": "within",

                "group": "vgg11_aug1",

                "group_A": "vgg11_aug1",
                "group_B": "vgg11_aug1",

                "augmentation_A": "aug1",
                "augmentation_B": "aug1",

                "checkpoint_A": "final",
                "checkpoint_B": "final",

                "model_A_architecture": "vgg11",
                "model_B_architecture": "vgg11",

                "architecture_A": "vgg11",
                "architecture_B": "vgg11",
            },

            {
                "name": "aug1_within_densenet40",

                "type": "within",

                "group": "densenet40_aug1",

                "group_A": "densenet40_aug1",
                "group_B": "densenet40_aug1",

                "augmentation_A": "aug1",
                "augmentation_B": "aug1",

                "checkpoint_A": "final",
                "checkpoint_B": "final",

                "model_A_architecture": "densenet40",
                "model_B_architecture": "densenet40",

                "architecture_A": "densenet40",
                "architecture_B": "densenet40",
            },

            # --------------------------------------------------
            # Different architectures under AUG1
            # --------------------------------------------------

            {
                "name": "aug1_between_resnet18_vgg11",

                "type": "between",

                "group_a": "resnet18_aug1",
                "group_b": "vgg11_aug1",

                "group_A": "resnet18_aug1",
                "group_B": "vgg11_aug1",

                "augmentation_A": "aug1",
                "augmentation_B": "aug1",

                "checkpoint_A": "final",
                "checkpoint_B": "final",

                "model_A_architecture": "resnet18",
                "model_B_architecture": "vgg11",

                "architecture_A": "resnet18",
                "architecture_B": "vgg11",
            },

            {
                "name": "aug1_between_resnet18_densenet40",

                "type": "between",

                "group_a": "resnet18_aug1",
                "group_b": "densenet40_aug1",

                "group_A": "resnet18_aug1",
                "group_B": "densenet40_aug1",

                "augmentation_A": "aug1",
                "augmentation_B": "aug1",

                "checkpoint_A": "final",
                "checkpoint_B": "final",

                "model_A_architecture": "resnet18",
                "model_B_architecture": "densenet40",

                "architecture_A": "resnet18",
                "architecture_B": "densenet40",
            },

            {
                "name": "aug1_between_vgg11_densenet40",

                "type": "between",

                "group_a": "vgg11_aug1",
                "group_b": "densenet40_aug1",

                "group_A": "vgg11_aug1",
                "group_B": "densenet40_aug1",

                "augmentation_A": "aug1",
                "augmentation_B": "aug1",

                "checkpoint_A": "final",
                "checkpoint_B": "final",

                "model_A_architecture": "vgg11",
                "model_B_architecture": "densenet40",

                "architecture_A": "vgg11",
                "architecture_B": "densenet40",
            },

            # ==================================================
            # AUG2
            # ==================================================

            {
                "name": "aug2_within_resnet18",

                "type": "within",

                "group": "resnet18_aug2",

                "group_A": "resnet18_aug2",
                "group_B": "resnet18_aug2",

                "augmentation_A": "aug2",
                "augmentation_B": "aug2",

                "checkpoint_A": "final",
                "checkpoint_B": "final",

                "model_A_architecture": "resnet18",
                "model_B_architecture": "resnet18",

                "architecture_A": "resnet18",
                "architecture_B": "resnet18",
            },

            {
                "name": "aug2_within_vgg11",

                "type": "within",

                "group": "vgg11_aug2",

                "group_A": "vgg11_aug2",
                "group_B": "vgg11_aug2",

                "augmentation_A": "aug2",
                "augmentation_B": "aug2",

                "checkpoint_A": "final",
                "checkpoint_B": "final",

                "model_A_architecture": "vgg11",
                "model_B_architecture": "vgg11",

                "architecture_A": "vgg11",
                "architecture_B": "vgg11",
            },

            {
                "name": "aug2_within_densenet40",

                "type": "within",

                "group": "densenet40_aug2",

                "group_A": "densenet40_aug2",
                "group_B": "densenet40_aug2",

                "augmentation_A": "aug2",
                "augmentation_B": "aug2",

                "checkpoint_A": "final",
                "checkpoint_B": "final",

                "model_A_architecture": "densenet40",
                "model_B_architecture": "densenet40",

                "architecture_A": "densenet40",
                "architecture_B": "densenet40",
            },

            # --------------------------------------------------
            # Different architectures under AUG2
            # --------------------------------------------------

            {
                "name": "aug2_between_resnet18_vgg11",

                "type": "between",

                "group_a": "resnet18_aug2",
                "group_b": "vgg11_aug2",

                "group_A": "resnet18_aug2",
                "group_B": "vgg11_aug2",

                "augmentation_A": "aug2",
                "augmentation_B": "aug2",

                "checkpoint_A": "final",
                "checkpoint_B": "final",

                "model_A_architecture": "resnet18",
                "model_B_architecture": "vgg11",

                "architecture_A": "resnet18",
                "architecture_B": "vgg11",
            },

            {
                "name": "aug2_between_resnet18_densenet40",

                "type": "between",

                "group_a": "resnet18_aug2",
                "group_b": "densenet40_aug2",

                "group_A": "resnet18_aug2",
                "group_B": "densenet40_aug2",

                "augmentation_A": "aug2",
                "augmentation_B": "aug2",

                "checkpoint_A": "final",
                "checkpoint_B": "final",

                "model_A_architecture": "resnet18",
                "model_B_architecture": "densenet40",

                "architecture_A": "resnet18",
                "architecture_B": "densenet40",
            },

            {
                "name": "aug2_between_vgg11_densenet40",

                "type": "between",

                "group_a": "vgg11_aug2",
                "group_b": "densenet40_aug2",

                "group_A": "vgg11_aug2",
                "group_B": "densenet40_aug2",

                "augmentation_A": "aug2",
                "augmentation_B": "aug2",

                "checkpoint_A": "final",
                "checkpoint_B": "final",

                "model_A_architecture": "vgg11",
                "model_B_architecture": "densenet40",

                "architecture_A": "vgg11",
                "architecture_B": "densenet40",
            },

        ],

    },
    # =======================================================
    # Additional RQ2 grounding experiments
    # =======================================================

    # ======================================================
    # NEW - Label Corruption: cifar10 / vgg11
    #
    # Corrupted models are compared only with normal final
    # models. Corruption levels are not compared directly.
    # ======================================================

    {
        "name": "label_corruption",
        "dataset": "cifar10",
        "architecture": "vgg11",

        "groups": {
            "normal": {
                "path": "aug1",
                "recursive": True,
                "selector": {
                    "type": "checkpoint",
                    "value": "final",
                },
            },

            "corrupt25": {
                "path": "aug1/corrupt/25",
                "recursive": True,
                "selector": {
                    "type": "prf",
                },
            },

            "corrupt50": {
                "path": "aug1/corrupt/50",
                "recursive": True,
                "selector": {
                    "type": "prf",
                },
            },

            "corrupt75": {
                "path": "aug1/corrupt/75",
                "recursive": True,
                "selector": {
                    "type": "prf",
                },
            },
        },

        "comparisons": [
            {
                "name": "normal_vs_normal",
                "type": "within",
                "group": "normal",

                "group_A": "normal",
                "group_B": "normal",
                "augmentation_A": "aug1",
                "augmentation_B": "aug1",
                "corruption_A": "normal",
                "corruption_B": "normal",
                "checkpoint_A": "final",
                "checkpoint_B": "final",
                "model_A_architecture": "vgg11",
                "model_B_architecture": "vgg11",
            },

            {
                "name": "corrupt25_vs_normal",
                "type": "between",
                "group_a": "corrupt25",
                "group_b": "normal",

                "group_A": "corrupt25",
                "group_B": "normal",
                "augmentation_A": "aug1",
                "augmentation_B": "aug1",
                "corruption_A": "25%",
                "corruption_B": "normal",
                "checkpoint_A": "corrupt25",
                "checkpoint_B": "final",
                "model_A_architecture": "vgg11",
                "model_B_architecture": "vgg11",
            },

            {
                "name": "corrupt50_vs_normal",
                "type": "between",
                "group_a": "corrupt50",
                "group_b": "normal",

                "group_A": "corrupt50",
                "group_B": "normal",
                "augmentation_A": "aug1",
                "augmentation_B": "aug1",
                "corruption_A": "50%",
                "corruption_B": "normal",
                "checkpoint_A": "corrupt50",
                "checkpoint_B": "final",
                "model_A_architecture": "vgg11",
                "model_B_architecture": "vgg11",
            },

            {
                "name": "corrupt75_vs_normal",
                "type": "between",
                "group_a": "corrupt75",
                "group_b": "normal",

                "group_A": "corrupt75",
                "group_B": "normal",
                "augmentation_A": "aug1",
                "augmentation_B": "aug1",
                "corruption_A": "75%",
                "corruption_B": "normal",
                "checkpoint_A": "corrupt75",
                "checkpoint_B": "final",
                "model_A_architecture": "vgg11",
                "model_B_architecture": "vgg11",
            },
        ],
    },

    # ======================================================
    # NEW - Augmentation: cifar100 / resnet34
    # ======================================================

    {
        "name": "augmentation",
        "dataset": "cifar100",
        "architecture": "resnet34",

        "groups": {
            "aug1": {
                "path": "aug1",
                "recursive": True,
                "selector": {
                    "type": "checkpoint",
                    "value": "final",
                },
            },

            "aug2": {
                "path": "aug2",
                "recursive": True,
                "selector": {
                    "type": "checkpoint",
                    "value": "final",
                },
            },
        },

        "comparisons": [
            {
                "name": "within_aug1",
                "type": "within",
                "group": "aug1",

                "group_A": "aug1",
                "group_B": "aug1",
                "augmentation_A": "aug1",
                "augmentation_B": "aug1",
                "checkpoint_A": "final",
                "checkpoint_B": "final",
                "model_A_architecture": "resnet34",
                "model_B_architecture": "resnet34",
            },

            {
                "name": "within_aug2",
                "type": "within",
                "group": "aug2",

                "group_A": "aug2",
                "group_B": "aug2",
                "augmentation_A": "aug2",
                "augmentation_B": "aug2",
                "checkpoint_A": "final",
                "checkpoint_B": "final",
                "model_A_architecture": "resnet34",
                "model_B_architecture": "resnet34",
            },

            {
                "name": "between_aug1_aug2",
                "type": "between",
                "group_a": "aug1",
                "group_b": "aug2",

                "group_A": "aug1",
                "group_B": "aug2",
                "augmentation_A": "aug1",
                "augmentation_B": "aug2",
                "checkpoint_A": "final",
                "checkpoint_B": "final",
                "model_A_architecture": "resnet34",
                "model_B_architecture": "resnet34",
            },
        ],
    },

    # ======================================================
    # NEW - Training Epoch: cifar100 / resnet34
    #
    # Matched comparison: each snapshot is compared only
    # with the final PRF from the same model folder.
    # ======================================================

    {
        "name": "training_epoch",
        "dataset": "cifar100",
        "architecture": "resnet34",

        "groups": {
            "epoch16": {
                "path": "aug1",
                "recursive": True,
                "selector": {
                    "type": "checkpoint",
                    "value": "16",
                },
            },

            "epoch20": {
                "path": "aug1",
                "recursive": True,
                "selector": {
                    "type": "checkpoint",
                    "value": "20",
                },
            },

            "epoch30": {
                "path": "aug1",
                "recursive": True,
                "selector": {
                    "type": "checkpoint",
                    "value": "30",
                },
            },

            "final": {
                "path": "aug1",
                "recursive": True,
                "selector": {
                    "type": "checkpoint",
                    "value": "final",
                },
            },
        },

        "comparisons": [
            {
                "name": "epoch10_vs_final",
                "type": "matched",
                "group_a": "epoch10",
                "group_b": "final",

                "group_A": "epoch10",
                "group_B": "final",
                "checkpoint_A": "10",
                "checkpoint_B": "final",
                "model_A_architecture": "resnet34",
                "model_B_architecture": "resnet34",
            },

            {
                "name": "epoch20_vs_final",
                "type": "matched",
                "group_a": "epoch20",
                "group_b": "final",

                "group_A": "epoch20",
                "group_B": "final",
                "checkpoint_A": "20",
                "checkpoint_B": "final",
                "model_A_architecture": "resnet34",
                "model_B_architecture": "resnet34",
            },

            {
                "name": "epoch30_vs_final",
                "type": "matched",
                "group_a": "epoch30",
                "group_b": "final",

                "group_A": "epoch30",
                "group_B": "final",
                "checkpoint_A": "30",
                "checkpoint_B": "final",
                "model_A_architecture": "resnet34",
                "model_B_architecture": "resnet34",
            },
        ],
    },

    # ======================================================
    # NEW - Label Corruption: cifar100 / resnet34
    #
    # Corrupted models are compared only with normal final
    # models. Corruption levels are not compared directly.
    # ======================================================

    {
        "name": "label_corruption",
        "dataset": "cifar100",
        "architecture": "resnet34",

        "groups": {
            "normal": {
                "path": "aug1",
                "recursive": True,
                "selector": {
                    "type": "checkpoint",
                    "value": "final",
                },
            },

            "corrupt25": {
                "path": "aug1/corrupt/25",
                "recursive": True,
                "selector": {
                    "type": "prf",
                },
            },

            "corrupt50": {
                "path": "aug1/corrupt/50",
                "recursive": True,
                "selector": {
                    "type": "prf",
                },
            },

            "corrupt75": {
                "path": "aug1/corrupt/75",
                "recursive": True,
                "selector": {
                    "type": "prf",
                },
            },
        },

        "comparisons": [
            {
                "name": "normal_vs_normal",
                "type": "within",
                "group": "normal",

                "group_A": "normal",
                "group_B": "normal",
                "augmentation_A": "aug1",
                "augmentation_B": "aug1",
                "corruption_A": "normal",
                "corruption_B": "normal",
                "checkpoint_A": "final",
                "checkpoint_B": "final",
                "model_A_architecture": "resnet34",
                "model_B_architecture": "resnet34",
            },

            {
                "name": "corrupt25_vs_normal",
                "type": "between",
                "group_a": "corrupt25",
                "group_b": "normal",

                "group_A": "corrupt25",
                "group_B": "normal",
                "augmentation_A": "aug1",
                "augmentation_B": "aug1",
                "corruption_A": "25%",
                "corruption_B": "normal",
                "checkpoint_A": "corrupt25",
                "checkpoint_B": "final",
                "model_A_architecture": "resnet34",
                "model_B_architecture": "resnet34",
            },

            {
                "name": "corrupt50_vs_normal",
                "type": "between",
                "group_a": "corrupt50",
                "group_b": "normal",

                "group_A": "corrupt50",
                "group_B": "normal",
                "augmentation_A": "aug1",
                "augmentation_B": "aug1",
                "corruption_A": "50%",
                "corruption_B": "normal",
                "checkpoint_A": "corrupt50",
                "checkpoint_B": "final",
                "model_A_architecture": "resnet34",
                "model_B_architecture": "resnet34",
            },

            {
                "name": "corrupt75_vs_normal",
                "type": "between",
                "group_a": "corrupt75",
                "group_b": "normal",

                "group_A": "corrupt75",
                "group_B": "normal",
                "augmentation_A": "aug1",
                "augmentation_B": "aug1",
                "corruption_A": "75%",
                "corruption_B": "normal",
                "checkpoint_A": "corrupt75",
                "checkpoint_B": "final",
                "model_A_architecture": "resnet34",
                "model_B_architecture": "resnet34",
            },
        ],
    },

    # ======================================================
    # NEW - Augmentation: tinyimagenet / vit_tiny
    # ======================================================

    {
        "name": "augmentation",
        "dataset": "tinyimagenet",
        "architecture": "vit_tiny",

        "groups": {
            "aug1": {
                "path": "aug1",
                "recursive": True,
                "selector": {
                    "type": "checkpoint",
                    "value": "final",
                },
            },

            "aug2": {
                "path": "aug2",
                "recursive": True,
                "selector": {
                    "type": "checkpoint",
                    "value": "final",
                },
            },
        },

        "comparisons": [
            {
                "name": "within_aug1",
                "type": "within",
                "group": "aug1",

                "group_A": "aug1",
                "group_B": "aug1",
                "augmentation_A": "aug1",
                "augmentation_B": "aug1",
                "checkpoint_A": "final",
                "checkpoint_B": "final",
                "model_A_architecture": "vit_tiny",
                "model_B_architecture": "vit_tiny",
            },

            {
                "name": "within_aug2",
                "type": "within",
                "group": "aug2",

                "group_A": "aug2",
                "group_B": "aug2",
                "augmentation_A": "aug2",
                "augmentation_B": "aug2",
                "checkpoint_A": "final",
                "checkpoint_B": "final",
                "model_A_architecture": "vit_tiny",
                "model_B_architecture": "vit_tiny",
            },

            {
                "name": "between_aug1_aug2",
                "type": "between",
                "group_a": "aug1",
                "group_b": "aug2",

                "group_A": "aug1",
                "group_B": "aug2",
                "augmentation_A": "aug1",
                "augmentation_B": "aug2",
                "checkpoint_A": "final",
                "checkpoint_B": "final",
                "model_A_architecture": "vit_tiny",
                "model_B_architecture": "vit_tiny",
            },
        ],
    },

    # ======================================================
    # NEW - Training Epoch: tinyimagenet / vit_tiny
    #
    # Matched comparison: each snapshot is compared only
    # with the final PRF from the same model folder.
    # ======================================================

    {
        "name": "training_epoch",
        "dataset": "tinyimagenet",
        "architecture": "vit_tiny",

        "groups": {
            "epoch24": {
                "path": "aug1",
                "recursive": True,
                "selector": {
                    "type": "checkpoint",
                    "value": "24",
                },
            },

            "epoch50": {
                "path": "aug1",
                "recursive": True,
                "selector": {
                    "type": "checkpoint",
                    "value": "50",
                },
            },

            "epoch75": {
                "path": "aug1",
                "recursive": True,
                "selector": {
                    "type": "checkpoint",
                    "value": "75",
                },
            },

            "final": {
                "path": "aug1",
                "recursive": True,
                "selector": {
                    "type": "checkpoint",
                    "value": "final",
                },
            },
        },

        "comparisons": [
            {
                "name": "epoch25_vs_final",
                "type": "matched",
                "group_a": "epoch25",
                "group_b": "final",

                "group_A": "epoch25",
                "group_B": "final",
                "checkpoint_A": "25",
                "checkpoint_B": "final",
                "model_A_architecture": "vit_tiny",
                "model_B_architecture": "vit_tiny",
            },

            {
                "name": "epoch50_vs_final",
                "type": "matched",
                "group_a": "epoch50",
                "group_b": "final",

                "group_A": "epoch50",
                "group_B": "final",
                "checkpoint_A": "50",
                "checkpoint_B": "final",
                "model_A_architecture": "vit_tiny",
                "model_B_architecture": "vit_tiny",
            },

            {
                "name": "epoch75_vs_final",
                "type": "matched",
                "group_a": "epoch75",
                "group_b": "final",

                "group_A": "epoch75",
                "group_B": "final",
                "checkpoint_A": "75",
                "checkpoint_B": "final",
                "model_A_architecture": "vit_tiny",
                "model_B_architecture": "vit_tiny",
            },
        ],
    },

    # ======================================================
    # NEW - Label Corruption: tinyimagenet / vit_tiny
    #
    # Corrupted models are compared only with normal final
    # models. Corruption levels are not compared directly.
    # ======================================================

    {
        "name": "label_corruption",
        "dataset": "tinyimagenet",
        "architecture": "vit_tiny",

        "groups": {
            "normal": {
                "path": "aug1",
                "recursive": True,
                "selector": {
                    "type": "checkpoint",
                    "value": "final",
                },
            },

            "corrupt25": {
                "path": "aug1/corrupt/25",
                "recursive": True,
                "selector": {
                    "type": "prf",
                },
            },

            "corrupt50": {
                "path": "aug1/corrupt/50",
                "recursive": True,
                "selector": {
                    "type": "prf",
                },
            },

            "corrupt75": {
                "path": "aug1/corrupt/75",
                "recursive": True,
                "selector": {
                    "type": "prf",
                },
            },
        },

        "comparisons": [
            {
                "name": "normal_vs_normal",
                "type": "within",
                "group": "normal",

                "group_A": "normal",
                "group_B": "normal",
                "augmentation_A": "aug1",
                "augmentation_B": "aug1",
                "corruption_A": "normal",
                "corruption_B": "normal",
                "checkpoint_A": "final",
                "checkpoint_B": "final",
                "model_A_architecture": "vit_tiny",
                "model_B_architecture": "vit_tiny",
            },

            {
                "name": "corrupt25_vs_normal",
                "type": "between",
                "group_a": "corrupt25",
                "group_b": "normal",

                "group_A": "corrupt25",
                "group_B": "normal",
                "augmentation_A": "aug1",
                "augmentation_B": "aug1",
                "corruption_A": "25%",
                "corruption_B": "normal",
                "checkpoint_A": "corrupt25",
                "checkpoint_B": "final",
                "model_A_architecture": "vit_tiny",
                "model_B_architecture": "vit_tiny",
            },

            {
                "name": "corrupt50_vs_normal",
                "type": "between",
                "group_a": "corrupt50",
                "group_b": "normal",

                "group_A": "corrupt50",
                "group_B": "normal",
                "augmentation_A": "aug1",
                "augmentation_B": "aug1",
                "corruption_A": "50%",
                "corruption_B": "normal",
                "checkpoint_A": "corrupt50",
                "checkpoint_B": "final",
                "model_A_architecture": "vit_tiny",
                "model_B_architecture": "vit_tiny",
            },

            {
                "name": "corrupt75_vs_normal",
                "type": "between",
                "group_a": "corrupt75",
                "group_b": "normal",

                "group_A": "corrupt75",
                "group_B": "normal",
                "augmentation_A": "aug1",
                "augmentation_B": "aug1",
                "corruption_A": "75%",
                "corruption_B": "normal",
                "checkpoint_A": "corrupt75",
                "checkpoint_B": "final",
                "model_A_architecture": "vit_tiny",
                "model_B_architecture": "vit_tiny",
            },
        ],
    },

    # ======================================================
    # NEW - Augmentation: tinyimagenet / resnet50
    # ======================================================

    {
        "name": "augmentation",
        "dataset": "tinyimagenet",
        "architecture": "resnet50",

        "groups": {
            "aug1": {
                "path": "aug1",
                "recursive": True,
                "selector": {
                    "type": "checkpoint",
                    "value": "final",
                },
            },

            "aug2": {
                "path": "aug2",
                "recursive": True,
                "selector": {
                    "type": "checkpoint",
                    "value": "final",
                },
            },
        },

        "comparisons": [
            {
                "name": "within_aug1",
                "type": "within",
                "group": "aug1",

                "group_A": "aug1",
                "group_B": "aug1",
                "augmentation_A": "aug1",
                "augmentation_B": "aug1",
                "checkpoint_A": "final",
                "checkpoint_B": "final",
                "model_A_architecture": "resnet50",
                "model_B_architecture": "resnet50",
            },

            {
                "name": "within_aug2",
                "type": "within",
                "group": "aug2",

                "group_A": "aug2",
                "group_B": "aug2",
                "augmentation_A": "aug2",
                "augmentation_B": "aug2",
                "checkpoint_A": "final",
                "checkpoint_B": "final",
                "model_A_architecture": "resnet50",
                "model_B_architecture": "resnet50",
            },

            {
                "name": "between_aug1_aug2",
                "type": "between",
                "group_a": "aug1",
                "group_b": "aug2",

                "group_A": "aug1",
                "group_B": "aug2",
                "augmentation_A": "aug1",
                "augmentation_B": "aug2",
                "checkpoint_A": "final",
                "checkpoint_B": "final",
                "model_A_architecture": "resnet50",
                "model_B_architecture": "resnet50",
            },
        ],
    },

    # ======================================================
    # NEW - Training Epoch: tinyimagenet / resnet50
    #
    # Matched comparison: each snapshot is compared only
    # with the final PRF from the same model folder.
    # ======================================================

    {
        "name": "training_epoch",
        "dataset": "tinyimagenet",
        "architecture": "resnet50",

        "groups": {
            "epoch24": {
                "path": "aug1",
                "recursive": True,
                "selector": {
                    "type": "checkpoint",
                    "value": "24",
                },
            },

            "epoch50": {
                "path": "aug1",
                "recursive": True,
                "selector": {
                    "type": "checkpoint",
                    "value": "50",
                },
            },

            "epoch75": {
                "path": "aug1",
                "recursive": True,
                "selector": {
                    "type": "checkpoint",
                    "value": "75",
                },
            },

            "final": {
                "path": "aug1",
                "recursive": True,
                "selector": {
                    "type": "checkpoint",
                    "value": "final",
                },
            },
        },

        "comparisons": [
            {
                "name": "epoch25_vs_final",
                "type": "matched",
                "group_a": "epoch25",
                "group_b": "final",

                "group_A": "epoch25",
                "group_B": "final",
                "checkpoint_A": "25",
                "checkpoint_B": "final",
                "model_A_architecture": "resnet50",
                "model_B_architecture": "resnet50",
            },

            {
                "name": "epoch50_vs_final",
                "type": "matched",
                "group_a": "epoch50",
                "group_b": "final",

                "group_A": "epoch50",
                "group_B": "final",
                "checkpoint_A": "50",
                "checkpoint_B": "final",
                "model_A_architecture": "resnet50",
                "model_B_architecture": "resnet50",
            },

            {
                "name": "epoch75_vs_final",
                "type": "matched",
                "group_a": "epoch75",
                "group_b": "final",

                "group_A": "epoch75",
                "group_B": "final",
                "checkpoint_A": "75",
                "checkpoint_B": "final",
                "model_A_architecture": "resnet50",
                "model_B_architecture": "resnet50",
            },
        ],
    },

    # ======================================================
    # NEW - Label Corruption: tinyimagenet / resnet50
    #
    # Corrupted models are compared only with normal final
    # models. Corruption levels are not compared directly.
    # ======================================================

    {
        "name": "label_corruption",
        "dataset": "tinyimagenet",
        "architecture": "resnet50",

        "groups": {
            "normal": {
                "path": "aug1",
                "recursive": True,
                "selector": {
                    "type": "checkpoint",
                    "value": "final",
                },
            },

            "corrupt25": {
                "path": "aug1/corrupt/25",
                "recursive": True,
                "selector": {
                    "type": "prf",
                },
            },

            "corrupt50": {
                "path": "aug1/corrupt/50",
                "recursive": True,
                "selector": {
                    "type": "prf",
                },
            },

            "corrupt75": {
                "path": "aug1/corrupt/75",
                "recursive": True,
                "selector": {
                    "type": "prf",
                },
            },
        },

        "comparisons": [
            {
                "name": "normal_vs_normal",
                "type": "within",
                "group": "normal",

                "group_A": "normal",
                "group_B": "normal",
                "augmentation_A": "aug1",
                "augmentation_B": "aug1",
                "corruption_A": "normal",
                "corruption_B": "normal",
                "checkpoint_A": "final",
                "checkpoint_B": "final",
                "model_A_architecture": "resnet50",
                "model_B_architecture": "resnet50",
            },

            {
                "name": "corrupt25_vs_normal",
                "type": "between",
                "group_a": "corrupt25",
                "group_b": "normal",

                "group_A": "corrupt25",
                "group_B": "normal",
                "augmentation_A": "aug1",
                "augmentation_B": "aug1",
                "corruption_A": "25%",
                "corruption_B": "normal",
                "checkpoint_A": "corrupt25",
                "checkpoint_B": "final",
                "model_A_architecture": "resnet50",
                "model_B_architecture": "resnet50",
            },

            {
                "name": "corrupt50_vs_normal",
                "type": "between",
                "group_a": "corrupt50",
                "group_b": "normal",

                "group_A": "corrupt50",
                "group_B": "normal",
                "augmentation_A": "aug1",
                "augmentation_B": "aug1",
                "corruption_A": "50%",
                "corruption_B": "normal",
                "checkpoint_A": "corrupt50",
                "checkpoint_B": "final",
                "model_A_architecture": "resnet50",
                "model_B_architecture": "resnet50",
            },

            {
                "name": "corrupt75_vs_normal",
                "type": "between",
                "group_a": "corrupt75",
                "group_b": "normal",

                "group_A": "corrupt75",
                "group_B": "normal",
                "augmentation_A": "aug1",
                "augmentation_B": "aug1",
                "corruption_A": "75%",
                "corruption_B": "normal",
                "checkpoint_A": "corrupt75",
                "checkpoint_B": "final",
                "model_A_architecture": "resnet50",
                "model_B_architecture": "resnet50",
            },
        ],
    },

    # ======================================================
    # NEW - Architecture: CIFAR-100
    #
    # aug1 and aug2 are evaluated separately.
    # ======================================================

    {
        "name": "architecture",
        "dataset": "cifar100",

        "architectures": [
            "resnet34",
            "vgg16",
            "densenet121",
        ],

        "groups": {

            "resnet34_aug1": {
                "architecture": "resnet34",
                "path": "aug1",
                "recursive": True,
                "selector": {
                    "type": "checkpoint",
                    "value": "final",
                },
            },
            "resnet34_aug2": {
                "architecture": "resnet34",
                "path": "aug2",
                "recursive": True,
                "selector": {
                    "type": "checkpoint",
                    "value": "final",
                },
            },
            "vgg16_aug1": {
                "architecture": "vgg16",
                "path": "aug1",
                "recursive": True,
                "selector": {
                    "type": "checkpoint",
                    "value": "final",
                },
            },
            "vgg16_aug2": {
                "architecture": "vgg16",
                "path": "aug2",
                "recursive": True,
                "selector": {
                    "type": "checkpoint",
                    "value": "final",
                },
            },
            "densenet121_aug1": {
                "architecture": "densenet121",
                "path": "aug1",
                "recursive": True,
                "selector": {
                    "type": "checkpoint",
                    "value": "final",
                },
            },
            "densenet121_aug2": {
                "architecture": "densenet121",
                "path": "aug2",
                "recursive": True,
                "selector": {
                    "type": "checkpoint",
                    "value": "final",
                },
            },
        },

        "comparisons": [

            {
                "name": "aug1_within_resnet34",
                "type": "within",
                "group": "resnet34_aug1",

                "group_A": "resnet34_aug1",
                "group_B": "resnet34_aug1",
                "architecture_A": "resnet34",
                "architecture_B": "resnet34",
                "augmentation_A": "aug1",
                "augmentation_B": "aug1",
                "checkpoint_A": "final",
                "checkpoint_B": "final",
                "model_A_architecture": "resnet34",
                "model_B_architecture": "resnet34",
            },
            {
                "name": "aug1_within_vgg16",
                "type": "within",
                "group": "vgg16_aug1",

                "group_A": "vgg16_aug1",
                "group_B": "vgg16_aug1",
                "architecture_A": "vgg16",
                "architecture_B": "vgg16",
                "augmentation_A": "aug1",
                "augmentation_B": "aug1",
                "checkpoint_A": "final",
                "checkpoint_B": "final",
                "model_A_architecture": "vgg16",
                "model_B_architecture": "vgg16",
            },
            {
                "name": "aug1_within_densenet121",
                "type": "within",
                "group": "densenet121_aug1",

                "group_A": "densenet121_aug1",
                "group_B": "densenet121_aug1",
                "architecture_A": "densenet121",
                "architecture_B": "densenet121",
                "augmentation_A": "aug1",
                "augmentation_B": "aug1",
                "checkpoint_A": "final",
                "checkpoint_B": "final",
                "model_A_architecture": "densenet121",
                "model_B_architecture": "densenet121",
            },
            {
                "name": "aug1_between_resnet34_vgg16",
                "type": "between",
                "group_a": "resnet34_aug1",
                "group_b": "vgg16_aug1",

                "group_A": "resnet34_aug1",
                "group_B": "vgg16_aug1",
                "architecture_A": "resnet34",
                "architecture_B": "vgg16",
                "augmentation_A": "aug1",
                "augmentation_B": "aug1",
                "checkpoint_A": "final",
                "checkpoint_B": "final",
                "model_A_architecture": "resnet34",
                "model_B_architecture": "vgg16",
            },
            {
                "name": "aug1_between_resnet34_densenet121",
                "type": "between",
                "group_a": "resnet34_aug1",
                "group_b": "densenet121_aug1",

                "group_A": "resnet34_aug1",
                "group_B": "densenet121_aug1",
                "architecture_A": "resnet34",
                "architecture_B": "densenet121",
                "augmentation_A": "aug1",
                "augmentation_B": "aug1",
                "checkpoint_A": "final",
                "checkpoint_B": "final",
                "model_A_architecture": "resnet34",
                "model_B_architecture": "densenet121",
            },
            {
                "name": "aug1_between_vgg16_densenet121",
                "type": "between",
                "group_a": "vgg16_aug1",
                "group_b": "densenet121_aug1",

                "group_A": "vgg16_aug1",
                "group_B": "densenet121_aug1",
                "architecture_A": "vgg16",
                "architecture_B": "densenet121",
                "augmentation_A": "aug1",
                "augmentation_B": "aug1",
                "checkpoint_A": "final",
                "checkpoint_B": "final",
                "model_A_architecture": "vgg16",
                "model_B_architecture": "densenet121",
            },
            {
                "name": "aug2_within_resnet34",
                "type": "within",
                "group": "resnet34_aug2",

                "group_A": "resnet34_aug2",
                "group_B": "resnet34_aug2",
                "architecture_A": "resnet34",
                "architecture_B": "resnet34",
                "augmentation_A": "aug2",
                "augmentation_B": "aug2",
                "checkpoint_A": "final",
                "checkpoint_B": "final",
                "model_A_architecture": "resnet34",
                "model_B_architecture": "resnet34",
            },
            {
                "name": "aug2_within_vgg16",
                "type": "within",
                "group": "vgg16_aug2",

                "group_A": "vgg16_aug2",
                "group_B": "vgg16_aug2",
                "architecture_A": "vgg16",
                "architecture_B": "vgg16",
                "augmentation_A": "aug2",
                "augmentation_B": "aug2",
                "checkpoint_A": "final",
                "checkpoint_B": "final",
                "model_A_architecture": "vgg16",
                "model_B_architecture": "vgg16",
            },
            {
                "name": "aug2_within_densenet121",
                "type": "within",
                "group": "densenet121_aug2",

                "group_A": "densenet121_aug2",
                "group_B": "densenet121_aug2",
                "architecture_A": "densenet121",
                "architecture_B": "densenet121",
                "augmentation_A": "aug2",
                "augmentation_B": "aug2",
                "checkpoint_A": "final",
                "checkpoint_B": "final",
                "model_A_architecture": "densenet121",
                "model_B_architecture": "densenet121",
            },
            {
                "name": "aug2_between_resnet34_vgg16",
                "type": "between",
                "group_a": "resnet34_aug2",
                "group_b": "vgg16_aug2",

                "group_A": "resnet34_aug2",
                "group_B": "vgg16_aug2",
                "architecture_A": "resnet34",
                "architecture_B": "vgg16",
                "augmentation_A": "aug2",
                "augmentation_B": "aug2",
                "checkpoint_A": "final",
                "checkpoint_B": "final",
                "model_A_architecture": "resnet34",
                "model_B_architecture": "vgg16",
            },
            {
                "name": "aug2_between_resnet34_densenet121",
                "type": "between",
                "group_a": "resnet34_aug2",
                "group_b": "densenet121_aug2",

                "group_A": "resnet34_aug2",
                "group_B": "densenet121_aug2",
                "architecture_A": "resnet34",
                "architecture_B": "densenet121",
                "augmentation_A": "aug2",
                "augmentation_B": "aug2",
                "checkpoint_A": "final",
                "checkpoint_B": "final",
                "model_A_architecture": "resnet34",
                "model_B_architecture": "densenet121",
            },
            {
                "name": "aug2_between_vgg16_densenet121",
                "type": "between",
                "group_a": "vgg16_aug2",
                "group_b": "densenet121_aug2",

                "group_A": "vgg16_aug2",
                "group_B": "densenet121_aug2",
                "architecture_A": "vgg16",
                "architecture_B": "densenet121",
                "augmentation_A": "aug2",
                "augmentation_B": "aug2",
                "checkpoint_A": "final",
                "checkpoint_B": "final",
                "model_A_architecture": "vgg16",
                "model_B_architecture": "densenet121",
            },
        ],
    },

    # ======================================================
    # NEW - Label Corruption: food101 / vit_small
    #
    # Corrupted models are compared only with normal final
    # models. Corruption levels are not compared directly.
    # ======================================================

    {
        "name": "label_corruption",
        "dataset": "food101",
        "architecture": "vit_small",

        "groups": {
            "normal": {
                "path": "aug1",
                "recursive": True,
                "selector": {
                    "type": "checkpoint",
                    "value": "final",
                },
            },

            "corrupt25": {
                "path": "aug1/corrupt/25",
                "recursive": True,
                "selector": {
                    "type": "prf",
                },
            },

            "corrupt50": {
                "path": "aug1/corrupt/50",
                "recursive": True,
                "selector": {
                    "type": "prf",
                },
            },

            "corrupt75": {
                "path": "aug1/corrupt/75",
                "recursive": True,
                "selector": {
                    "type": "prf",
                },
            },
        },

        "comparisons": [
            {
                "name": "normal_vs_normal",
                "type": "within",
                "group": "normal",

                "group_A": "normal",
                "group_B": "normal",
                "augmentation_A": "aug1",
                "augmentation_B": "aug1",
                "corruption_A": "normal",
                "corruption_B": "normal",
                "checkpoint_A": "final",
                "checkpoint_B": "final",
                "model_A_architecture": "vit_small",
                "model_B_architecture": "vit_small",
            },

            {
                "name": "corrupt25_vs_normal",
                "type": "between",
                "group_a": "corrupt25",
                "group_b": "normal",

                "group_A": "corrupt25",
                "group_B": "normal",
                "augmentation_A": "aug1",
                "augmentation_B": "aug1",
                "corruption_A": "25%",
                "corruption_B": "normal",
                "checkpoint_A": "corrupt25",
                "checkpoint_B": "final",
                "model_A_architecture": "vit_small",
                "model_B_architecture": "vit_small",
            },

            {
                "name": "corrupt50_vs_normal",
                "type": "between",
                "group_a": "corrupt50",
                "group_b": "normal",

                "group_A": "corrupt50",
                "group_B": "normal",
                "augmentation_A": "aug1",
                "augmentation_B": "aug1",
                "corruption_A": "50%",
                "corruption_B": "normal",
                "checkpoint_A": "corrupt50",
                "checkpoint_B": "final",
                "model_A_architecture": "vit_small",
                "model_B_architecture": "vit_small",
            },

            {
                "name": "corrupt75_vs_normal",
                "type": "between",
                "group_a": "corrupt75",
                "group_b": "normal",

                "group_A": "corrupt75",
                "group_B": "normal",
                "augmentation_A": "aug1",
                "augmentation_B": "aug1",
                "corruption_A": "75%",
                "corruption_B": "normal",
                "checkpoint_A": "corrupt75",
                "checkpoint_B": "final",
                "model_A_architecture": "vit_small",
                "model_B_architecture": "vit_small",
            },
        ],
    },

    # ======================================================
    # NEW - Label Corruption: caltech101 / vgg19
    #
    # Corrupted models are compared only with normal final
    # models. Corruption levels are not compared directly.
    # ======================================================

    {
        "name": "label_corruption",
        "dataset": "caltech101",
        "architecture": "vgg19",

        "groups": {
            "normal": {
                "path": "aug1",
                "recursive": True,
                "selector": {
                    "type": "checkpoint",
                    "value": "final",
                },
            },

            "corrupt25": {
                "path": "aug1/corrupt/25",
                "recursive": True,
                "selector": {
                    "type": "prf",
                },
            },

            "corrupt50": {
                "path": "aug1/corrupt/50",
                "recursive": True,
                "selector": {
                    "type": "prf",
                },
            },

            "corrupt75": {
                "path": "aug1/corrupt/75",
                "recursive": True,
                "selector": {
                    "type": "prf",
                },
            },
        },

        "comparisons": [
            {
                "name": "normal_vs_normal",
                "type": "within",
                "group": "normal",

                "group_A": "normal",
                "group_B": "normal",
                "augmentation_A": "aug1",
                "augmentation_B": "aug1",
                "corruption_A": "normal",
                "corruption_B": "normal",
                "checkpoint_A": "final",
                "checkpoint_B": "final",
                "model_A_architecture": "vgg19",
                "model_B_architecture": "vgg19",
            },

            {
                "name": "corrupt25_vs_normal",
                "type": "between",
                "group_a": "corrupt25",
                "group_b": "normal",

                "group_A": "corrupt25",
                "group_B": "normal",
                "augmentation_A": "aug1",
                "augmentation_B": "aug1",
                "corruption_A": "25%",
                "corruption_B": "normal",
                "checkpoint_A": "corrupt25",
                "checkpoint_B": "final",
                "model_A_architecture": "vgg19",
                "model_B_architecture": "vgg19",
            },

            {
                "name": "corrupt50_vs_normal",
                "type": "between",
                "group_a": "corrupt50",
                "group_b": "normal",

                "group_A": "corrupt50",
                "group_B": "normal",
                "augmentation_A": "aug1",
                "augmentation_B": "aug1",
                "corruption_A": "50%",
                "corruption_B": "normal",
                "checkpoint_A": "corrupt50",
                "checkpoint_B": "final",
                "model_A_architecture": "vgg19",
                "model_B_architecture": "vgg19",
            },

            {
                "name": "corrupt75_vs_normal",
                "type": "between",
                "group_a": "corrupt75",
                "group_b": "normal",

                "group_A": "corrupt75",
                "group_B": "normal",
                "augmentation_A": "aug1",
                "augmentation_B": "aug1",
                "corruption_A": "75%",
                "corruption_B": "normal",
                "checkpoint_A": "corrupt75",
                "checkpoint_B": "final",
                "model_A_architecture": "vgg19",
                "model_B_architecture": "vgg19",
            },
        ],
    },

]
