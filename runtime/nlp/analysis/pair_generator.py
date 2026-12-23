"""
Pair Generator for Grounding Experiments

Responsibilities:
    - Find PRF files according to experiment configuration
    - Generate within-group pairs
    - Generate between-group pairs
    - Generate matched pairs

This module does NOT:
    - load PRF contents
    - compute CFLC
    - save Excel files
"""
from project_paths import legacy_path, input_root, runtime_root

from pathlib import Path
from itertools import combinations


# ==========================================================
# Path
# ==========================================================

PRF_ROOT = Path(
    legacy_path('saved_prfs')
)


# ==========================================================
# 1. Find PRF files
# ==========================================================

def find_prf_files(
    dataset,
    architecture,
    group_config,
):
    """
    Find PRF files according to one group configuration.

    Supported selectors:

        checkpoint:
            e.g. final, 10, 20, 30

        prf:
            all .npz files under the directory

        filename:
            exact filename

        pattern:
            glob pattern

    Returns:
        list[Path]
    """

    group_path = group_config["path"]

    root = (
        PRF_ROOT
        / dataset
        / architecture
        / group_path
    )

    if not root.exists():
        raise FileNotFoundError(
            f"PRF directory does not exist:\n{root}"
        )

    recursive = group_config.get(
        "recursive",
        True
    )

    selector = group_config.get(
        "selector",
        {}
    )

    selector_type = selector.get(
        "type"
    )

    files = []

    # ------------------------------------------------------
    # Search scope
    # ------------------------------------------------------

    if recursive:
        search_pattern = "**/*.npz"
    else:
        search_pattern = "*.npz"

    all_files = sorted(
        root.glob(search_pattern)
    )

    # ------------------------------------------------------
    # Selector: checkpoint
    #
    # Examples:
    #     final_prf.npz
    #     10_prf.npz
    # ------------------------------------------------------

    if selector_type == "checkpoint":

        value = str(
            selector["value"]
        )

        target_name = (
            f"{value}_prf.npz"
        )

        files = [
            path
            for path in all_files
            if path.name == target_name
        ]

    # ------------------------------------------------------
    # Selector: all PRF files
    # ------------------------------------------------------

    elif selector_type == "prf":

        files = all_files

    # ------------------------------------------------------
    # Selector: exact filename
    # ------------------------------------------------------

    elif selector_type == "filename":

        filename = selector["value"]

        files = [
            path
            for path in all_files
            if path.name == filename
        ]

    # ------------------------------------------------------
    # Selector: glob pattern
    # ------------------------------------------------------

    elif selector_type == "pattern":

        pattern = selector["value"]

        files = sorted(
            root.glob(
                pattern
                if recursive
                else pattern
            )
        )

    else:

        raise ValueError(
            f"Unknown selector type: "
            f"{selector_type}"
        )

    return sorted(files)


# ==========================================================
# 2. Generate within-group pairs
# ==========================================================

def generate_within_pairs(
    files,
    group_name=None,
    root=None,
):
    """
    Generate all unordered pairs inside one group.

    Example:

        A
        B
        C

    produces:

        A-B
        A-C
        B-C
    """

    pairs = []

    for file_a, file_b in combinations(
        files,
        2
    ):

        pairs.append({

            "file_a": file_a,

            "file_b": file_b,

            "type": "within",

            "group_a": group_name,

            "group_b": group_name,

        })

    return pairs


# ==========================================================
# 3. Generate between-group pairs
# ==========================================================

def generate_between_pairs(
    files_a,
    files_b,
    group_a=None,
    group_b=None,
    root=None,
):
    """
    Generate Cartesian-product pairs between
    two groups.

    Example:

        Group A:
            A1
            A2

        Group B:
            B1
            B2

    produces:

        A1-B1
        A1-B2
        A2-B1
        A2-B2
    """

    pairs = []

    for file_a in files_a:

        for file_b in files_b:

            pairs.append({

                "file_a": file_a,

                "file_b": file_b,

                "type": "between",

                "group_a": group_a,

                "group_b": group_b,

            })

    return pairs


# ==========================================================
# 4. Extract model identity
# ==========================================================

def get_model_identity(
    path,
    group_root,
):
    """
    Return the relative parent directory of a PRF file.

    Example:

        root/
        ├── model1/
        │   └── 10_prf.npz

    returns:

        model1

    For:

        root/
        └── model2/
            └── final_prf.npz

    returns:

        model2
    """

    relative = path.relative_to(
        group_root
    )

    return relative.parent


# ==========================================================
# 5. Generate matched pairs
# ==========================================================

def generate_matched_pairs(
    files_a,
    files_b,
    group_a=None,
    group_b=None,
    root_a=None,
    root_b=None,
):
    """
    Generate matched pairs according to the same
    relative model directory.

    This is mainly used for training-epoch experiments.

    Example:

        aug1/model1/10_prf.npz
        aug1/model1/final_prf.npz

        aug1/model2/10_prf.npz
        aug1/model2/final_prf.npz

    produces:

        model1/10  <->  model1/final
        model2/10  <->  model2/final

    It will NOT produce cross-model pairs such as:

        model1/10 <-> model2/final
    """

    if root_a is None:
        raise ValueError(
            "root_a is required for matched pairs."
        )

    if root_b is None:
        raise ValueError(
            "root_b is required for matched pairs."
        )

    # ------------------------------------------------------
    # Build identity -> file mapping
    # ------------------------------------------------------

    map_a = {}

    for path in files_a:

        identity = get_model_identity(
            path,
            root_a
        )

        map_a[identity] = path

    map_b = {}

    for path in files_b:

        identity = get_model_identity(
            path,
            root_b
        )

        map_b[identity] = path

    # ------------------------------------------------------
    # Find common identities
    # ------------------------------------------------------

    common_ids = sorted(
        set(map_a.keys())
        &
        set(map_b.keys())
    )

    pairs = []

    for identity in common_ids:

        file_a = map_a[identity]

        file_b = map_b[identity]

        pairs.append({

            "file_a": file_a,

            "file_b": file_b,

            "type": "matched",

            "group_a": group_a,

            "group_b": group_b,

            "match_id": str(identity),

        })

    return pairs


# ==========================================================
# 6. Generate pairs from one comparison configuration
# ==========================================================

def generate_comparison_pairs(
    comparison,
    group_files,
    group_roots,
):
    """
    Generate pairs for one comparison configuration.

    Supported types:

        within
        between
        matched
    """

    comparison_type = comparison["type"]

    # ------------------------------------------------------
    # Within
    # ------------------------------------------------------

    if comparison_type == "within":

        group_name = comparison["group"]

        files = group_files[
            group_name
        ]

        return generate_within_pairs(
            files=files,
            group_name=group_name,
            root=group_roots[
                group_name
            ],
        )

    # ------------------------------------------------------
    # Between
    # ------------------------------------------------------

    elif comparison_type == "between":

        group_a = comparison[
            "group_a"
        ]

        group_b = comparison[
            "group_b"
        ]

        return generate_between_pairs(
            files_a=group_files[group_a],
            files_b=group_files[group_b],
            group_a=group_a,
            group_b=group_b,
            root=group_roots[group_a],
        )

    # ------------------------------------------------------
    # Matched
    # ------------------------------------------------------

    elif comparison_type == "matched":

        group_a = comparison[
            "group_a"
        ]

        group_b = comparison[
            "group_b"
        ]

        return generate_matched_pairs(
            files_a=group_files[group_a],
            files_b=group_files[group_b],
            group_a=group_a,
            group_b=group_b,
            root_a=group_roots[group_a],
            root_b=group_roots[group_b],
        )

    else:

        raise ValueError(
            f"Unknown comparison type: "
            f"{comparison_type}"
        )


# ==========================================================
# 7. Load all groups of one experiment
# ==========================================================

def prepare_experiment_groups(
    experiment,
):
    """
    Find all PRF files required by one experiment.

    Returns:

        group_files
        group_roots
    """

    dataset = experiment[
        "dataset"
    ]

    architecture = experiment[
        "architecture"
    ]

    group_files = {}

    group_roots = {}

    for group_name, config in (
        experiment["groups"].items()
    ):

        group_path = config[
            "path"
        ]

        root = (
            PRF_ROOT
            / dataset
            / architecture
            / group_path
        )

        files = find_prf_files(
            dataset=dataset,
            architecture=architecture,
            group_config=config,
        )

        group_files[
            group_name
        ] = files

        group_roots[
            group_name
        ] = root

        print(
            f"[GROUP] {group_name}: "
            f"{len(files)} PRFs"
        )

    return (
        group_files,
        group_roots,
    )


# ==========================================================
# 8. Generate all pairs of one experiment
# ==========================================================

def generate_experiment_pairs(
    experiment,
):
    """
    Generate all comparison pairs defined
    by one grounding experiment.

    Returns:

        {
            comparison_name: [
                pair1,
                pair2,
                ...
            ]
        }
    """

    (
        group_files,
        group_roots,
    ) = prepare_experiment_groups(
        experiment
    )

    all_pairs = {}

    for comparison in (
        experiment["comparisons"]
    ):

        name = comparison[
            "name"
        ]

        pairs = generate_comparison_pairs(
            comparison=comparison,
            group_files=group_files,
            group_roots=group_roots,
        )

        all_pairs[
            name
        ] = pairs

        print(
            f"[PAIR] {name}: "
            f"{len(pairs)} pairs"
        )

    return all_pairs


# ==========================================================
# 9. Generate all grounding experiment pairs
# ==========================================================

def generate_all_grounding_pairs(
    experiments,
):
    """
    Generate pairs for all grounding experiments.

    Returns:

        {
            experiment_name:
                {
                    comparison_name:
                        [...]
                }
        }
    """

    results = {}

    for experiment in experiments:

        experiment_name = experiment[
            "name"
        ]

        print()
        print("=" * 70)
        print(
            f"Experiment: "
            f"{experiment_name}"
        )
        print("=" * 70)

        results[
            experiment_name
        ] = generate_experiment_pairs(
            experiment
        )

    return results