#!/usr/bin/env python3
"""Collect a portable, read-only Python/CUDA environment inventory."""
import argparse
import importlib.metadata as metadata
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

PACKAGES = [
    "torch", "torchvision", "torchaudio", "transformers", "datasets",
    "tokenizers", "accelerate", "timm", "numpy", "scipy", "scikit-learn",
    "pandas", "Pillow", "openpyxl", "safetensors", "huggingface-hub",
    "einops", "adversarial-robustness-toolbox", "torchattacks", "foolbox",
    "textattack", "nltk", "sentencepiece", "protobuf", "pyarrow",
]


def package_version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "Not installed"
    except Exception as exc:
        return f"Unknown ({type(exc).__name__}: {exc})"


def command_output(args):
    if not shutil.which(args[0]):
        return "Not available"
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=15, check=False)
        output = (result.stdout or result.stderr).strip()
        return output or f"No output (exit code {result.returncode})"
    except Exception as exc:
        return f"Unavailable ({type(exc).__name__}: {exc})"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True, choices=("vision", "nlp", "combined"))
    parser.add_argument("--output", type=Path, default=None, help="Optional report path; defaults to stdout")
    args = parser.parse_args()

    lines = [
        f"# Environment inventory: {args.label}",
        "",
        f"Collection time (UTC): {datetime.now(timezone.utc).isoformat()}",
        f"Platform: {platform.platform()}",
        f"System: {platform.system()} ({platform.machine()})",
        f"Python: {sys.version.replace(chr(10), ' ')}",
        "",
        "## GPU / CUDA",
        "",
        "### nvidia-smi",
        "```text",
        command_output(["nvidia-smi"]),
        "```",
        "",
        "### nvcc",
        "```text",
        command_output(["nvcc", "--version"]),
        "```",
        "",
        "### PyTorch runtime",
    ]
    try:
        import torch
        lines.extend([
            f"- torch: {torch.__version__}",
            f"- CUDA build: {torch.version.cuda}",
            f"- cuDNN: {torch.backends.cudnn.version()}",
            f"- CUDA available: {torch.cuda.is_available()}",
            f"- CUDA device count: {torch.cuda.device_count()}",
        ])
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                prop = torch.cuda.get_device_properties(i)
                lines.append(f"- GPU {i}: {torch.cuda.get_device_name(i)}; memory={prop.total_memory / 1024**3:.2f} GiB; capability={torch.cuda.get_device_capability(i)}")
    except Exception as exc:
        lines.append(f"- PyTorch runtime unavailable: {type(exc).__name__}: {exc}")

    lines.extend(["", "## Relevant package versions", "", "| Package | Version / status |", "|---|---|"])
    for package in PACKAGES:
        lines.append(f"| {package} | {package_version(package)} |")
    lines.extend([
        "",
        "## Notes",
        "",
        "This report describes the environment at collection time. Run it after activating the same Python/Conda environment used for the experiments. GPU visibility depends on the current container/session and does not prove which hardware was used in earlier runs.",
        "",
    ])
    report = "\n".join(lines)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")
        print(f"Saved environment report to: {args.output}")
    else:
        print(report)


if __name__ == "__main__":
    main()
