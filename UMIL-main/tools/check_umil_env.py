#!/usr/bin/env python
"""Validate the UMIL runtime environment."""

from __future__ import print_function

import argparse
import importlib
import os
import shutil
import sys


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

if "MPLCONFIGDIR" not in os.environ:
    os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib-umil"

REQUIRED_MODULES = [
    ("torch", "torch"),
    ("torchvision", "torchvision"),
    ("mmcv", "mmcv"),
    ("decord", "decord"),
    ("apex", "apex"),
    ("yacs", "yacs"),
    ("pandas", "pandas"),
    ("cv2", "opencv-python-headless"),
    ("einops", "einops"),
    ("ftfy", "ftfy"),
    ("timm", "timm"),
    ("sklearn", "scikit-learn"),
    ("scipy", "scipy"),
    ("matplotlib", "matplotlib"),
]

REQUIRED_EXECUTABLES = [
    "ffmpeg",
    "torchrun",
]


def import_required(allow_missing_apex):
    failed = []
    for module_name, package_name in REQUIRED_MODULES:
        try:
            module = importlib.import_module(module_name)
            version = getattr(module, "__version__", "unknown")
            print("{:<12} ok ({})".format(package_name, version))
        except Exception as exc:
            if allow_missing_apex and module_name == "apex":
                print("{:<12} missing but allowed ({})".format(package_name, exc))
                continue
            failed.append((package_name, exc))
            print("{:<12} FAILED ({})".format(package_name, exc))

    try:
        from apex import amp  # noqa: F401
        print("{:<12} ok".format("apex.amp"))
    except Exception as exc:
        if allow_missing_apex:
            print("{:<12} missing but allowed ({})".format("apex.amp", exc))
        else:
            failed.append(("apex.amp", exc))
            print("{:<12} FAILED ({})".format("apex.amp", exc))

    return failed


def check_cuda(allow_cpu):
    import torch

    print("torch version:", torch.__version__)
    print("torch cuda build:", getattr(torch.version, "cuda", None))
    available = torch.cuda.is_available()
    print("cuda available:", available)

    if available:
        print("cuda device count:", torch.cuda.device_count())
        print("cuda device 0:", torch.cuda.get_device_name(0))
        return True

    if allow_cpu:
        return True
    return False


def check_executables():
    failed = []
    for name in REQUIRED_EXECUTABLES:
        path = shutil.which(name)
        if path:
            print("{:<12} ok ({})".format(name, path))
        else:
            failed.append((name, "not found on PATH"))
            print("{:<12} FAILED (not found on PATH)".format(name))
    return failed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help="Do not fail when torch cannot see a CUDA GPU.",
    )
    parser.add_argument(
        "--allow-missing-apex",
        action="store_true",
        help="Do not fail if Apex is not importable.",
    )
    args = parser.parse_args()

    failed = import_required(args.allow_missing_apex)
    failed.extend(check_executables())
    cuda_ok = False
    try:
        cuda_ok = check_cuda(args.allow_cpu)
    except Exception as exc:
        print("cuda check FAILED ({})".format(exc))

    if failed:
        print("")
        print("Missing or broken packages:")
        for package_name, exc in failed:
            print("- {}: {}".format(package_name, exc))

    if failed or not cuda_ok:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
