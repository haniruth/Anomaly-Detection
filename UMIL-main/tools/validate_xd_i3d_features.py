#!/usr/bin/env python
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from datasets.feature_dataset import build_xd_feature_lists


def resolve(path, repo_root):
    path = Path(path)
    return path if path.is_absolute() else repo_root / path


def validate_list(list_file, feature_root, crops, expected_dim):
    rows = [line.strip().split() for line in Path(list_file).open("r") if line.strip()]
    errors = []
    normal = 0
    abnormal = 0
    lengths = []

    for row in rows:
        rel_base = row[0]
        label = int(row[1])
        normal += int(label == 0)
        abnormal += int(label > 0)
        shapes = []
        for crop_idx in range(crops):
            path = Path(feature_root) / f"{rel_base}__{crop_idx}.npy"
            if not path.exists():
                errors.append(f"missing: {path}")
                continue
            try:
                arr = np.load(path, mmap_mode="r")
            except Exception as exc:
                errors.append(f"load failed: {path}: {exc}")
                continue
            if arr.ndim != 2:
                errors.append(f"bad ndim: {path}: {arr.shape}")
                continue
            if expected_dim and arr.shape[1] != expected_dim:
                errors.append(f"bad dim: {path}: {arr.shape[1]} != {expected_dim}")
            shapes.append(arr.shape)
        if shapes:
            dims = {shape[1] for shape in shapes}
            lens = {shape[0] for shape in shapes}
            if len(dims) != 1 or len(lens) != 1:
                errors.append(f"inconsistent crops: {rel_base}: {shapes}")
            lengths.append(min(shape[0] for shape in shapes))

    return {
        "rows": len(rows),
        "normal": normal,
        "abnormal": abnormal,
        "min_len": min(lengths) if lengths else 0,
        "max_len": max(lengths) if lengths else 0,
        "errors": errors,
    }


def main():
    parser = argparse.ArgumentParser("Validate XD-Violence I3D feature lists")
    parser.add_argument("--feature-root", default="data/i3d-features")
    parser.add_argument("--train-file", default="labels/XD_rgb_train_i3d.txt")
    parser.add_argument("--test-file", default="labels/XD_rgb_test_i3d.txt")
    parser.add_argument("--modality", default="RGB", choices=["RGB", "Flow"])
    parser.add_argument("--crops", type=int, default=5)
    parser.add_argument("--expected-dim", type=int, default=1024)
    parser.add_argument("--make-lists", action="store_true")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    if args.make_lists:
        build_xd_feature_lists(args.feature_root, repo_root / "labels", args.modality, args.crops)

    train_file = resolve(args.train_file, repo_root)
    test_file = resolve(args.test_file, repo_root)
    failed = False
    for name, list_file in [("train", train_file), ("test", test_file)]:
        result = validate_list(list_file, args.feature_root, args.crops, args.expected_dim)
        print(
            f"{name}: rows={result['rows']} normal={result['normal']} abnormal={result['abnormal']} "
            f"min_len={result['min_len']} max_len={result['max_len']} errors={len(result['errors'])}"
        )
        if result["errors"]:
            failed = True
            for error in result["errors"][:20]:
                print(error)

    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
