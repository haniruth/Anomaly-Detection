#!/usr/bin/env python
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from datasets.feature_dataset import build_xd_feature_lists


def main():
    parser = argparse.ArgumentParser("Create XD-Violence I3D feature list files")
    parser.add_argument("--feature-root", default="data/i3d-features")
    parser.add_argument("--output-dir", default="labels")
    parser.add_argument("--modality", default="RGB", choices=["RGB", "Flow"])
    parser.add_argument("--crops", type=int, default=5)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = repo_root / output_dir

    outputs = build_xd_feature_lists(args.feature_root, output_dir, args.modality, args.crops)
    for split, path in outputs.items():
        count = sum(1 for _ in path.open("r"))
        print(f"{split}: {path} ({count} videos)")


if __name__ == "__main__":
    main()
