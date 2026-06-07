#!/usr/bin/env python
"""Create tiny UCF-Crime label files for a UMIL smoke run."""

from __future__ import print_function

import argparse
import os
import sys


def parse_label(line):
    parts = line.strip().split()
    if not parts:
        return None
    if len(parts) == 4:
        label = int(parts[3])
    elif len(parts) >= 3:
        label = int(parts[2])
    else:
        raise ValueError("Cannot parse label line: {}".format(line))
    return parts[0], label, line.rstrip("\n")


def entry_exists(dataset_root, rel_path):
    frame_dir = os.path.join(dataset_root, rel_path)
    first_frame = os.path.join(frame_dir, "img_00000000.jpg")
    return os.path.isdir(frame_dir) and os.path.isfile(first_frame)


def select_entries(label_file, dataset_root, normal_count, abnormal_count, allow_missing):
    normal = []
    abnormal = []

    with open(label_file, "r") as handle:
        for line in handle:
            parsed = parse_label(line)
            if parsed is None:
                continue
            rel_path, label, raw = parsed
            if not allow_missing and not entry_exists(dataset_root, rel_path):
                continue
            if label == 0 and len(normal) < normal_count:
                normal.append(raw)
            elif label > 0 and len(abnormal) < abnormal_count:
                abnormal.append(raw)
            if len(normal) >= normal_count and len(abnormal) >= abnormal_count:
                break

    return normal + abnormal, normal, abnormal


def write_lines(path, lines):
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "w") as handle:
        for line in lines:
            handle.write(line + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", default="data/UCF")
    parser.add_argument("--train-file", default="labels/UCF_train.txt")
    parser.add_argument("--test-file", default="labels/UCF_test.txt")
    parser.add_argument("--out-train", default="labels/UCF_smoke_train.txt")
    parser.add_argument("--out-test", default="labels/UCF_smoke_test.txt")
    parser.add_argument("--train-normal", type=int, default=2)
    parser.add_argument("--train-abnormal", type=int, default=2)
    parser.add_argument("--test-normal", type=int, default=1)
    parser.add_argument("--test-abnormal", type=int, default=1)
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="Select labels even if the extracted frame directories are absent.",
    )
    args = parser.parse_args()

    train_lines, train_normal, train_abnormal = select_entries(
        args.train_file,
        args.dataset_root,
        args.train_normal,
        args.train_abnormal,
        args.allow_missing,
    )
    test_lines, test_normal, test_abnormal = select_entries(
        args.test_file,
        args.dataset_root,
        args.test_normal,
        args.test_abnormal,
        args.allow_missing,
    )

    missing_requirements = []
    if len(train_normal) < args.train_normal:
        missing_requirements.append("train normal: {}/{}".format(len(train_normal), args.train_normal))
    if len(train_abnormal) < args.train_abnormal:
        missing_requirements.append("train abnormal: {}/{}".format(len(train_abnormal), args.train_abnormal))
    if len(test_normal) < args.test_normal:
        missing_requirements.append("test normal: {}/{}".format(len(test_normal), args.test_normal))
    if len(test_abnormal) < args.test_abnormal:
        missing_requirements.append("test abnormal: {}/{}".format(len(test_abnormal), args.test_abnormal))

    if missing_requirements:
        print("Not enough usable entries for smoke labels:")
        for item in missing_requirements:
            print("- {}".format(item))
        if not args.allow_missing:
            print("Run frame extraction first, or pass --allow-missing to generate labels anyway.")
        return 1

    write_lines(args.out_train, train_lines)
    write_lines(args.out_test, test_lines)

    print("wrote {} train entries to {}".format(len(train_lines), args.out_train))
    print("wrote {} test entries to {}".format(len(test_lines), args.out_test))
    return 0


if __name__ == "__main__":
    sys.exit(main())
