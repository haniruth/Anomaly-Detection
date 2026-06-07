#!/usr/bin/env python
"""Validate the extracted UCF-Crime frame tree used by UMIL."""

from __future__ import print_function

import argparse
import os
import sys


def parse_expected_frames(line):
    parts = line.strip().split()
    if not parts:
        return None
    rel_path = parts[0]
    if len(parts) == 4:
        expected = max(0, int(parts[2]) - int(parts[1]))
    elif len(parts) >= 3:
        total = int(parts[1])
        expected = total if total > 0 else int(parts[2])
    else:
        raise ValueError("Cannot parse label line: {}".format(line))
    return rel_path, expected


def load_label_entries(label_files):
    entries = {}
    for label_file in label_files:
        with open(label_file, "r") as handle:
            for line in handle:
                parsed = parse_expected_frames(line)
                if parsed is None:
                    continue
                rel_path, expected = parsed
                entries[rel_path] = max(entries.get(rel_path, 0), expected)
    return sorted(entries.items())


def count_frames(frame_dir):
    total = 0
    for name in os.listdir(frame_dir):
        if name.startswith("img_") and name.endswith(".jpg"):
            total += 1
    return total


def missing_sequence_frames(frame_dir, expected):
    missing = []
    for idx in range(expected):
        path = os.path.join(frame_dir, "img_{:08d}.jpg".format(idx))
        if not os.path.isfile(path):
            missing.append(idx)
            if len(missing) >= 10:
                break
    return missing


def validate_entry(dataset_root, rel_path, expected, strict_sequence):
    frame_dir = os.path.join(dataset_root, rel_path)
    if not os.path.isdir(frame_dir):
        return ("missing_dir", rel_path, 0, expected, "directory does not exist")

    first_frame = os.path.join(frame_dir, "img_00000000.jpg")
    if not os.path.isfile(first_frame):
        return ("missing_first", rel_path, 0, expected, "img_00000000.jpg missing")

    actual = count_frames(frame_dir)
    if actual < expected:
        return ("short", rel_path, actual, expected, "frame count is lower than labels")

    last_expected = os.path.join(frame_dir, "img_{:08d}.jpg".format(max(0, expected - 1)))
    if expected > 0 and not os.path.isfile(last_expected):
        return ("missing_last", rel_path, actual, expected, "last expected frame missing")

    if strict_sequence:
        missing = missing_sequence_frames(frame_dir, expected)
        if missing:
            return ("missing_sequence", rel_path, actual, expected, "first missing indices: {}".format(missing))

    return ("ok", rel_path, actual, expected, "")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", default="data/UCF")
    parser.add_argument("--train-file", default="labels/UCF_train.txt")
    parser.add_argument("--test-file", default="labels/UCF_test.txt")
    parser.add_argument("--strict-sequence", action="store_true")
    parser.add_argument("--show-ok", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    entries = load_label_entries([args.train_file, args.test_file])
    if args.limit:
        entries = entries[: args.limit]

    counts = {}
    errors = []
    for rel_path, expected in entries:
        status, rel_path, actual, expected, message = validate_entry(
            args.dataset_root,
            rel_path,
            expected,
            args.strict_sequence,
        )
        counts[status] = counts.get(status, 0) + 1
        if status == "ok":
            if args.show_ok:
                print("ok {} ({}/{})".format(rel_path, actual, expected))
        else:
            errors.append((status, rel_path, actual, expected, message))

    print("validated entries:", len(entries))
    for status in sorted(counts):
        print("- {}: {}".format(status, counts[status]))

    if errors:
        print("")
        print("first validation errors:")
        for status, rel_path, actual, expected, message in errors[:30]:
            print("- {} {} ({}/{}): {}".format(status, rel_path, actual, expected, message))
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
