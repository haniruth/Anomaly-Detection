#!/usr/bin/env python
"""Extract UCF-Crime videos into the frame layout expected by UMIL."""

from __future__ import print_function

import argparse
import concurrent.futures
import os
import subprocess
import sys


VIDEO_EXTENSIONS = {".avi", ".mp4", ".mkv", ".mov", ".mpg", ".mpeg"}


def parse_expected_frames(line):
    parts = line.strip().split()
    if not parts:
        return None
    rel_path = parts[0]
    if len(parts) == 4:
        start = int(parts[1])
        end = int(parts[2])
        expected = max(0, end - start)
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
    if not os.path.isdir(frame_dir):
        return 0
    total = 0
    for name in os.listdir(frame_dir):
        if name.startswith("img_") and name.endswith(".jpg"):
            total += 1
    return total


def build_video_index(source_root, video_names):
    wanted = set(video_names)
    index = {}
    for root, _, files in os.walk(source_root):
        for name in files:
            if name not in wanted:
                continue
            _, ext = os.path.splitext(name)
            if ext.lower() not in VIDEO_EXTENSIONS:
                continue
            index.setdefault(name, []).append(os.path.join(root, name))
    return index


def class_from_rel_path(rel_path):
    parts = rel_path.split("/")
    if len(parts) < 3 or parts[0] != "frames":
        raise ValueError("Expected label path like frames/Class/video.mp4, got {}".format(rel_path))
    return parts[1]


def source_rank(label_class, path):
    parent = os.path.basename(os.path.dirname(path))
    if parent == label_class:
        return 0
    if label_class == "Normal" and parent in ("Testing_Normal_Videos_Anomaly", "Normal"):
        return 0
    if label_class == "Training_Normal_Videos_Anomaly" and parent in ("Training_Normal_Videos_Anomaly", "Normal"):
        return 0
    if label_class == "RoadAccidents" and parent in ("RoadAccidents", "RoadAccident"):
        return 0
    return 1


def choose_source(rel_path, candidates):
    label_class = class_from_rel_path(rel_path)
    return sorted(candidates, key=lambda path: (source_rank(label_class, path), len(path), path))[0]


def extract_one(task):
    rel_path, expected, source_path, dataset_root, ffmpeg, jpeg_quality, overwrite, dry_run = task
    frame_dir = os.path.join(dataset_root, rel_path)
    existing = count_frames(frame_dir)

    if (
        not overwrite
        and existing >= expected
        and os.path.isfile(os.path.join(frame_dir, "img_00000000.jpg"))
    ):
        return ("skipped", rel_path, existing, expected, None)

    if dry_run:
        return ("would_extract", rel_path, existing, expected, source_path)

    os.makedirs(frame_dir, exist_ok=True)
    output_pattern = os.path.join(frame_dir, "img_%08d.jpg")
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
    ]
    command.extend([
        "-i",
        source_path,
        "-q:v",
        str(jpeg_quality),
        "-start_number",
        "0",
        output_pattern,
    ])

    completed = subprocess.run(command)
    if completed.returncode != 0:
        return ("failed", rel_path, existing, expected, source_path)

    extracted = count_frames(frame_dir)
    if extracted < expected:
        return ("short", rel_path, extracted, expected, source_path)
    return ("extracted", rel_path, extracted, expected, source_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", required=True, help="Directory containing official UCF-Crime videos.")
    parser.add_argument("--dataset-root", default="data/UCF")
    parser.add_argument("--train-file", default="labels/UCF_train.txt")
    parser.add_argument("--test-file", default="labels/UCF_test.txt")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--jpeg-quality", type=int, default=2)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="Extract only the first N label entries.")
    args = parser.parse_args()

    entries = load_label_entries([args.train_file, args.test_file])
    if args.limit:
        entries = entries[: args.limit]

    video_names = [os.path.basename(rel_path) for rel_path, _ in entries]
    index = build_video_index(args.source_root, video_names)

    tasks = []
    missing = []
    duplicates = []
    for rel_path, expected in entries:
        video_name = os.path.basename(rel_path)
        candidates = index.get(video_name, [])
        if not candidates:
            missing.append(rel_path)
            continue
        if len(candidates) > 1:
            duplicates.append((rel_path, candidates))
        source_path = choose_source(rel_path, candidates)
        tasks.append((
            rel_path,
            expected,
            source_path,
            args.dataset_root,
            args.ffmpeg,
            args.jpeg_quality,
            args.overwrite,
            args.dry_run,
        ))

    print("label entries:", len(entries))
    print("matched videos:", len(tasks))
    print("missing videos:", len(missing))
    if duplicates:
        print("duplicate source names:", len(duplicates))
    if missing:
        print("first missing videos:")
        for rel_path in missing[:20]:
            print("- {}".format(rel_path))

    counts = {}
    failures = []
    workers = max(1, args.workers)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        for status, rel_path, actual, expected, source_path in executor.map(extract_one, tasks):
            counts[status] = counts.get(status, 0) + 1
            if status in ("failed", "short"):
                failures.append((status, rel_path, actual, expected, source_path))
            if status not in ("skipped",):
                print("{} {} ({}/{})".format(status, rel_path, actual, expected))

    print("")
    print("summary:")
    for status in sorted(counts):
        print("- {}: {}".format(status, counts[status]))

    if failures:
        print("")
        print("failed or short extractions:")
        for status, rel_path, actual, expected, source_path in failures[:20]:
            print("- {} {} ({}/{}) from {}".format(status, rel_path, actual, expected, source_path))

    if missing or failures:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
