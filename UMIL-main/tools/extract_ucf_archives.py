#!/usr/bin/env python
"""Extract the official nested UCF-Crime archive."""

from __future__ import print_function

import argparse
import os
import sys
from pathlib import Path
from zipfile import BadZipFile, ZipFile


DEFAULT_ARCHIVE = "data/Anomaly-Detection-Dataset.zip"
DEFAULT_OUT_ROOT = "data/UCF_Crimes"


def safe_member_path(root, member_name):
    name = member_name.replace("\\", "/").lstrip("/")
    if not name:
        return None

    target = Path(root, name).resolve()
    root_path = Path(root).resolve()
    try:
        target.relative_to(root_path)
    except ValueError:
        raise ValueError("Unsafe archive member path: {}".format(member_name))
    return target


def extract_member(zip_file, info, out_root):
    target = safe_member_path(out_root, info.filename)
    if target is None:
        return "skipped"

    if info.is_dir():
        target.mkdir(parents=True, exist_ok=True)
        return "directory"

    if target.exists() and target.stat().st_size == info.file_size:
        return "exists"

    target.parent.mkdir(parents=True, exist_ok=True)
    with zip_file.open(info) as source, open(target, "wb") as output:
        while True:
            chunk = source.read(1024 * 1024)
            if not chunk:
                break
            output.write(chunk)
    return "extracted"


def extract_zip(zip_path, out_root):
    counts = {}
    with ZipFile(zip_path) as zip_file:
        infos = zip_file.infolist()
        total = len(infos)
        for index, info in enumerate(infos, start=1):
            status = extract_member(zip_file, info, out_root)
            counts[status] = counts.get(status, 0) + 1
            if status in ("extracted", "exists") or index == total:
                print("[{}/{}] {} {}".format(index, total, status, info.filename), flush=True)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", default=DEFAULT_ARCHIVE)
    parser.add_argument("--out-root", default=DEFAULT_OUT_ROOT)
    parser.add_argument(
        "--remove-inner-zips",
        action="store_true",
        help="Delete nested zip files after they are successfully extracted.",
    )
    args = parser.parse_args()

    archive = Path(args.archive)
    out_root = Path(args.out_root)

    if not archive.is_file():
        print("Archive not found: {}".format(archive), file=sys.stderr)
        return 1

    out_root.mkdir(parents=True, exist_ok=True)

    print("Extracting outer archive:", archive, flush=True)
    outer_counts = extract_zip(archive, out_root)
    print("Outer archive summary:", outer_counts, flush=True)

    inner_zips = sorted(path for path in out_root.rglob("*.zip") if path.is_file())
    print("Nested zip files:", len(inner_zips), flush=True)

    for index, zip_path in enumerate(inner_zips, start=1):
        print("", flush=True)
        print("[{}/{}] Extracting nested archive: {}".format(index, len(inner_zips), zip_path), flush=True)
        try:
            counts = extract_zip(zip_path, out_root)
        except BadZipFile as exc:
            print("Bad nested zip {}: {}".format(zip_path, exc), file=sys.stderr)
            return 1
        print("Nested archive summary:", counts, flush=True)
        if args.remove_inner_zips:
            os.remove(zip_path)
            print("Removed nested archive:", zip_path, flush=True)

    print("")
    print("Done:", out_root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
