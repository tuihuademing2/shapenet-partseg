"""Download, verify, extract, and inspect the ShapeNetPart normal dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

DEFAULT_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
DATASET_PATH = (
    "datasets/cminst/ShapeNet/resolve/main/"
    "shapenetcore_partanno_segmentation_benchmark_v0_normal.zip"
)
ARCHIVE_SHA256 = "0e26411700bae2da38ee8ecc719ba4db2e6e0133486e258665952ad5dfced0fe"
ARCHIVE_NAME = "shapenetpart.zip"
DATASET_DIRNAME = "shapenetcore_partanno_segmentation_benchmark_v0_normal"
CHUNK_SIZE = 1024 * 1024


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def format_bytes(size: int) -> str:
    value = float(size)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if value < 1024 or unit == "GiB":
            return f"{value:.1f} {unit}"
        value /= 1024
    raise AssertionError("unreachable")


def download_file(url: str, destination: Path, retries: int = 3) -> None:
    temporary = destination.with_suffix(destination.suffix + ".part")
    destination.parent.mkdir(parents=True, exist_ok=True)

    for attempt in range(1, retries + 1):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "shapenet-partseg/0.1"})
            with urllib.request.urlopen(request, timeout=60) as response, temporary.open("wb") as output:
                total = int(response.headers.get("Content-Length", "0"))
                downloaded = 0
                last_report = 0.0
                while chunk := response.read(CHUNK_SIZE):
                    output.write(chunk)
                    downloaded += len(chunk)
                    now = time.monotonic()
                    if now - last_report >= 1:
                        suffix = f" / {format_bytes(total)}" if total else ""
                        print(f"\rDownloaded {format_bytes(downloaded)}{suffix}", end="", flush=True)
                        last_report = now
            print()
            temporary.replace(destination)
            return
        except (OSError, urllib.error.URLError) as exc:
            print(f"Download attempt {attempt}/{retries} failed: {exc}", file=sys.stderr)
            if attempt == retries:
                raise
            time.sleep(attempt * 2)


def verify_archive(path: Path) -> None:
    actual = sha256_file(path)
    if actual != ARCHIVE_SHA256:
        raise RuntimeError(
            f"SHA-256 mismatch for {path}: expected {ARCHIVE_SHA256}, got {actual}"
        )
    print(f"Archive checksum OK: {actual}")


def safe_extract(archive: Path, data_dir: Path) -> None:
    data_root = data_dir.resolve()
    with zipfile.ZipFile(archive) as zipped:
        members = zipped.infolist()
        for member in members:
            target = (data_dir / member.filename).resolve()
            if target != data_root and data_root not in target.parents:
                raise RuntimeError(f"Unsafe path in ZIP archive: {member.filename}")

        for index, member in enumerate(members, start=1):
            zipped.extract(member, data_dir)
            if index % 1000 == 0 or index == len(members):
                print(f"\rExtracted {index}/{len(members)} files", end="", flush=True)
    print()


def load_split(dataset_dir: Path, split: str) -> set[str]:
    split_path = dataset_dir / "train_test_split" / f"shuffled_{split}_file_list.json"
    with split_path.open(encoding="utf-8") as stream:
        entries = json.load(stream)
    return {str(entry) for entry in entries}


def validate_dataset(dataset_dir: Path) -> None:
    required = [dataset_dir / "synsetoffset2category.txt", dataset_dir / "train_test_split"]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Dataset extraction is incomplete; missing: " + ", ".join(missing))

    splits = {name: load_split(dataset_dir, name) for name in ("train", "val", "test")}
    if any(len(values) == 0 for values in splits.values()):
        raise RuntimeError("One or more official split files are empty")

    overlap = {
        "train/val": splits["train"] & splits["val"],
        "train/test": splits["train"] & splits["test"],
        "val/test": splits["val"] & splits["test"],
    }

    category_dirs = [path for path in dataset_dir.iterdir() if path.is_dir() and path.name.isdigit()]
    if len(category_dirs) != 16:
        raise RuntimeError(f"Expected 16 category directories, found {len(category_dirs)}")

    data_entries = {
        f"shape_data/{path.parent.name}/{path.stem}"
        for category_dir in category_dirs
        for path in category_dir.glob("*.txt")
    }
    split_entries = set().union(*splits.values())
    missing_files = split_entries - data_entries
    unlisted_files = data_entries - split_entries
    if missing_files or unlisted_files:
        raise RuntimeError(
            "Dataset files and official split entries differ: "
            f"missing_files={len(missing_files)}, unlisted_files={len(unlisted_files)}"
        )

    print(f"Dataset root: {dataset_dir}")
    print(f"Category directories: {len(category_dirs)}")
    print("Official split sizes: " + ", ".join(f"{name}={len(values)}" for name, values in splits.items()))
    print(f"Unique point-cloud files covered by splits: {len(split_entries)}")

    overlap_details = ", ".join(f"{name}={len(values)}" for name, values in overlap.items())
    if any(overlap.values()):
        print(
            "WARNING: the published split JSON files contain cross-split duplicate IDs "
            f"({overlap_details}). This is an upstream dataset property, not archive corruption."
        )
        print(
            "Recommended leakage-free loader policy: assign duplicates with test > val > train "
            "priority and record the resulting split sizes."
        )
    else:
        print("Official train/val/test split files are disjoint.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--endpoint",
        default=DEFAULT_ENDPOINT,
        help="Hugging Face endpoint (also configurable with HF_ENDPOINT)",
    )
    parser.add_argument("--check-only", action="store_true", help="only validate existing files")
    parser.add_argument("--keep-archive", action="store_true", help="retain the ZIP after extraction")
    parser.add_argument("--force-extract", action="store_true", help="extract even if the dataset exists")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = args.data_dir.resolve()
    archive = data_dir / ARCHIVE_NAME
    dataset_dir = data_dir / DATASET_DIRNAME

    if args.check_only:
        validate_dataset(dataset_dir)
        return

    if dataset_dir.exists() and not args.force_extract:
        print(f"Dataset already extracted at {dataset_dir}; validating it.")
        validate_dataset(dataset_dir)
        if archive.exists() and not args.keep_archive:
            archive.unlink()
            print(f"Removed archive after validating extracted data: {archive}")
        return

    if not archive.exists():
        print(f"Downloading ShapeNetPart to {archive}")
        download_url = f"{args.endpoint.rstrip('/')}/{DATASET_PATH}"
        print(f"Endpoint: {args.endpoint.rstrip('/')}")
        download_file(download_url, archive)
    else:
        print(f"Using existing archive: {archive}")

    verify_archive(archive)
    print(f"Extracting archive into {data_dir}")
    safe_extract(archive, data_dir)
    validate_dataset(dataset_dir)

    if not args.keep_archive:
        archive.unlink()
        print(f"Removed verified archive after extraction: {archive}")


if __name__ == "__main__":
    main()
