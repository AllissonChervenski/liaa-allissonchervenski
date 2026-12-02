#!/usr/bin/env python3
"""
Automation script to download and verify the NinaPro DB3 dataset.

Source URL structure:
    https://ninapro.hevs.ch/files/db3_Preproc/sx_0.zip
    where x = subject index from 1 to 11.

Usage:
    python scripts/download_ninapro_db3.py
    python scripts/download_ninapro_db3.py --output-dir data/raw/ninapro_db3 --subjects 1 2 3
    python scripts/download_ninapro_db3.py --verify-only
"""

from __future__ import annotations

import argparse
import logging
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Sequence

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("download_ninapro_db3")

BASE_URL = "https://ninapro.hevs.ch/files/db3_Preproc"
DEFAULT_SUBJECTS = list(range(1, 12))


def verify_zip_integrity(file_path: Path) -> bool:
    """Check if the zip archive exists and is structurally intact."""
    if not file_path.exists():
        return False
    try:
        with zipfile.ZipFile(file_path, "r") as zf:
            # testzip() returns None if all CRC checks pass, or name of first corrupt file
            corrupt_file = zf.testzip()
            return corrupt_file is None
    except (zipfile.BadZipFile, zipfile.LargeZipFile, OSError):
        return False


def format_bytes(num_bytes: int) -> str:
    """Format bytes into human-readable string (KiB, MiB, GiB)."""
    for unit in ["B", "KiB", "MiB", "GiB", "TiB"]:
        if abs(num_bytes) < 1024.0:
            return f"{num_bytes:3.1f} {unit}"
        num_bytes /= 1024.0
    return f"{num_bytes:.1f} PiB"


def download_subject_curl(subject: int, output_dir: Path) -> bool:
    """Download a subject's preprocessed zip file using curl with resume support."""
    filename = f"s{subject}_0.zip"
    url = f"{BASE_URL}/{filename}"
    target_path = output_dir / filename

    if verify_zip_integrity(target_path):
        size = target_path.stat().st_size
        logger.info(f"[Subject {subject}/11] {filename} already exists and is intact ({format_bytes(size)}). Skipping.")
        return True

    logger.info(f"[Subject {subject}/11] Downloading {url} -> {target_path} ...")
    curl_cmd = [
        "curl",
        "--fail",
        "--location",
        "--continue-at", "-",
        "--retry", "5",
        "--retry-delay", "3",
        "--progress-bar",
        "-o", str(target_path),
        url,
    ]

    try:
        res = subprocess.run(curl_cmd, check=False)
        if res.returncode != 0:
            logger.error(f"[Subject {subject}/11] curl command failed with exit code {res.returncode}")
            return False

        if verify_zip_integrity(target_path):
            size = target_path.stat().st_size
            logger.info(f"[Subject {subject}/11] Successfully verified {filename} ({format_bytes(size)}).")
            return True
        else:
            logger.error(f"[Subject {subject}/11] Integrity check failed for {filename} (corrupt zip).")
            return False
    except FileNotFoundError:
        logger.error("curl executable not found in PATH.")
        return False


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download NinaPro DB3 dataset with curl.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/raw/ninapro_db3"),
        help="Target directory for downloaded raw files (default: data/raw/ninapro_db3)",
    )
    parser.add_argument(
        "--subjects",
        type=int,
        nargs="+",
        default=DEFAULT_SUBJECTS,
        help="Subjects to download (default: 1..11)",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only verify existing archives without downloading",
    )

    args = parser.parse_args(argv)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if not shutil.which("curl") and not args.verify_only:
        logger.error("curl is required to run this script.")
        return 1

    logger.info(f"Target directory: {output_dir}")
    logger.info(f"Target subjects: {args.subjects}")

    if args.verify_only:
        all_valid = True
        for s in args.subjects:
            p = output_dir / f"s{s}_0.zip"
            if verify_zip_integrity(p):
                logger.info(f"Subject {s}: VALID ({format_bytes(p.stat().st_size)})")
            else:
                logger.warning(f"Subject {s}: MISSING or CORRUPTED ({p})")
                all_valid = False
        return 0 if all_valid else 1

    failed = []
    for s in args.subjects:
        success = download_subject_curl(s, output_dir)
        if not success:
            failed.append(s)

    logger.info("=" * 60)
    logger.info("Download Summary:")
    for s in args.subjects:
        p = output_dir / f"s{s}_0.zip"
        status = "OK" if p.exists() and verify_zip_integrity(p) else "FAILED/MISSING"
        size_str = format_bytes(p.stat().st_size) if p.exists() else "0 B"
        logger.info(f"  Subject {s:2d}: {p.name:12s} [{status:12s}] {size_str}")

    if failed:
        logger.error(f"Download failed for subjects: {failed}")
        return 1

    logger.info("All requested NinaPro DB3 subjects downloaded and verified successfully!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
