"""
download_images.py — Fitzpatrick 17k image downloader
Author: Yash Bais

Downloads all images from the URL column in fitzpatrick17k.csv and saves them
as {md5hash}.jpg inside the specified output directory.

Usage:
    python download_images.py --csv fitzpatrick17k.csv --out images/ --workers 8

Safe to re-run — already-downloaded files are skipped automatically.
Failed downloads are logged to failed_downloads.txt for manual retry.

Notes:
    • The CSV has 41 rows with a missing URL — these are skipped and logged.
    • Some URLs may be dead links (dataset is from 2021). Expect ~5–10% failures.
    • Use --limit N to download only N images for a quick local test.
    • Recommended: run the full download on Colab/cloud to save bandwidth.
      Then zip the images/ folder and mount it in future runs.
"""

import os
import time
import logging
import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (compatible; research-downloader; "
        "https://github.com/mattgroh/fitzpatrick17k)"
    )
}
TIMEOUT  = 10    # seconds per request
RETRIES  = 2


def download_one(row: dict, out_dir: Path) -> tuple:
    """
    Download a single image.
    Returns (md5hash, status) where status is "ok", "skip", or error message.
    """
    md5   = row["md5hash"]
    url   = row.get("url", "")
    dest  = out_dir / f"{md5}.jpg"

    if dest.exists():
        return md5, "skip"

    if not isinstance(url, str) or not url.startswith("http"):
        return md5, "missing_url"

    for attempt in range(1, RETRIES + 2):
        try:
            resp = requests.get(url, headers=HEADERS, timeout=TIMEOUT, stream=True)
            resp.raise_for_status()
            with open(dest, "wb") as f:
                for chunk in resp.iter_content(chunk_size=8192):
                    f.write(chunk)
            return md5, "ok"
        except Exception as e:
            if attempt <= RETRIES:
                time.sleep(1.5 * attempt)
            else:
                return md5, f"error: {e}"


def main():
    parser = argparse.ArgumentParser(description="Fitzpatrick 17k image downloader")
    parser.add_argument("--csv",     default="fitzpatrick17k.csv",
                        help="Path to fitzpatrick17k.csv")
    parser.add_argument("--out",     default="images/",
                        help="Output directory for downloaded images")
    parser.add_argument("--workers", type=int, default=8,
                        help="Number of parallel download threads")
    parser.add_argument("--limit",   type=int, default=None,
                        help="Download only N images (for local testing)")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.csv)
    if args.limit:
        df = df.head(args.limit)
        log.info(f"--limit {args.limit}: downloading subset only.")

    rows    = df.to_dict("records")
    total   = len(rows)
    results = {"ok": 0, "skip": 0, "missing_url": 0, "error": 0}
    failed  = []

    log.info(f"Starting download: {total} images → {out_dir}/ using {args.workers} threads")

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(download_one, row, out_dir): row for row in rows}
        with tqdm(total=total, unit="img", desc="Downloading") as pbar:
            for future in as_completed(futures):
                md5, status = future.result()
                if status == "ok":
                    results["ok"] += 1
                elif status == "skip":
                    results["skip"] += 1
                elif status == "missing_url":
                    results["missing_url"] += 1
                    failed.append((md5, status))
                else:
                    results["error"] += 1
                    failed.append((md5, status))
                pbar.update(1)

    # ── Summary ──────────────────────────────────────────────────────────
    log.info("─" * 50)
    log.info(f"Downloaded  : {results['ok']}")
    log.info(f"Skipped     : {results['skip']}  (already on disk)")
    log.info(f"Missing URL : {results['missing_url']}")
    log.info(f"Errors      : {results['error']}")
    log.info("─" * 50)

    if failed:
        fail_path = out_dir / "failed_downloads.txt"
        with open(fail_path, "w") as f:
            for md5, reason in failed:
                f.write(f"{md5}\t{reason}\n")
        log.warning(f"Failed downloads logged to: {fail_path}")

    log.info("Done.")


if __name__ == "__main__":
    main()
