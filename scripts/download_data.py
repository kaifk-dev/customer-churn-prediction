"""Download and verify the public IBM Telco Customer Churn dataset (Apache-2.0)."""

from __future__ import annotations

import hashlib
from pathlib import Path
import sys
import urllib.error
import urllib.request

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import DATASET_URL, RAW_DATA_PATH


def download_telco_dataset(
    url: str = DATASET_URL,
    destination: Path = RAW_DATA_PATH,
    force: bool = False,
) -> Path:
    """Download the IBM Telco Customer Churn CSV and verify basic integrity."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not force:
        print(f"Dataset already present at {destination} ({destination.stat().st_size:,} bytes).")
        return destination

    print(f"Downloading dataset from {url}...")
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "ChurnIQ-Dataset-Fetcher/1.0"},
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            payload = response.read()
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Failed downloading dataset from {url}: {exc}") from exc

    lines = payload.decode("utf-8", errors="replace").splitlines()
    if len(lines) < 2 or "customerID" not in lines[0] or "Churn" not in lines[0]:
        raise ValueError("Downloaded payload does not match expected Telco Customer Churn CSV schema.")

    destination.write_bytes(payload)
    sha256 = hashlib.sha256(payload).hexdigest()
    print(
        f"Saved {len(lines) - 1} records to {destination} "
        f"({len(payload):,} bytes, sha256={sha256[:16]}...)."
    )
    return destination


if __name__ == "__main__":
    force_flag = "--force" in sys.argv
    download_telco_dataset(force=force_flag)
