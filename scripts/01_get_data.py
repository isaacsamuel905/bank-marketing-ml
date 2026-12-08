"""Step 1: make sure the dataset is present and unmodified.

The CSV is committed to the repository (the dataset is CC BY 4.0), so normally
this script only checks its SHA-256 hash. If the file is missing or damaged it
tries to re-download it from the UCI repository.
"""
import hashlib
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import DATA_FILE  # noqa: E402

EXPECTED_SHA256 = "74adfc578bf77a7ff4bb1ba4a9f8709d9e3c6907342959c2c8416847e0afb4d8"
UCI_URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download_from_uci() -> None:
    print("Downloading from UCI ...")
    raw = urllib.request.urlopen(UCI_URL, timeout=60).read()
    outer = zipfile.ZipFile(io.BytesIO(raw))
    inner_name = next(n for n in outer.namelist() if n.endswith("bank-additional.zip"))
    inner = zipfile.ZipFile(io.BytesIO(outer.read(inner_name)))
    member = next(n for n in inner.namelist() if n.endswith("bank-additional-full.csv"))
    DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    DATA_FILE.write_bytes(inner.read(member))


def main() -> None:
    if not DATA_FILE.exists() or sha256(DATA_FILE) != EXPECTED_SHA256:
        download_from_uci()
    if sha256(DATA_FILE) != EXPECTED_SHA256:
        raise SystemExit("Dataset hash mismatch: the file is not the expected version.")
    print(f"Data OK: {DATA_FILE.name} ({DATA_FILE.stat().st_size/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
