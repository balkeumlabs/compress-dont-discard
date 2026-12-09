"""Fetch and unpack PPG-DaLiA from the UCI repository.

The archive is nested: the outer zip contains `data.zip` plus a readme, and the subject
pickles only appear after the inner archive is extracted too. Both passes are handled
here, and the download resumes rather than restarting if interrupted.
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
import zipfile

import config as C

URL = "https://archive.ics.uci.edu/static/public/495/ppg+dalia.zip"
OUTER = C.DATA_RAW / "ppg_dalia.zip"
DEST = C.DATA_RAW / "dalia"
EXPECTED_BYTES = 2_865_111_320


def fetch() -> None:
    if OUTER.exists() and OUTER.stat().st_size == EXPECTED_BYTES:
        print(f"already downloaded: {OUTER} ({OUTER.stat().st_size/1e9:.2f} GB)")
        return
    print(f"downloading {URL} (~2.9 GB)...", flush=True)
    OUTER.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["curl", "-L", "--retry", "3", "-C", "-", "-o", str(OUTER), URL],
                   check=True)
    size = OUTER.stat().st_size
    print(f"got {size} bytes" + ("" if size == EXPECTED_BYTES
                                 else f" (expected {EXPECTED_BYTES} -- verify manually)"))


def sha256(path, chunk=1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while (b := fh.read(chunk)):
            h.update(b)
    return h.hexdigest()


def unpack() -> None:
    if (C.DALIA_RAW / "S1" / "S1.pkl").exists():
        print("already extracted")
        return
    DEST.mkdir(parents=True, exist_ok=True)
    print("extracting outer archive...", flush=True)
    with zipfile.ZipFile(OUTER) as z:
        z.extractall(DEST)
    inner = next(DEST.rglob("data.zip"), None)
    if inner is not None:
        print(f"extracting inner archive {inner.name} (~2.9 GB -> ~23 GB)...", flush=True)
        with zipfile.ZipFile(inner) as z:
            z.extractall(DEST)
    missing = [s for s in C.DALIA_SUBJECTS if not (C.DALIA_RAW / s / f"{s}.pkl").exists()]
    if missing:
        sys.exit(f"ERROR: missing subject pickles after extraction: {missing}")
    print(f"all {len(C.DALIA_SUBJECTS)} subject pickles present under {C.DALIA_RAW}")


if __name__ == "__main__":
    fetch()
    if "--checksum" in sys.argv:
        print("sha256:", sha256(OUTER))
    unpack()
