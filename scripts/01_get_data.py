# ---------------------------------------------------------------------------
# IRAT major project | Phase 1 (Foundation) | Tier 5 data
#
# WHAT IT DOES
#   Downloads the BBMP citizen complaints (31 MB, ODbL licence) and checks that
#   the file is exactly the version this project was built on.
#
# HOW TO RUN:  python scripts/01_get_data.py
# EXPECTED:    "RESULT: complaint file is ready"
# ---------------------------------------------------------------------------
import hashlib
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from irat import config as C


def fingerprint(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    C.RAW.mkdir(parents=True, exist_ok=True)
    if not C.GRIEVANCES.exists():
        part = C.GRIEVANCES.with_suffix(".part")
        print("Downloading 31 MB, please wait")
        urllib.request.urlretrieve(C.GRIEVANCES_URL, part)
        part.replace(C.GRIEVANCES)
    if fingerprint(C.GRIEVANCES) != C.GRIEVANCES_SHA256:
        sys.exit(f"PROBLEM: the file is incomplete or a different version. Delete {C.GRIEVANCES} and run again.")
    print("RESULT: complaint file is ready")


if __name__ == "__main__":
    main()
