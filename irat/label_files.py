import csv
import hashlib
from pathlib import Path


class FileProblem(Exception):
    pass


def locked(path):
    return FileProblem(f"{path} cannot be opened. It is probably open in Excel: close it there and run the same command again.")


def read_table(path, fields):
    path = Path(path)
    if not path.exists():
        raise FileProblem(f"{path} is missing.")
    rows = []
    try:
        with open(path, encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            gone = [x for x in fields if x not in (reader.fieldnames or [])]
            if gone:
                raise FileProblem(f"{path.name}: column(s) {', '.join(gone)} missing in the first line. Save the file as 'CSV UTF-8 (Comma delimited)'.")
            for r in reader:
                extra = r.pop(None, None)
                r = {k: (v or "").strip() for k, v in r.items()}
                if not any(r.values()) and not any(extra or []):
                    continue
                if any(extra or []):
                    raise FileProblem(f"{path.name} line {reader.line_num}: too many columns. Put quotes around a note that holds a comma.")
                r["line"] = reader.line_num
                rows.append(r)
    except PermissionError:
        raise locked(path) from None
    except UnicodeDecodeError:
        raise FileProblem(f"{path.name}: strange characters. Save the file as 'CSV UTF-8 (Comma delimited)'.") from None
    return rows


def write_table(path, rows, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
    except PermissionError:
        raise locked(path) from None


def number(text, name, where):
    try:
        x = float(text)
    except ValueError:
        x = float("nan")
    if not 0 <= x < 1e6:
        raise FileProblem(f"{where}: {name} must be a number of seconds, found {text!r}")
    return x


def sha256_text(path):
    try:
        return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    except PermissionError:
        raise locked(path) from None
