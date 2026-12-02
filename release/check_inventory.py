"""Verify the byte sizes and SHA-256 of every distributed file listed in the manifest."""
import csv
from pathlib import Path
from paths import ROOT, sha


def main():
    manifest = ROOT / "release/files.tsv"
    failures = []
    total = 0
    count = 0
    with manifest.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            path = (ROOT / row["path"]).resolve()
            if (not path.is_relative_to(ROOT) or not path.is_file()
                    or path.stat().st_size != int(row["bytes"]) or sha(path) != row["sha256"]):
                failures.append(row["path"])
            total += int(row["bytes"])
            count += 1
    if failures:
        raise SystemExit("Missing or changed files:\n" + "\n".join(failures))
    print(f"Verified {count:,} listed files ({total:,} bytes). The manifest excludes itself.")


if __name__ == "__main__":
    main()
