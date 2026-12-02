"""Check the paper's figure-output map against a local source or staging directory."""
import argparse
import csv
import hashlib
import sys
from pathlib import Path, PurePosixPath


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path, help="Directory containing results/")
    parser.add_argument("--sha256", action="store_true", help="Also hash each file")
    args = parser.parse_args()
    root = args.project.resolve()
    if not root.is_dir():
        parser.error(f"No directory at {root}")
    with Path(__file__).with_name("figure_files.tsv").open(encoding="utf-8", newline="") as handle:
        paths = [row["project_relative_path"] for row in csv.DictReader(handle, delimiter="\t")]
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    writer.writerow(["path", "status", "bytes", "sha256"])
    failures = 0
    for raw in paths:
        rel = PurePosixPath(raw)
        if rel.is_absolute() or ".." in rel.parts or "\\" in raw or ":" in raw:
            parser.error(f"Invalid relative path: {raw}")
        path = root.joinpath(*rel.parts)
        size = ""
        checksum = ""
        try:
            if not path.resolve().is_relative_to(root):
                status = "outside-project"
            elif not path.is_file():
                status = "missing"
            else:
                size = path.stat().st_size
                status = "ok" if size else "empty"
                if args.sha256 and size:
                    digest = hashlib.sha256()
                    with path.open("rb") as stream:
                        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                            digest.update(chunk)
                    checksum = digest.hexdigest()
        except OSError as error:
            status = f"read-error ({error.errno})"
        failures += status != "ok"
        writer.writerow([raw, status, size, checksum])
    print(f"{len(paths) - failures}/{len(paths)} figure files found and nonempty.", file=sys.stderr)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
