"""Verify the external v3.0.0 archive without loading any saved models."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Mounted exp15_step2_pack directory")
    args = parser.parse_args()
    manifest = Path(__file__).resolve().parents[1] / "results/v3.0.0-artifacts.json"
    files = json.loads(manifest.read_text(encoding="utf8"))["files"]
    failed = []
    for name, expected in files.items():
        try:
            with (args.root / name).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    failed.append(f"Checksum mismatch for {name}")
        except OSError as exc:
            failed.append(str(exc))
    if failed:
        raise SystemExit("\n".join(failed))
    print(f"Verified {len(files)} v3.0.0 files")


if __name__ == "__main__":
    main()
