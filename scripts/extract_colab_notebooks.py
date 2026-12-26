"""
Utility: Extract all experimental Python scripts from the archived Colab notebooks
inside `notebooks/` into standalone `.py` files under `experiments/`.

Usage (locally or in Google Colab):
    python scripts/extract_colab_notebooks.py --notebooks-dir notebooks --out-dir experiments
"""

import argparse
import json
import os
import re
from pathlib import Path
from typing import Optional


def infer_script_name(src: str, nb_stem: str, cell_idx: int) -> Optional[str]:
    """Identify an experiment script cell and assign a canonical filename."""
    lines = src.splitlines()
    if len(lines) < 40:
        return None
    if ("import torch" not in src) and ("def main(" not in src) and ("run_tier1_10seed_audit" not in src):
        return None

    head = "\n".join(lines[:30])
    m = re.search(r"(exp\d+[a-z0-9_]*\.py)", head, flags=re.IGNORECASE)
    if m:
        return m.group(1)

    m_exp = re.search(r"\b(exp\d+[a-z0-9_]*)\b", head, flags=re.IGNORECASE)
    if m_exp:
        return f"{m_exp.group(1).lower()}.py"

    if "run_tier1_10seed_audit" in src:
        return "exp9_v41_multiseed_runner.py"
    if "verify_l2_calibration_10seeds" in src:
        return "exp9_v41_stratified_p95_audit.py"
    if "trace_episode_verbose" in src:
        return "exp9_v4_trace_inspector.py"

    return f"{nb_stem}_cell{cell_idx:02d}.py"


def extract_notebook(nb_path: Path, out_dir: Path, overwrite: bool = False) -> int:
    with open(nb_path, "r", encoding="utf-8") as f:
        nb = json.load(f)

    written = 0
    seen_names = {}
    for idx, cell in enumerate(nb.get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        raw_src = cell.get("source", "")
        src = "".join(raw_src) if isinstance(raw_src, list) else str(raw_src)
        # Strip Colab magics so extracted files are valid standalone Python
        cleaned_lines = [ln for ln in src.splitlines() if not ln.lstrip().startswith(("!", "%"))]
        cleaned = "\n".join(cleaned_lines).strip() + "\n"

        name = infer_script_name(cleaned, nb_path.stem, idx)
        if not name:
            continue

        if name in seen_names:
            seen_names[name] += 1
            stem, ext = os.path.splitext(name)
            name = f"{stem}_v{seen_names[name]}{ext}"
        else:
            seen_names[name] = 1

        dst = out_dir / name
        if dst.exists() and not overwrite:
            print(f"[SKIP] {dst} already exists (use --overwrite to replace)")
            continue
        dst.write_text(cleaned, encoding="utf-8")
        print(f"[EXTRACTED] {nb_path.name} cell[{idx:02d}] -> {dst} ({len(cleaned_lines)} lines)")
        written += 1

    return written


def main():
    parser = argparse.ArgumentParser(description="Extract experiment scripts from Colab .ipynb notebooks.")
    parser.add_argument("--notebooks-dir", type=Path, default=Path("notebooks"))
    parser.add_argument("--out-dir", type=Path, default=Path("experiments"))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    nbs = sorted(args.notebooks_dir.glob("*.ipynb"))
    if not nbs:
        print(f"No .ipynb files found in {args.notebooks_dir}")
        return

    total = 0
    for nb in nbs:
        total += extract_notebook(nb, args.out_dir, overwrite=args.overwrite)
    print(f"\nDone. Extracted {total} script(s) into {args.out_dir}/")


if __name__ == "__main__":
    main()
