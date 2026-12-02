#!/usr/bin/env python3
"""
One-time repair: apply utils/suppression.py's pooling rule to already-published
snapshots, without regenerating them.

    python scripts/repair_small_cell_pools.py            # repair stats/*.json in place
    python scripts/repair_small_cell_pools.py --check    # report, change nothing

The v0.3.0 snapshots publish 25 "Suppressed (n<11)" buckets whose own count is below
11. The generators now pool correctly; this brings the committed files into line so
the fix does not wait for a full regeneration (which would also move every other
figure). Only pooled distributions are touched. Exit status 1 from --check means
something still needs repair.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from utils.suppression import MIN_CELL, pool_small, pool_small_rows, enforce_min_cell  # noqa: E402

SKIP = {"ambulatory_snapshot.json", "field_coverage.json", "curated_dictionary.json"}  # built and checked in movr-clinical-analytics, or not participant counts


def _bad_pool(label: str, value) -> bool:
    return (str(label).startswith("Suppressed") and isinstance(value, (int, float))
            and 0 < value < MIN_CELL)


def repair(obj, path: str, changes: list):
    if isinstance(obj, dict):
        if (obj and all(isinstance(v, (int, float)) or v is None for v in obj.values())
                and any(_bad_pool(k, v) for k, v in obj.items())):
            fixed = pool_small(obj)
            changes.append((path, obj, fixed))
            return fixed
        return {k: repair(v, f"{path}.{k}", changes) for k, v in obj.items()}
    if isinstance(obj, list):
        if (obj and all(isinstance(r, dict) and "label" in r for r in obj)
                and any(_bad_pool(r["label"], r.get("count")) for r in obj)):
            fixed = pool_small_rows(obj)
            changes.append((path, obj, fixed))
            return fixed
        return [repair(v, f"{path}[{i}]", changes) for i, v in enumerate(obj)]
    return obj


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    total = 0
    for f in sorted((ROOT / "stats").glob("*.json")):
        if f.name in SKIP:
            continue
        data = json.loads(f.read_text())
        changes: list = []
        fixed = repair(data, f.stem, changes)
        # Then the whole-file rule, which also catches small counts that were never
        # pooled at all (open categories, age bins, per-site counts, lone measures).
        enforced = enforce_min_cell(fixed)
        if enforced != fixed:
            changes.append((f"{f.stem} (all shapes)", "small counts present", "enforced"))
            fixed = enforced
        total += len(changes)
        for path, before, after in changes:
            print(f"  {path}\n     before {json.dumps(before)[:160]}\n     after  {json.dumps(after)[:160]}")
        if changes and not args.check:
            f.write_text(json.dumps(fixed, indent=2) + "\n")
    print(f"\n{total} pooled distribution(s) {'need repair' if args.check else 'repaired'}.")
    return 1 if (args.check and total) else 0


if __name__ == "__main__":
    raise SystemExit(main())
