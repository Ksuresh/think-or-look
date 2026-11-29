"""Merge result folders from several Kaggle accounts / sessions into one.

    python scripts/merge_results.py OUT_DIR IN_DIR [IN_DIR ...]

Each IN_DIR is a results root (e.g. an unzipped Kaggle output: results/pilot). All *.jsonl files are
concatenated per relative path with exact-duplicate lines removed; call caches are de-duplicated by request
key (first occurrence wins, so a merge never changes a cached answer). JSON/PKL files (estimators, selection,
latency model) are copied from the first IN_DIR that has them; a conflicting copy is reported, not merged.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path


def merge(out: Path, ins: list[Path]):
    out.mkdir(parents=True, exist_ok=True)
    rels = sorted({p.relative_to(d) for d in ins for p in d.rglob("*") if p.is_file()})
    report = {}
    for rel in rels:
        dst = out / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        srcs = [d / rel for d in ins if (d / rel).exists()]
        if rel.suffix == ".jsonl":
            cache = rel.name.startswith("call_cache")
            seen, owner, n_in, rows = set(), {}, 0, []
            for si, s in enumerate(srcs):
                for line in open(s):
                    line = line.rstrip("\n")
                    if not line:
                        continue
                    n_in += 1
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:          # truncated last line of an interrupted session
                        continue
                    if cache:                             # one answer per request key
                        if obj.get("k") in seen:
                            continue
                        seen.add(obj.get("k"))
                    elif "key" in obj:                    # an episode belongs to the first source that has it
                        if owner.setdefault(obj["key"], si) != si:
                            continue
                    rows.append(line)
            dst.write_text("\n".join(rows) + ("\n" if rows else ""))
            report[str(rel)] = f"{len(rows)} rows (from {n_in}, {len(srcs)} sources)"
        else:
            shutil.copy2(srcs[0], dst)
            digests = {hashlib.sha1(s.read_bytes()).hexdigest() for s in srcs}
            if len(digests) > 1:
                report[str(rel)] = f"CONFLICT: {len(digests)} different copies; kept {srcs[0]}"
    for k, v in report.items():
        print(f"{k}: {v}")
    return report


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    merge(Path(sys.argv[1]), [Path(p) for p in sys.argv[2:]])
