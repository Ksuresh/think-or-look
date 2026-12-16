"""Compare a re-run of scripts/e123_analysis.py with the registered output. Every value must be identical;
the only fields ignored are 'path' strings (absolute paths of the machine that ran the analysis)."""
import json, sys
a, b = (json.load(open(p)) for p in sys.argv[1:3])
diffs = []
def cmp(x, y, p=""):
    if isinstance(x, dict):
        if set(x) != set(y): diffs.append((p, "keys differ"))
        for k in x:
            if k != "path" and k in y: cmp(x[k], y[k], f"{p}/{k}")
    elif isinstance(x, list):
        if len(x) != len(y): diffs.append((p, "length differs")); return
        for i, (u, v) in enumerate(zip(x, y)): cmp(u, v, f"{p}[{i}]")
    elif x != y and not (x != x and y != y):
        diffs.append((p, x, y))
cmp(a, b)
print("IDENTICAL (all values; 'path' strings ignored)" if not diffs else f"{len(diffs)} differences: {diffs[:5]}")
sys.exit(1 if diffs else 0)
