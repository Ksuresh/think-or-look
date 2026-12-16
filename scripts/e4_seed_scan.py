import json, re, sys, zipfile, glob, os
hits = {}
def scan_line(src, line):
    for m in re.finditer(r'"seed":\s*(\d+)', line):
        if int(m.group(1)) >= 190: hits.setdefault(src, set()).add(int(m.group(1)))
    for m in re.finditer(r'"key":\s*"[A-Z0-9]+-(\d{4})"', line):
        if int(m.group(1)) >= 190: hits.setdefault(src, set()).add(int(m.group(1)))
def scan_name(src, name):
    m = re.search(r'[A-Z]\d+[A-Z0-9]*-(\d{4})', name)
    if m and int(m.group(1)) >= 190: hits.setdefault(src, set()).add(int(m.group(1)))
n = 0
for root in sys.argv[1:]:
    if root.endswith(".zip"):
        z = zipfile.ZipFile(root)
        for i in z.namelist():
            n += 1; scan_name(f"{root}:{i}", i)
            if i.endswith((".jsonl", ".json")) and z.getinfo(i).file_size < 400e6:
                for line in z.open(i):
                    scan_line(f"{root}:{i}", line.decode(errors="ignore"))
    else:
        for dp, _, fs in os.walk(root):
            if "/.git" in dp: continue
            for f in fs:
                p = os.path.join(dp, f); n += 1; scan_name(p, p)
                if f.endswith((".jsonl", ".json")) and os.path.getsize(p) < 400e6:
                    with open(p, errors="ignore") as fh:
                        for line in fh: scan_line(p, line)
print("files scanned:", n)
print("seeds >= 190 found:" , {k: sorted(v)[:5] for k, v in hits.items()} if hits else "NONE")
