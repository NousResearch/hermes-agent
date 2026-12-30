"""Diagnosis: files on the system drive modified in the last N minutes, summed by folder."""
import collections
import os
import sys
import time

import psutil

since = time.time() - 60 * float(sys.argv[1])
sizes: collections.Counter[str] = collections.Counter()
stack = ["C:\\"]
while stack:
    try:
        entries = list(os.scandir(stack.pop()))
    except OSError:
        continue
    for e in entries:
        try:
            if e.is_dir(follow_symlinks=False) and not e.is_junction():
                stack.append(e.path)
            elif e.is_file(follow_symlinks=False) and (st := e.stat(follow_symlinks=False)).st_mtime > since:
                sizes["\\".join(e.path.split("\\")[:7])] += st.st_size
        except OSError:
            pass
print("page file:", psutil.swap_memory())
for path, size in sizes.most_common(40):
    print(f"WRITTEN {size / 2**20:9.1f} MiB  {path}")
