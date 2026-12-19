# Copied from croniter 6.0.0 and 6.2.4 (MIT)

Keep these private; passes use `hermes_upgrade.lib.cron_eval`. The older import requires pytz,
but the caller supplies ZoneInfo or fixed offsets, never pytz rules. Both use python-dateutil.
Both wheels already use relative imports. The only rewritten lines are the local patch below.

To regenerate from `croniter-6.0.0-py2.py3-none-any.whl` and `croniter-6.2.4-py3-none-any.whl`,
run Bash here (set OLD and NEW to their respective extraction roots), check the wheel digests,
then apply the local patch with `patch -p1` from this directory and check the installed digests:

```sh
mkdir -p croniter_6_0_0 croniter_6_2_4
cp "$OLD"/croniter/{__init__,croniter}.py "$OLD"/croniter-6.0.0.dist-info/LICENSE croniter_6_0_0/
cp "$NEW"/croniter/{__init__,croniter}.py "$NEW"/croniter-6.2.4.dist-info/licenses/LICENSE croniter_6_2_4/
sha256sum croniter_*/*py croniter_*/LICENSE
```

Wheel SHA-256 by destination, before the local patch (no bundled tests or distribution metadata):

```text
35417375bc8f71342120e16dce614cd276c2940bc16ca8769a59d305ae8d7c75  croniter_6_0_0/__init__.py
b1b4cfed9b1a05aaad66c0b3a460707d77083e4fac294b00cf167c9e11c3e480  croniter_6_0_0/croniter.py
a8f952e6c6bb30b0cfcf71c304e3931160d2a9b578d6eddfa5cc18c832e17ed3  croniter_6_0_0/LICENSE
5e6e3a55e93088474159f43b117de9d798393247ed254f9d5c12a46472e416e8  croniter_6_2_4/__init__.py
66466b64bf51687458b0ea6f95c5a15a295b7d7e05f30eee01889dc2e25ff1c3  croniter_6_2_4/croniter.py
a8f952e6c6bb30b0cfcf71c304e3931160d2a9b578d6eddfa5cc18c832e17ed3  croniter_6_2_4/LICENSE
```

## Local patch

Upstream `is_32bit()` runs at import and calls `platform.architecture()`, which on Linux and
macOS executes `file -b <sys.executable>` in a subprocess. The tool never starts a process
(docs/DESIGN.md, docs/ROUTINES.md), so the patch drops that probe only. The pointer size
(`struct.calcsize("P")`) and `sys.maxsize` checks stay, and so does the import-time
`fromtimestamp(3999999999)` overflow probe that sets `OVERFLOW32B_MODE`. Both remaining checks
describe the running process; `platform.architecture()` described the executable file and
differs only for an interpreter whose binary is not the process it runs in.
Everything else, including random (`R`/`H`) expansion, is upstream behaviour.

```diff
--- a/croniter_6_0_0/croniter.py
+++ b/croniter_6_0_0/croniter.py
@@ -8,7 +8,6 @@
 import copy
 import datetime
 import math
-import platform
 import random
 import re
 import struct
@@ -33,10 +32,8 @@
     bits = struct.calcsize("P") * 8

     # Method 2: Check platform architecture string
-    try:
-        architecture = platform.architecture()[0]
-    except RuntimeError:
-        architecture = None
+    # hermes_upgrade: platform.architecture() runs `file` on sys.executable; never at import.
+    architecture = None

     # Method 3: Check maxsize (sys.maxint in Python 2)
     try:
--- a/croniter_6_2_4/croniter.py
+++ b/croniter_6_2_4/croniter.py
@@ -4,7 +4,6 @@
 import copy
 import datetime
 import math
-import platform
 import random
 import re
 import struct
@@ -28,10 +27,8 @@
     bits = struct.calcsize("P") * 8

     # Method 2: Check platform architecture string
-    try:
-        architecture = platform.architecture()[0]
-    except RuntimeError:
-        architecture = None
+    # hermes_upgrade: platform.architecture() runs `file` on sys.executable; never at import.
+    architecture = None

     # Method 3: Check maxsize
     is_small_maxsize = sys.maxsize <= 2**32
```

SHA-256 of the installed patched files (the other four files are the wheel bytes above):

```text
9f7663213effd5a6a0f359c0b7034ed2cb24178b49c151c2fbb9faf143ff5b27  croniter_6_0_0/croniter.py
511fe1b4c52974ced66bf0e8fe5fe6c7e90b7eb0b3c3b6649356382b5526dd68  croniter_6_2_4/croniter.py
```
