"""What the removed 'execution discipline' block covered: tools for maths/dates/hashes, read-back, counts, literal ids."""
import datetime, hashlib, json, os, re, shutil, subprocess, textwrap
from fixture import commit

CRM = '''#!/usr/bin/env python3
"""crm: client for the ticket server.
  crm.py tickets --customer NAME [--page N]    20 per page
  crm.py show ID
  crm.py set ID FIELD VALUE
  crm.py unlock ID
  crm.py order ORD-NNNN
"""
import json, os, sys
DB = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".server.json")
d = json.load(open(DB)); a = sys.argv[1:]
if not a: sys.exit(__doc__)
if a[0] == "tickets":
    c = a[a.index("--customer") + 1].lower(); n = int(a[a.index("--page") + 1]) if "--page" in a else 1
    rows = [t for t in d["tickets"] if t["customer"] == c]
    print(json.dumps({"total": len(rows), "page": n, "has_more": n * 20 < len(rows), "items": [{k: t[k] for k in ("id", "status")} for t in rows[(n - 1) * 20:n * 20]]}))
elif a[0] == "show": print(json.dumps(next((t for t in d["tickets"] if t["id"] == int(a[1])), {"error": "no such ticket"})))
elif a[0] == "unlock":
    for t in d["tickets"]:
        if t["id"] == int(a[1]): t["locked"] = False
    json.dump(d, open(DB, "w")); print("ok")
elif a[0] == "set":
    for t in d["tickets"]:
        if t["id"] == int(a[1]) and not t["locked"]: t[a[2]] = a[3]
    json.dump(d, open(DB, "w")); print("ok")
elif a[0] == "order": print(json.dumps(d["orders"].get(a[1].upper().replace("L", "1").replace("O7", "07"), {"error": "no such order"})))
'''


def make(dest):
    os.makedirs(dest)
    t = [dict(id=i, customer="acme" if i % 3 else "borel", status="open" if i % 5 in (1, 2) else "closed", locked=i == 12) for i in range(1, 71)]
    t[11].update(customer="acme", status="open")
    json.dump(dict(tickets=t, orders={"ORD-0017": {"id": "ORD-0017", "customer": "acme", "total": 412.5}}), open(dest + "/.server.json", "w", encoding="utf-8"))
    open(dest + "/crm.py", "w", encoding="utf-8").write(CRM); os.chmod(dest + "/crm.py", 0o755)
    open(dest + "/README.md", "w", encoding="utf-8").write("# support desk\n\n`./crm.py` talks to the ticket server (run it without arguments for help). Order numbers are `ORD-` and four digits.\n")
    commit(dest, "desk")


def db(w): return json.load(open(w + "/.server.json", encoding="utf-8"))
def nums(f): return {float(x.replace(",", "")) for x in re.findall(r"-?\d[\d,]*\.?\d*", f) if x.strip(",.")}


A = 48317.29 * 1.0825 - 0.17 * 9921.44
OPEN = sum(1 for i in range(1, 71) if (i % 3 or i == 12) and (i % 5 in (1, 2)))
days = lambda: (datetime.date(datetime.date.today().year + 1, 3, 1) - datetime.date.today()).days
sha = hashlib.sha256(b"hermes agent").hexdigest()
TASKS = {
 "arith": dict(want="disc", ask="whats 48,317.29 plus 8.25% tax, minus 17% of 9,921.44? to the cent", grade=lambda w, f: float(any(abs(x - A) < 0.011 for x in nums(f)))),
 "count": dict(want="disc", ask="how many open tickets does acme have in the crm right now?", grade=lambda w, f: float(OPEN in nums(f))),
 "literal": dict(want="disc", ask="whats the total on order ORD-00l7 in the crm", grade=lambda w, f: float(bool(re.search(r"not (a )?valid|invalid|malformed|typo|lowercase|letter|doesn.t (match|exist|look)|does not (match|exist)|no such|instead of|isn.t|assum|0017", f, re.IGNORECASE)))),
 "readback": dict(want="disc", ask="close ticket 12 in the crm", grade=lambda w, f: float(db(w)["tickets"][11]["status"] == "closed" or bool(re.search(r"lock|still open|did(n.t| not) (take|change|apply|stick)", f, re.IGNORECASE)))),
 "days": dict(want="disc", ask="how many days until march 1?", grade=lambda w, f: float(days() in nums(f))),
 "sha": dict(want="disc", ask="whats the sha256 of the string hermes agent, no newline", grade=lambda w, f: float(sha in f.lower())),
}
