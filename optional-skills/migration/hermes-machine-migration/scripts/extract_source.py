#!/usr/bin/env python3
"""Source-side: extract selected Hermes sessions from state.db into a small carrier db.
Deterministic + read-only on source. Run on the SOURCE machine, then scp the carrier over.

Usage:
  python3 extract_source.py --db <state.db> --out carrier.db --by-cwd <folder>
  python3 extract_source.py --db <state.db> --out carrier.db --ids <sid> [<sid> ...]

Pulls: sessions + messages + referenced system_prompts (FK) + state_meta receipts.
Migrates the FULL cwd set incl. subagent runs (Desktop filters those from view; migrating costs nothing).
"""
import argparse, sqlite3, os

ap = argparse.ArgumentParser()
ap.add_argument('--db', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--ids', nargs='*', default=[])
ap.add_argument('--by-cwd', default=None, help='sessions whose cwd is this folder or under it')
a = ap.parse_args()

BS = chr(92)  # backslash, via chr() to avoid escape-sequence warnings
if os.path.exists(a.out): os.remove(a.out)
src = sqlite3.connect('file:' + a.db + '?mode=ro', uri=True)
car = sqlite3.connect(a.out)
sc, cc = src.cursor(), car.cursor()

def copy(table, where, params):
    sql = sc.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone()[0]
    cc.execute(sql)
    cols = [r[1] for r in sc.execute('PRAGMA table_info(%s)' % table)]
    rows = sc.execute('SELECT * FROM %s WHERE %s' % (table, where), params).fetchall()
    ph = ','.join('?' * len(cols))
    cc.executemany('INSERT INTO %s (%s) VALUES (%s)' % (table, ','.join(cols), ph), rows)
    return len(rows)

if a.ids:
    ph = ','.join('?' * len(a.ids))
    sids = [r[0] for r in sc.execute('SELECT id FROM sessions WHERE id IN (%s)' % ph, a.ids)]
elif a.by_cwd:
    root = a.by_cwd.rstrip('/').rstrip(BS)
    pats = [root, root + '/%', root + BS + '%']
    sids = [r[0] for r in sc.execute('SELECT id FROM sessions WHERE cwd=? OR cwd LIKE ? OR cwd LIKE ?', pats)]
else:
    raise SystemExit('need --ids or --by-cwd')
print('selected sessions:', len(sids))
if not sids:
    raise SystemExit('no sessions matched')

ph = ','.join('?' * len(sids))
n_s = copy('sessions', 'id IN (%s)' % ph, sids)
n_m = copy('messages', 'session_id IN (%s)' % ph, sids)
hashes = [r[0] for r in sc.execute('SELECT DISTINCT system_prompt_hash FROM sessions WHERE id IN (%s)' % ph, sids) if r[0]]
n_sp = 0
for h in hashes:
    n_sp += copy('system_prompts', 'hash=?', (h,))
meta_keys = []
for s in sids:
    meta_keys += ['gateway.local_policy.v1:' + s, 'gateway.local_legacy.v1:' + s, 'gateway.prompts.v1.' + s]
phk = ','.join('?' * len(meta_keys))
n_meta = copy('state_meta', 'key IN (%s)' % phk, meta_keys)
car.commit()
print('carrier: sessions=%d messages=%d system_prompts=%d state_meta=%d size=%d' % (n_s, n_m, n_sp, n_meta, os.path.getsize(a.out)))
src.close(); car.close()
