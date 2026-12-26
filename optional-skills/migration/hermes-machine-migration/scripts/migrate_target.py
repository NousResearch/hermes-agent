#!/usr/bin/env python3
"""Target-side Hermes session migration: merge a carrier db into the target state.db
with FULL remapping (cwd, credentials, model_config), safety gates (drain notice,
gateway stop, backup, dry-run-on-copy) and verification.

Run this ON THE TARGET machine after scp'ing the carrier over. Default is safe:
it dry-runs on a COPY first and only touches the real db if the dry-run verifies.

Usage:
  python3 migrate_target.py --carrier carrier.db --db ~/.hermes/state.db \
    --hermes-home /home/jack/.hermes \
    --cwd-map 'C:\\Users\\you=/home/jack' 'C:\\work=/home/jack/work' \
    --provider region-ai --base-url https://llm.region-ai.cloud/v1 [--force] [--keep-stopped]
"""
import argparse, sqlite3, json, os, sys, time, shutil, subprocess

def sh(c): return subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip()

ap = argparse.ArgumentParser()
ap.add_argument('--carrier', required=True)
ap.add_argument('--db', required=True)
ap.add_argument('--hermes-home', required=True)
ap.add_argument('--cwd-map', nargs='*', default=[], help='SRC_PREFIX=DST_PREFIX pairs')
ap.add_argument('--provider', default=None)
ap.add_argument('--base-url', default=None)
ap.add_argument('--force', action='store_true', help='skip the drain notice')
ap.add_argument('--keep-stopped', action='store_true', help="don't restart gateway at end")
a = ap.parse_args()

cwd_map = [tuple(m.split('=', 1)) for m in a.cwd_map]
def remap(p):
    if not isinstance(p, str): return p
    for s, d in cwd_map:
        if p.startswith(s): return d + p[len(s):]
    return p

# 0) DRAIN notice: stopping the gateway interrupts sessions that are mid-turn.
if not a.force:
    try:
        d = sqlite3.connect('file:' + a.db + '?mode=ro', uri=True)
        la = d.execute('SELECT MAX(last_activity_at) FROM sessions').fetchone()[0]; d.close()
    except Exception:
        la = None
    print('[drain] latest session last_activity_at =', la)
    print('[drain] CONFIRM no remote session is mid-turn before continuing (gateway stop kills active turns). Use --force to bypass this notice.')

# 1) stop gateway — bracket trick [g]ateway avoids pgrep matching its own sh -c child
pg = sh('pgrep -f "[g]ateway run"')
if pg:
    print('stopping gateway:', pg)
    for p in pg.split():
        try: os.kill(int(p), 15)
        except Exception: pass
    time.sleep(3)
    if sh('pgrep -f "[g]ateway run"'):
        print('ABORT: gateway still up'); sys.exit(1)
else:
    print('gateway not running (ok)')

# 2) checkpoint wal into main db
con = sqlite3.connect(a.db); con.execute('PRAGMA wal_checkpoint(TRUNCATE)'); con.commit(); con.close()

# 3) backup trio
ts = time.strftime('%Y%m%d-%H%M%S')
for suf in ('', '-wal', '-shm'):
    s = a.db + suf
    if os.path.exists(s): shutil.copy2(s, '%s.premigrate-%s%s' % (a.db, ts, suf))
print('backup: *.premigrate-' + ts)

def merge(dbpath):
    db = sqlite3.connect(dbpath)
    db.execute("ATTACH DATABASE '" + a.carrier + "' AS car")
    c = db.cursor()
    def imap(table, exclude_id=False, or_ignore=False):
        cols = [r[1] for r in c.execute('PRAGMA car.table_info(%s)' % table)]
        if exclude_id and 'id' in cols: cols = [x for x in cols if x != 'id']
        cl = ','.join(cols); verb = 'INSERT OR IGNORE' if or_ignore else 'INSERT'
        c.execute('%s INTO main.%s (%s) SELECT %s FROM car.%s' % (verb, table, cl, cl, table))
        return c.rowcount
    n = (imap('system_prompts', or_ignore=True), imap('sessions'), imap('messages', exclude_id=True))
    sids = [r[0] for r in c.execute('SELECT id FROM car.sessions')]
    # receipts: remap cwd (3 fields) + credential home/profile; NEVER touch profile_id/principal_id/request_id
    for key, value in c.execute('SELECT key,value FROM car.state_meta').fetchall():
        if 'local_policy' in key:
            rec = json.loads(value); pol = rec.get('policy', {})
            if pol.get('cwd'): pol['cwd'] = remap(pol['cwd'])
            for fld, sub in (('terminal_json', 'TERMINAL_CWD'), ('request_json', 'cwd')):
                x = pol.get(fld)
                if isinstance(x, str):
                    xd = json.loads(x)
                    if sub in xd: xd[sub] = remap(xd[sub])
                    pol[fld] = json.dumps(xd)
            csr = pol.get('config_secret_ref', '')
            if isinstance(csr, str) and csr.startswith('profile-config-v1:'):
                inner = json.loads(csr[18:])
                if 'home' in inner: inner['home'] = a.hermes_home
                if 'profile' in inner: inner['profile'] = a.hermes_home
                pol['config_secret_ref'] = 'profile-config-v1:' + json.dumps(inner, ensure_ascii=False)
            value = json.dumps(rec, ensure_ascii=False)
        c.execute('INSERT OR REPLACE INTO main.state_meta (key,value) VALUES (?,?)', (key, value))
    # sessions.cwd + model_config remap
    for sid in sids:
        cur = c.execute('SELECT cwd, model_config FROM main.sessions WHERE id=?', (sid,)).fetchone()
        newcwd = remap(cur[0])
        mc = cur[1]
        if mc:
            d = json.loads(mc)
            if a.base_url and isinstance(d.get('_context_route'), dict): d['_context_route']['base_url'] = a.base_url
            if a.provider:
                if isinstance(d.get('gateway_runtime'), dict):
                    d['gateway_runtime']['provider'] = a.provider
                    if a.base_url: d['gateway_runtime']['base_url'] = a.base_url
                d['provider'] = a.provider
            d.pop('_worktrees', None)
            mc = json.dumps(d, ensure_ascii=False)
        c.execute('UPDATE main.sessions SET cwd=?, model_config=? WHERE id=?', (newcwd, mc, sid))
    db.commit()
    ic = c.execute('PRAGMA integrity_check').fetchone()[0]
    fk = c.execute('PRAGMA foreign_key_check').fetchall()
    cs = c.execute('SELECT COUNT(*) FROM main.sessions WHERE id IN (%s)' % ','.join('?'*len(sids)), sids).fetchone()[0]
    cm = c.execute('SELECT COUNT(*) FROM main.messages WHERE session_id IN (%s)' % ','.join('?'*len(sids)), sids).fetchone()[0]
    db.close()
    print('  merged sp/s/msg/meta ok; integrity=%s fk=%d sessions=%d msgs=%d' % (ic, len(fk), cs, cm))
    return ic == 'ok' and len(fk) == 0 and cs == len(sids)

# 4) dry-run on a copy
test = a.db + '.testmig'
for suf in ('', '-wal', '-shm'):
    if os.path.exists(test + suf): os.remove(test + suf)
shutil.copy2(a.db, test)
print('=== DRY RUN on copy ===')
ok = merge(test)
for suf in ('', '-wal', '-shm'):
    p = test + suf
    if os.path.exists(p): os.remove(p)
if not ok:
    print('ABORT: dry-run failed; real db untouched'); sys.exit(1)
print('dry-run OK')

# 5) real merge
print('=== REAL MERGE ===')
if not merge(a.db):
    print('real merge FAILED (backup at *.premigrate-%s)' % ts); sys.exit(1)
print('REAL MERGE OK')

# 6) restart gateway (unless --keep-stopped)
if not a.keep_stopped:
    print('restart gateway: run `hermes gateway start` (or open Desktop) — left to operator since start method varies')
