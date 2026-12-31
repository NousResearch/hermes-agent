#!/usr/bin/env python3
"""Target-side Hermes session migration: merge a carrier db into the target state.db.

Performs full remapping (cwd, credential home/profile, model_config provider/base_url),
safety gates (drain notice, gateway stop, backup, dry-run-on-copy) and verification.
Run on the TARGET machine after copying the carrier over. Safe by default: dry-runs on
a COPY first and only touches the real db if the dry-run verifies.

Usage:
  migrate_target.py --carrier carrier.db --db <state.db> --hermes-home <hermes_dir>
      --cwd-map <src_prefix>=<dst_prefix> [--provider P] [--base-url U] [--force] [--fresh]

Windows path prefixes use their native separators; pass them literally to --cwd-map.
"""
import argparse
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time

GATEWAY_PATTERN = "[g]ateway run"  # bracket trick: pgrep never matches this literal


def run_pgrep(pattern):
    """pgrep -f -> list of pids, or None if pgrep could not run. No-match (exit 1) is normal."""
    try:
        proc = subprocess.run(
            ["pgrep", "-f", pattern], capture_output=True, text=True,
            timeout=15, stdin=subprocess.DEVNULL, check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"[warn] pgrep unavailable: {exc}", file=sys.stderr)
        return None
    return proc.stdout.split()


def gateway_pids():
    if os.name == "nt":
        print("[warn] automated gateway stop is unsupported on Windows; stop it manually "
              "(hermes gateway stop / Task Manager) then re-run with --force", file=sys.stderr)
        return None
    return run_pgrep(GATEWAY_PATTERN)


def stop_gateway(force):
    pids = gateway_pids()
    if pids is None:
        if not force:
            print("ABORT: cannot confirm gateway stopped (see warning); "
                  "use --force to proceed anyway", file=sys.stderr)
            return False
        print("[warn] --force: proceeding without a confirmed gateway stop")
        return True
    if not pids:
        print("gateway not running (ok)")
        return True
    print(f"stopping gateway: {pids}")
    for pid in pids:
        try:
            os.kill(int(pid), 15)
        except (ProcessLookupError, ValueError, OSError) as exc:
            print(f"  kill {pid}: {exc}", file=sys.stderr)
    time.sleep(3)
    still = run_pgrep(GATEWAY_PATTERN)
    if still:
        print(f"ABORT: gateway still up: {still}", file=sys.stderr)
        return False
    print("gateway stopped")
    return True


def make_remapper(cwd_map):
    def remap(path):
        if not isinstance(path, str):
            return path
        for src, dst in cwd_map:
            if path.startswith(src):
                return dst + path[len(src):]
        return path
    return remap


def car_has_table(c, table):
    return c.execute(
        "SELECT name FROM car.sqlite_master WHERE type='table' AND name=?", (table,)
    ).fetchone() is not None


def remap_receipt(value, hermes_home, remap):
    rec = json.loads(value)
    pol = rec.get("policy", {})
    if pol.get("cwd"):
        pol["cwd"] = remap(pol["cwd"])
    for field, subkey in (("terminal_json", "TERMINAL_CWD"), ("request_json", "cwd")):
        blob = pol.get(field)
        if isinstance(blob, str):
            parsed = json.loads(blob)
            if subkey in parsed:
                parsed[subkey] = remap(parsed[subkey])
            pol[field] = json.dumps(parsed)
    csr = pol.get("config_secret_ref", "")
    prefix = "profile-config-v1:"
    if isinstance(csr, str) and csr.startswith(prefix):
        inner = json.loads(csr[len(prefix):])
        if "home" in inner:
            inner["home"] = hermes_home
        if "profile" in inner:
            inner["profile"] = hermes_home
        pol["config_secret_ref"] = prefix + json.dumps(inner, ensure_ascii=False)
    return json.dumps(rec, ensure_ascii=False)


def remap_model_config(mc, provider, base_url):
    if not mc:
        return mc
    cfg = json.loads(mc)
    if base_url and isinstance(cfg.get("_context_route"), dict):
        cfg["_context_route"]["base_url"] = base_url
    if provider:
        if isinstance(cfg.get("gateway_runtime"), dict):
            cfg["gateway_runtime"]["provider"] = provider
            if base_url:
                cfg["gateway_runtime"]["base_url"] = base_url
        cfg["provider"] = provider
    cfg.pop("_worktrees", None)
    return json.dumps(cfg, ensure_ascii=False)


def merge(dbpath, opts):
    db = sqlite3.connect(dbpath)
    db.execute(f"ATTACH DATABASE '{opts.carrier}' AS car")
    c = db.cursor()

    def insert_map(table, exclude_id=False, or_ignore=False):
        if not car_has_table(c, table):
            print(f"  [skip] carrier has no {table} table")
            return 0
        cols = [r[1] for r in c.execute(f"PRAGMA car.table_info({table})")]
        if exclude_id and "id" in cols:
            cols = [x for x in cols if x != "id"]
        collist = ",".join(cols)
        verb = "INSERT OR IGNORE" if or_ignore else "INSERT"
        c.execute(f"{verb} INTO main.{table} ({collist}) SELECT {collist} FROM car.{table}")
        return c.rowcount

    sids = [r[0] for r in c.execute("SELECT id FROM car.sessions")]
    if opts.fresh:
        placeholders = ",".join("?" * len(sids))
        c.execute(f"DELETE FROM main.messages WHERE session_id IN ({placeholders})", sids)
        c.execute(f"DELETE FROM main.sessions WHERE id IN ({placeholders})", sids)
        keys = []
        for s in sids:
            keys += ["gateway.local_policy.v1:" + s,
                     "gateway.local_legacy.v1:" + s,
                     "gateway.prompts.v1." + s]
        placeholders_k = ",".join("?" * len(keys))
        c.execute(f"DELETE FROM main.state_meta WHERE key IN ({placeholders_k})", keys)
        print(f"  --fresh: cleared existing rows for {len(sids)} session(s)")

    insert_map("system_prompts", or_ignore=True)
    insert_map("sessions")
    insert_map("messages", exclude_id=True)

    for key, value in c.execute("SELECT key,value FROM car.state_meta").fetchall():
        if "local_policy" in key:
            value = remap_receipt(value, opts.hermes_home, opts.remap)
        c.execute("INSERT OR REPLACE INTO main.state_meta (key,value) VALUES (?,?)", (key, value))

    for sid in sids:
        cur = c.execute("SELECT cwd, model_config FROM main.sessions WHERE id=?", (sid,)).fetchone()
        newcwd = opts.remap(cur[0])
        mc = remap_model_config(cur[1], opts.provider, opts.base_url)
        c.execute("UPDATE main.sessions SET cwd=?, model_config=? WHERE id=?", (newcwd, mc, sid))

    db.commit()
    integrity = c.execute("PRAGMA integrity_check").fetchone()[0]
    fk = c.execute("PRAGMA foreign_key_check").fetchall()
    placeholders = ",".join("?" * len(sids))
    n_sess = c.execute(f"SELECT COUNT(*) FROM main.sessions WHERE id IN ({placeholders})", sids).fetchone()[0]
    n_msg = c.execute(f"SELECT COUNT(*) FROM main.messages WHERE session_id IN ({placeholders})", sids).fetchone()[0]
    db.close()
    print(f"  merged: integrity={integrity} fk={len(fk)} sessions={n_sess} msgs={n_msg}")
    return integrity == "ok" and not fk and n_sess == len(sids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--carrier", required=True)
    ap.add_argument("--db", required=True)
    ap.add_argument("--hermes-home", required=True)
    ap.add_argument("--cwd-map", nargs="*", default=[], help="<src_prefix>=<dst_prefix> pairs")
    ap.add_argument("--provider", default=None)
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--force", action="store_true",
                    help="proceed even if the gateway stop cannot be confirmed")
    ap.add_argument("--fresh", action="store_true",
                    help="delete existing target rows for these sessions first (re-sync)")
    args = ap.parse_args()

    args.remap = make_remapper([tuple(m.split("=", 1)) for m in args.cwd_map])

    if not args.force:
        latest = None
        try:
            ro = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
            latest = ro.execute("SELECT MAX(last_activity_at) FROM sessions").fetchone()[0]
            ro.close()
        except sqlite3.Error as exc:
            print(f"[drain] could not read last_activity_at: {exc}", file=sys.stderr)
        print(f"[drain] latest session last_activity_at = {latest}")
        print("[drain] CONFIRM no remote session is mid-turn before continuing; "
              "--force bypasses this notice.")

    if not stop_gateway(args.force):
        sys.exit(1)

    con = sqlite3.connect(args.db)
    con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    con.commit()
    con.close()

    ts = time.strftime("%Y%m%d-%H%M%S")
    for suffix in ("", "-wal", "-shm"):
        src = args.db + suffix
        if os.path.exists(src):
            shutil.copy2(src, f"{args.db}.premigrate-{ts}{suffix}")
    print(f"backup prefix: {args.db}.premigrate-{ts}")

    test = args.db + ".testmig"
    for suffix in ("", "-wal", "-shm"):
        if os.path.exists(test + suffix):
            os.remove(test + suffix)
    shutil.copy2(args.db, test)
    print("=== DRY RUN on copy ===")
    dry_ok = merge(test, args)
    for suffix in ("", "-wal", "-shm"):
        path = test + suffix
        if os.path.exists(path):
            os.remove(path)
    if not dry_ok:
        print("ABORT: dry-run failed; real db untouched. Gateway left stopped - "
              "restart with `hermes gateway start`.", file=sys.stderr)
        sys.exit(1)
    print("dry-run OK")

    print("=== REAL MERGE ===")
    if not merge(args.db, args):
        print(f"real merge FAILED (backup at {args.db}.premigrate-{ts}). Gateway left stopped - "
              "restart it.", file=sys.stderr)
        sys.exit(1)
    print("REAL MERGE OK")
    print("gateway left stopped - restart with `hermes gateway start` or open Desktop.")


if __name__ == "__main__":
    main()
