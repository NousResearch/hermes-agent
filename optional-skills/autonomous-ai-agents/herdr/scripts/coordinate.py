"""Coordinate local Herdr agents from a Hermes terminal. All targets are explicit."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import subprocess
import sys
import time


REVIEW_FLAGS = {
    "codex": ("--sandbox", "read-only"),
    "agy": ("--mode", "plan"),
    "claude": ("--permission-mode", "plan"),
    "grok": ("--permission-mode", "plan"),
}


# No transcript leaves the process by default. For a targeted excerpt suppress
# whole lines, including values with whitespace, rather than echoing prefixes.
SENSITIVE = re.compile(
    r"authorization|bearer|cookie|token|pass(?:word|wd|phrase)|secret|credential|api[-_ ]?key"
    r"|https?://|@|[/\\](?:users|home)[/\\]|[a-z]:\\|(?:sk-|gh[pousr]_|github_pat_|xox[baprs]-)"
    r"|(?:^|\s)[A-Z_][A-Z0-9_]*\s*=|[A-Za-z0-9_+/=-]{32,}", re.IGNORECASE
)


def excerpt(output):
    if re.search(r"(?:BEGIN|END) [^\n]*PRIVATE KEY", output, re.IGNORECASE):
        return "[withheld]"
    lines = output.splitlines()[-20:]
    return "\n".join("[withheld]" if SENSITIVE.search(line) or not line.isprintable()
                     else line[:300] for line in lines)


def public_row(row, include_excerpt=False):
    result = {key: row[key] for key in (
        "name", "kind", "workspace_id", "pane_id", "terminal_id", "status",
        "delivery", "wait_status", "error", "inspection_error",
    ) if key in row}
    if include_excerpt and row.get("output"):
        result["excerpt"] = excerpt(row["output"])
    return result


class HerdrError(Exception):
    """A CLI failure, including an ambiguous delivery or malformed response."""


def field(obj, key, expected=str):
    value = obj.get(key) if isinstance(obj, dict) else None
    if not isinstance(value, expected) or (expected is str and not value):
        raise HerdrError(f"Invalid Herdr response field {key}")
    return value


def validate_text(value, label):
    # Herdr scans global flags even after subcommands. Keep prompts as one paste,
    # including multiline requests, without accepting escape or control keys.
    if (not isinstance(value, str) or not value.strip() or value.startswith("-")
            or any(c != "\n" and (ord(c) < 32 or 127 <= ord(c) <= 159) for c in value)):
        raise ValueError(f"Invalid {label}. Use plain text without a leading dash or control keys.")
    return value


def validate_name(name):
    if not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_-]{0,31}", name):
        raise ValueError("Invalid agent name")
    return name


def load_plan(stream):
    tasks = json.load(stream)
    if not isinstance(tasks, list) or not tasks:
        raise ValueError("Expected a nonempty JSON task array")
    names = set()
    for task in tasks:
        if not isinstance(task, dict) or set(task) != {"name", "kind", "cwd", "prompt"}:
            raise ValueError("Each task requires exactly name, kind, cwd and prompt")
        name = validate_name(task["name"])
        if name in names:
            raise ValueError(f"Duplicate name {name}")
        names.add(name)
        validate_name(task["kind"])
        validate_text(task["prompt"], "prompt")
        path = Path(validate_text(task["cwd"], "cwd"))
        if not path.is_absolute() or not path.is_dir():
            raise ValueError(f"Expected an existing absolute directory for {name}")
    return tasks


class Herdr:
    def __init__(self, session, timeout, lines):
        if not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,63}", session):
            raise ValueError("Invalid session name")
        self.session = session
        self.timeout = timeout
        self.lines = lines

    def call(self, *args, seconds=15, text=False):
        # Herdr gives an explicit --session precedence over inherited socket and session variables.
        try:
            proc = subprocess.run(
                ["herdr", "--session", self.session, *args],
                stdin=subprocess.DEVNULL, capture_output=True, encoding="utf-8",
                errors="replace", timeout=seconds, check=False,
            )
        except subprocess.TimeoutExpired:
            raise HerdrError(f"{args[0]} {args[1]} timed out. Inspect before retrying.") from None
        except OSError as exc:
            raise HerdrError("Cannot launch Herdr. Check installation and permissions.") from exc
        if proc.returncode:
            raise HerdrError(f"Herdr {args[0]} {args[1]} exited {proc.returncode}. Inspect the local session.")
        if text:  # agent read prints the terminal contents directly, even for JSON-looking text.
            return proc.stdout
        try:
            return field(json.loads(proc.stdout), "result", dict)
        except json.JSONDecodeError as exc:
            raise HerdrError(f"Invalid JSON from {args[0]} {args[1]}") from exc

    def agents(self):
        agents = field(self.call("agent", "list"), "agents", list)
        if any(not isinstance(a, dict) or not isinstance(a.get("name", ""), str) for a in agents):
            raise HerdrError("Malformed agent list")
        return agents

    def check_identity(self, record, response):
        name = record["name"]
        agent = field(response, "agent", dict)
        if field(agent, "name") != name:
            raise HerdrError("Agent name changed")
        if "kind" in record and field(agent, "agent") != record["kind"]:
            raise HerdrError(f"Unexpected agent kind for {name}")
        for key in ("workspace_id", "pane_id", "terminal_id"):
            value = field(agent, key)
            if key in record and record[key] != value:
                raise HerdrError(f"{key} mismatch for {name}")
            record[key] = value
        record["status"] = field(agent, "agent_status")
        return agent

    def observe(self, record):
        return self.check_identity(record, self.call("agent", "get", record["name"]))

    def worker(self, record, prompt=None, read_only=False):
        name = record["name"]
        try:
            if "kind" in record:
                flags = REVIEW_FLAGS.get(record["kind"]) if read_only else None
                self.call("agent", "start", name, "--kind", record["kind"],
                          "--pane", record["pane_id"], *(("--", *flags) if flags else ()), seconds=40)
                # Grok Build 2 and agy can report idle before the welcome screen accepts
                # input. Allow startup to settle, then check the same pane again.
                if record["kind"] in ("grok", "agy") and prompt is not None:
                    self.observe(record)
                    if record["status"] == "blocked":
                        raise HerdrError("Agent needs attention. No prompt sent.")
                    time.sleep(2)
            if prompt is not None:
                current = self.observe(record)
                # Herdr explicitly accepts Codex's prompt-ready signal during initial detection.
                codex_start = record.get("kind") == "codex" and record["status"] == "unknown"
                if not current.get("interactive_ready") or (record["status"] not in ("idle", "done") and not codex_start):
                    raise HerdrError("Agent is not ready. No prompt sent.")
                record["delivery"] = "unconfirmed"
                result = self.call("agent", "prompt", record["pane_id"], prompt, "--wait", "--timeout",
                                   str(self.timeout * 1000), seconds=self.timeout + 10)
                self.check_identity(record, result)
                record["wait_status"] = record["status"]
                record["delivery"] = "settled"
        except HerdrError as exc:
            record["error"] = str(exc)
        try:
            self.observe(record)
            # Herdr cannot scroll alternate-screen history while a dialog is open.
            source = "recent-unwrapped" if record["status"] in ("idle", "done") else "visible"
            record["output"] = self.call("agent", "read", record["pane_id"], "--source", source,
                                         "--lines", str(self.lines), text=True)
        except HerdrError as exc:
            if str(exc) != record.get("error"):
                record["inspection_error"] = str(exc)
        return record

    def run(self, tasks):
        occupied = {a.get("name") for a in self.agents()}
        conflicts = occupied.intersection(t["name"] for t in tasks)
        if conflicts:
            raise ValueError(f"Agent names already active: {sorted(conflicts)}")
        results = []
        workspace = None
        for task in tasks:
            record = {"name": task["name"], "kind": task["kind"]}
            results.append(record)
            try:
                if workspace is None:
                    create = ("workspace", "create")
                else:
                    create = ("tab", "create", "--workspace", workspace)
                result = self.call(*create, "--cwd", task["cwd"], "--label", task["name"], "--no-focus")
                root = field(result, "root_pane", dict)
                workspace = workspace or field(root, "workspace_id")
                if field(root, "workspace_id") != workspace:
                    raise HerdrError("Unexpected workspace in tab response")
                record.update(workspace_id=workspace, pane_id=field(root, "pane_id"),
                              terminal_id=field(root, "terminal_id"))
            except HerdrError as exc:
                record["error"] = str(exc)
                for item in results[:-1]:
                    item["error"] = "Layout incomplete. No agent started."
                results.extend({"name": t["name"], "error": "Skipped after layout failure"}
                               for t in tasks[len(results):])
                return results

        with ThreadPoolExecutor(max_workers=min(8, len(tasks))) as pool:
            return list(pool.map(self.worker, results, (task["prompt"] for task in tasks),
                                 (task.get("read_only", False) for task in tasks)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True, help="Running local Herdr session")
    parser.add_argument("--timeout", type=int, default=120, help="Seconds per prompt")
    parser.add_argument("--lines", type=int, default=100, help="Recent rows per agent")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list")
    commands.add_parser("run").add_argument("plan", type=Path)
    collect = commands.add_parser("collect")
    collect.add_argument("names", nargs="+")
    collect.add_argument("--excerpt", action="store_true", help="Show filtered lines for one named agent")
    follow = commands.add_parser("prompt", help="Read a follow-up from stdin")
    follow.add_argument("name")
    follow.add_argument("pane_id")
    args = parser.parse_args()
    if not 1 <= args.timeout <= 3600 or not 1 <= args.lines <= 1000:
        parser.error("Use 1–3600 seconds and 1–1000 lines")
    try:
        client = Herdr(args.session, args.timeout, args.lines)
        if args.command == "list":
            rows = [{k: agent.get(k) for k in ("name", "agent", "workspace_id", "pane_id", "agent_status")}
                    for agent in client.agents()]
        elif args.command == "run":
            with args.plan.open(encoding="utf-8") as stream:
                tasks = load_plan(stream)
            rows = client.run(tasks)
        elif args.command == "collect":
            if args.excerpt and len(args.names) != 1:
                raise ValueError("An excerpt requires exactly one named agent")
            rows = [client.worker({"name": validate_name(name)}) for name in args.names]
        else:
            rows = [client.worker({"name": validate_name(args.name), "pane_id": args.pane_id},
                                  validate_text(sys.stdin.read().rstrip("\n"), "prompt"))]
        if args.command != "list":
            rows = [public_row(row, args.command == "collect" and args.excerpt) for row in rows]
    except (HerdrError, OSError, ValueError) as exc:
        print(json.dumps({"session": args.session, "error": "Cannot access plan" if isinstance(exc, OSError) else str(exc)}), file=sys.stderr)
        return 1
    print(json.dumps({"session": args.session, "agents": rows}, ensure_ascii=False))
    return int(any("error" in r or "inspection_error" in r or r.get("wait_status") == "blocked"
                   or r.get("status", "idle") not in ("idle", "done")
                   for r in rows))


if __name__ == "__main__":
    sys.exit(main())
