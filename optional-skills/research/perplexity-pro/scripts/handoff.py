#!/usr/bin/env python3
"""Local Perplexity Pro handoff. Only the user submits the public brief."""

import argparse
from datetime import UTC, datetime
import json
import os
from pathlib import Path
import re
import secrets
import stat
import subprocess
import sys
from tempfile import NamedTemporaryFile
import time
from urllib.parse import urlsplit


ID = re.compile(r"\bpr-[0-9a-f]{10}\b")
MAX_BYTES = 1024 * 1024


URL = re.compile(r'https?://[^\s<>"\]]+', re.IGNORECASE)
PRIVATE = re.compile(
    r"(?i)(?:\b(?:bearer|authorization|password|api[-_ ]?key|secret|access[-_ ]?token|cookie)\s*[:= ]"
    r"|(?:^|\s)(?:sk-|gh[pousr]_|github_pat_|xox[baprs]-)|[\w.+-]+@[\w.-]+\.\w+"
    r"|/(?:Users|home)/|PRIVATE KEY-----)"
)


def default_root():
    config = Path.home() / ".config" / "perplexity-pro" / "root"
    if not config.exists():
        return Path.home() / ".perplexity-pro"
    root = Path(read_text(config)).expanduser()
    if not root.is_absolute():
        raise ValueError("Configure an absolute research directory")
    return root


def directory(path):
    path.mkdir(mode=0o700, exist_ok=True)
    if path.is_symlink() or not path.is_dir():
        raise ValueError("Expected a private local directory")
    if os.name == "posix" and path.stat().st_mode & 0o077:
        raise ValueError("Choose a private directory with owner-only permissions")
    return path


def read_text(path):
    if path.is_symlink() or not stat.S_ISREG(path.stat().st_mode):
        raise ValueError("Expected a regular file")
    with path.open("rb") as stream:
        return decode(stream.read(MAX_BYTES + 1))


def decode(data):
    if len(data) > MAX_BYTES or b"\0" in data:
        raise ValueError("Provide UTF-8 Markdown up to 1 MiB")
    text = data.decode("utf-8-sig").strip()
    if not text:
        raise ValueError("Empty input")
    return text


def publish(path, text):
    # A concurrent reader should see either a complete file or no file at all.
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(text.encode("utf-8"))
    try:
        os.link(tmp.name, path)
    except FileExistsError:
        raise ValueError("Preserved existing file") from None
    finally:
        Path(tmp.name).unlink()


def public_url(raw):
    # Keep fragments and signed queries in the local export only.
    try:
        url = urlsplit(raw)
        if (url.hostname and "." in url.hostname and url.username is None
                and "\\" not in url.netloc and not PRIVATE.search(url.path)):
            return url._replace(query="", fragment="").geturl()
    except ValueError:
        return ""
    return ""


def citations(text):
    links = set()
    for link in URL.findall(text):
        clean = public_url(link.rstrip(".,;:!?)"))
        if clean:
            links.add(clean)
    return links


def public_answer(text):
    if "PRIVATE KEY-----" in text.upper():
        raise ValueError("Review the sensitive answer locally")
    # Strip parameters before presenting the selected answer to the model.
    def replace_link(match):
        raw = match.group()
        suffix = ")" if raw.endswith(")") else ""
        return (public_url(raw.removesuffix(suffix)) or "[withheld]") + suffix

    clean = URL.sub(replace_link, text)
    return "\n".join("[withheld]" if PRIVATE.search(line) else line for line in clean.splitlines())


def check_question(question):
    if PRIVATE.search(question) or any(public_url(url) != url for url in URL.findall(question)):
        raise ValueError("Remove private details and URL credentials, parameters or fragments from the public brief")


class Inbox:
    def __init__(self, root):
        self.root = directory(root)
        self.requests = directory(root / "requests")
        self.results = directory(root / "results")
        self.archive = directory(root / "archive")

    def create(self, question, project, task):
        if len(question) > 12000 or ID.search(question):
            raise ValueError("Use a focused question without an earlier request ID")
        check_question(question)
        if project and not project.is_dir():
            raise ValueError("Project must be an existing directory")
        key = "pr-" + secrets.token_hex(5)
        folder = self.requests / key
        folder.mkdir(mode=0o700)
        context = dict(created=datetime.now(UTC).isoformat(),
                       project=str(project.resolve()) if project else None, task=task)
        brief = (f"# Research request {key}\n\n{question}\n\n"
                 f"Return a Markdown answer beginning with {key}. Include a concise conclusion, "
                 "evidence with direct source URLs for each material claim, dates or versions "
                 "where relevant, and caveats. Prefer primary documentation. Flag uncertainty. "
                 "Only research and report. Do not change files or perform actions.\n")
        publish(folder / "context.json", json.dumps(context, ensure_ascii=False))
        publish(folder / "brief.md", brief)
        return self.status(key)

    def paths(self, key):
        if not ID.fullmatch(key):
            raise ValueError("Invalid request ID")
        folder = self.requests / key
        if folder.is_symlink() or not folder.is_dir():
            raise ValueError("Unknown or archived request")
        return folder, self.results / f"{key}.md"

    def validate(self, key, text):
        folder, _ = self.paths(key)
        if set(ID.findall(text)) != {key}:
            raise ValueError(f"Answer must match {key}. Copy the full answer including its ID.")
        if text.startswith(f"# Research request {key}") or read_text(folder / "brief.md") in text:
            raise ValueError("The copied text contains the request. Supply the answer only.")
        links = citations(text)
        if not links:
            raise ValueError("Include direct HTTP or HTTPS source links in the answer")
        return links

    def status(self, key, wait=0):
        folder, result = self.paths(key)
        info = dict(id=key, state="pending", brief=str((folder / "brief.md").relative_to(self.root)),
                    result=str(result.relative_to(self.root)))
        deadline = time.monotonic() + wait
        while True:
            if result.exists() or result.is_symlink():
                try:
                    links = self.validate(key, read_text(result))
                    info.update(state="ready", source_count=len(links))
                    return info
                except ValueError as exc:
                    info.update(state="needs_attention", reason=str(exc))
            if time.monotonic() >= deadline:
                return info
            time.sleep(min(1, max(0, deadline - time.monotonic())))

    def listing(self):
        for folder in sorted(self.requests.iterdir()):
            if ID.fullmatch(folder.name) and not folder.is_symlink() and folder.is_dir():
                # Listing never reads another project's answer or task.
                result = self.results / f"{folder.name}.md"
                yield {"id": folder.name, "state": "received" if result.exists() else "pending"}

    def read(self, key):
        _, result = self.paths(key)
        text = read_text(result)
        self.validate(key, text)
        return dict(id=key, answer=public_answer(text))

    def present(self, key):
        folder, result = self.paths(key)
        if result.exists() or result.is_symlink():
            raise ValueError("Result already present. Check status before continuing.")
        brief = read_text(folder / "brief.md")
        check_question(brief)
        subprocess.run(["/usr/bin/open", "-a", "Perplexity"], check=True, timeout=15)
        subprocess.run(["/usr/bin/pbcopy"], input=brief.encode(), check=True, timeout=10)
        return dict(id=key, state="copied", submitted=False)

    def receive(self, key, args):
        folder, result = self.paths(key)
        if args.repair:
            if (result.is_symlink() or not result.is_file()
                    or self.status(key)["state"] != "needs_attention"):
                raise ValueError("Only an incomplete regular result file can be repaired")
        elif result.exists() or result.is_symlink():
            raise ValueError("Result already present. Check status before continuing.")
        if args.clipboard:
            data = subprocess.run(["/usr/bin/pbpaste"], stdout=subprocess.PIPE,
                                  check=True, timeout=10).stdout
            text = decode(data)
        elif args.file:
            text = read_text(args.file)
        else:
            text = decode(sys.stdin.buffer.read(MAX_BYTES + 1))
        self.validate(key, text)
        if args.repair:
            # Retain the incomplete export alongside the request for later inspection.
            backup = folder / f"incomplete-{secrets.token_hex(5)}.md"
            if self.status(key)["state"] != "needs_attention":
                raise ValueError("The result changed. Check status again.")
            result.rename(backup)
        publish(result, text + "\n")
        report = self.status(key)
        if args.repair:
            report["preserved"] = str(backup.relative_to(self.root))
        return report

    def finish(self, key):
        folder, result = self.paths(key)
        dest = self.archive / key
        if self.status(key)["state"] != "ready" or dest.exists() or dest.is_symlink():
            raise ValueError("Archive requires a ready result and an unused destination")
        # Move the answer with the brief. Roll back if the directory move fails.
        answer = folder / "result.md"
        if answer.exists() or answer.is_symlink():
            raise ValueError("Unexpected result in the request folder")
        result.rename(answer)
        try:
            folder.rename(dest)
        except OSError:
            answer.rename(result)
            raise
        return dict(id=key, state="archived", folder=str(dest.relative_to(self.root)),
                    result=str((dest / "result.md").relative_to(self.root)))


def run(args):
    inbox = Inbox(args.root.expanduser() if args.root else default_root())
    commands = {
        "init": lambda: dict(state="initialized"),
        "list": lambda: list(inbox.listing()),
        "read": lambda: inbox.read(args.id),
        "create": lambda: inbox.create(decode(sys.stdin.buffer.read(MAX_BYTES + 1)), args.project,
                                        read_text(args.task_file) if args.task_file else None),
        "status": lambda: inbox.status(args.id, args.wait),
        "receive": lambda: inbox.receive(args.id, args),
        "present": lambda: inbox.present(args.id),
        "archive": lambda: inbox.finish(args.id),
    }
    if args.command == "status" and not 0 <= args.wait <= 900:
        raise ValueError("Wait must be between 0 and 900 seconds")
    return commands[args.command]()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="Override the private research folder")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("init", help="Create the private folders")
    commands.add_parser("list", help="List active handoffs")
    new = commands.add_parser("create", help="Read a public research question from standard input")
    new.add_argument("--task-file", type=Path, help="Private follow-up scope stored only in local context")
    new.add_argument("--project", type=Path, help="Local project directory")
    for command in ("present", "status", "read", "receive", "archive"):
        sub = commands.add_parser(command)
        sub.add_argument("id")
        if command == "status":
            sub.add_argument("--wait", type=int, default=0, help="Seconds to wait for a file")
        if command == "receive":
            sub.add_argument("--repair", action="store_true", help="Preserve an incomplete result and import a correction")
            source = sub.add_mutually_exclusive_group()
            source.add_argument("--file", type=Path)
            source.add_argument("--clipboard", action="store_true", help="Read the current clipboard once")
    args = parser.parse_args()
    try:
        result = run(args)
    except (OSError, subprocess.SubprocessError):
        print(json.dumps({"error": "File or Mac app unavailable. Check locally."}), file=sys.stderr)
        return 1
    except ValueError as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
