"""``hermes x_mentions ...``: list reply drafts and publish one after explicit confirmation."""

from __future__ import annotations

import argparse
import sys

from .adapter import PLATFORM_NAME, DraftStore, PublishError, publish_draft


def register_cli(parser: argparse.ArgumentParser) -> None:
    subs = parser.add_subparsers(dest="x_mentions_command", required=False)
    subs.add_parser("drafts", help="List received mentions and their draft replies")
    p_pub = subs.add_parser("publish", help="Post the draft reply to one mention (asks first)")
    p_pub.add_argument("post_id", help="Id of the mention to answer (from `hermes x_mentions drafts`)")
    p_pub.add_argument("--yes", action="store_true", help="Skip the confirmation prompt")
    parser.set_defaults(func=dispatch)


def dispatch(args: argparse.Namespace) -> int:
    sub = getattr(args, "x_mentions_command", None) or "drafts"
    return _publish(args) if sub == "publish" else _drafts(args)


def _drafts(_args: argparse.Namespace) -> int:
    mentions = DraftStore().read()["mentions"]
    if not mentions:
        print("No X mentions received yet.")
        return 0
    for post_id, rec in sorted(mentions.items(), key=lambda kv: int(kv[0])):
        print(f"{post_id}  [{rec['status']}]  @{rec.get('author') or rec.get('author_id')}: {rec['text']}")
        if rec.get("draft"):
            print(f"    draft: {rec['draft']}")
        if rec.get("reply_id"):
            print(f"    published as {rec['reply_id']}")
    return 0


def _route_config():
    from gateway.config import Platform, PlatformConfig, load_gateway_config
    return load_gateway_config().platforms.get(Platform(PLATFORM_NAME)) or PlatformConfig(enabled=False)


def _publish(args: argparse.Namespace) -> int:
    store = DraftStore()
    rec = store.read()["mentions"].get(str(args.post_id))
    if rec is None or not rec.get("draft"):
        print(f"No draft reply for mention {args.post_id}.", file=sys.stderr)
        return 1
    print(f"Mention from @{rec.get('author') or rec.get('author_id')}: {rec['text']}")
    print(f"Reply to publish publicly: {rec['draft']}")
    if not args.yes:
        try:
            answer = input("Publish this reply on X? [y/N] ").strip().lower()
        except EOFError:
            answer = ""
        if answer not in ("y", "yes"):
            print("Not published.")
            return 1
    try:
        reply_id = publish_draft(str(args.post_id), config=_route_config(), store=store)
    except PublishError as exc:
        print(f"Not published: {exc}", file=sys.stderr)
        return 1
    print(f"Published reply {reply_id}.")
    return 0
