"""``hermes images`` — the profile's saved image references (``@ref:<name>`` in chat)."""

from __future__ import annotations

import argparse


def cmd_images(args: argparse.Namespace) -> int:
    from agent.image_references import ImageReferenceError
    action = getattr(args, "images_action", None) or "list"
    try:
        return _ACTIONS[action](args)
    except ImageReferenceError as exc:
        print(f"✗ {exc}")
        return 1


def _shown(path) -> str:
    from hermes_constants import display_hermes_home, get_hermes_home
    return f"{display_hermes_home()}/{path.relative_to(get_hermes_home()).as_posix()}"


def _save(args: argparse.Namespace) -> int:
    from agent.image_references import save_reference
    ref = save_reference(args.path, args.name, replace=args.replace)
    print(f"✓ Saved '{ref.name}' ({ref.bytes} bytes) to {_shown(ref.path)}")
    print(f"  Attach it in a chat by typing @ref:{ref.name}. Only this profile can use it.")
    print(f"  Remove it with: hermes images remove {ref.name}")
    return 0


def _list(_args: argparse.Namespace) -> int:
    from agent.image_references import library_dir, list_references
    refs = list_references()
    if not refs:
        print(f"No saved image references in this profile ({_shown(library_dir())}).")
        print("Save one with: hermes images save <path> --name <name>")
        return 0
    width = max(len(ref.name) for ref in refs)
    for ref in refs:
        state = "" if ref.path.is_file() else "  (file missing)"
        print(f"@ref:{ref.name:<{width}}  {ref.bytes:>9} bytes  saved {ref.saved_at}  from {ref.source_name}{state}")
    return 0


def _remove(args: argparse.Namespace) -> int:
    from agent.image_references import remove_reference
    ref = remove_reference(args.name)
    print(f"✓ Removed '{ref.name}' and deleted its saved copy. @ref:{ref.name} now attaches nothing.")
    return 0


_ACTIONS = {"save": _save, "list": _list, "remove": _remove, "rm": _remove}


def build_images_parser(subparsers) -> None:
    """Attach the ``images`` subcommand to ``subparsers``."""
    parser = subparsers.add_parser(
        "images", help="Save named reference photos to attach in chats as @ref:<name>",
        description="Manage this profile's saved image references. A saved photo is attached to a "
                    "message only where you type @ref:<name>; other profiles never see it.")
    sub = parser.add_subparsers(dest="images_action")
    save = sub.add_parser("save", help="Save a photo under a name")
    save.add_argument("path", help="PNG, JPEG, GIF or WebP file to save")
    save.add_argument("--name", required=True, help="Name to type after @ref: (lowercase, digits, - or _)")
    save.add_argument("--replace", action="store_true", help="Replace an existing reference with this name")
    sub.add_parser("list", help="List saved references")
    remove = sub.add_parser("remove", aliases=["rm"], help="Delete a saved reference")
    remove.add_argument("name", help="Name of the reference to delete")
    parser.set_defaults(func=cmd_images)
