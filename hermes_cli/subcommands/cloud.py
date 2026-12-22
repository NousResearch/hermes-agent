"""``hermes cloud`` subcommand parser."""

from __future__ import annotations


def _cmd_cloud(args):
    from hermes_cli.cloud_agents.cli import cmd_cloud

    return cmd_cloud(args)


def build_cloud_parser(subparsers) -> None:
    """Attach the ``cloud`` subcommand to ``subparsers``."""
    parser = subparsers.add_parser(
        "cloud", help="Copy this computer's agents into a Hermes Cloud machine",
        description="List your Hermes Cloud agents, copy this computer's agents into one (beside the agents "
        "already there, or into a new one created for them), and undo that. Uses this install's Nous sign-in "
        "(hermes auth add nous).")
    actions = parser.add_subparsers(dest="cloud_action")
    actions.add_parser("list", help="List your Hermes Cloud agents")

    move = actions.add_parser(
        "transfer", help="Copy this computer's agents into a cloud machine, beside the agents already there",
        description="Copy this computer's agents (profiles) into a Hermes Cloud machine as new agents beside "
        "the ones already there: each one's memory, persona, skills, chats, routines, settings and API keys. "
        "Nothing there is replaced and nothing here changes; sign-ins (auth.json) stay here. An agent whose "
        "name the cloud machine already uses (the default agent always does) gets a new name. Messaging bots "
        "arrive switched off and routines paused. --replace instead replaces the whole cloud agent with this "
        "Hermes (hermes import --keep-host; it backs itself up first). The command prints how to undo.")
    target = move.add_mutually_exclusive_group()
    target.add_argument("--agent", metavar="NAME_OR_ID", help="The cloud agent to copy into (or replace)")
    target.add_argument("--new", nargs="?", const="", metavar="NAME",
                        help="Create a new cloud agent (named after this machine unless NAME is given)")
    # Not --profile: the global -p/--profile scan takes that flag before argparse sees it.
    move.add_argument("--only", action="append", metavar="NAME[=NEWNAME]",
                      help="Copy only this agent (repeatable; default: every agent), named NEWNAME on the cloud machine")
    move.add_argument("--replace", action="store_true",
                      help="Replace the whole cloud agent with this Hermes instead of adding agents beside it")
    move.add_argument("--yes", "-y", action="store_true",
                      help="Do not ask for confirmation (a name the cloud machine uses must be set with --only)")

    undo = actions.add_parser("undo", help="Undo a transfer to a cloud agent")
    undo.add_argument("--agent", metavar="NAME_OR_ID", required=True, help="The cloud agent to restore")
    point = undo.add_mutually_exclusive_group(required=True)
    point.add_argument("--transfer", metavar="ID", help="The transfer id a copy of agents printed: removes the "
                       "agents it added, nothing else")
    point.add_argument("--archive", help="The undo point a --replace transfer printed (a backup on the cloud agent)")
    undo.add_argument("--yes", "-y", action="store_true", help="Do not ask for confirmation")

    parser.set_defaults(func=_cmd_cloud)
