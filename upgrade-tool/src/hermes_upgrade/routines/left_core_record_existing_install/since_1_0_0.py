from hermes_upgrade.passes.left_core_memory import State, apply_row, eligible

ROUTINE = "left-core-record-existing-install"
SINCE = "1.0.0"

# Copied from hermes-agent v1.0.0 hermes_cli/left_core_migration/rows.py:143-335; changes: local IDs.
ROWS = (
    "homeassistant",
    "spotify",
    "langfuse",
    "google-meet",
    "teams-pipeline",
    "camofox",
    "singularity",
    "agent-importers",
    "github-copilot",
    "google",
    "yuanbao",
    "dingtalk",
    "wecom",
    "weixin",
    "qqbot",
    "feishu",
)


# Original: probe from the shared, immutable pre-write snapshot.
def pending(work: dict, state: State) -> bool:
    return any(eligible(state, name, True, 2) for name in ROWS)


# Original: replay only this slot's contribution to the shared raw write.
def run(work: dict, state: State) -> None:
    for name in ROWS:
        if eligible(state, name, True, 2):
            apply_row(work, state, name, ROWS)
