"""A gateway unit name held in a shell variable must not launder a lifecycle verb.

Branch C of `_GATEWAY_LIFECYCLE_PATTERN` anchors on `systemctl … verb … hermes-gateway` inside one
span. Maintenance scripts routinely resolve the unit once and name only the variable at the verb,
which left the gate open: the guard passed the script, and a `background=true` job that stops the
gateway is killed by the gateway's own shutdown, so its `start` never runs.
"""

import time

import pytest

from cron.lifecycle_guard import (
    contains_gateway_lifecycle_command,
    contains_gateway_lifecycle_command_or_referenced_script,
)

UNIT = "hermes-gateway-7944f2ae.service"


@pytest.mark.parametrize(
    "script",
    [
        # Bare assignment, double-quoted reference at the verb.
        f'#!/usr/bin/env bash\nUNIT={UNIT}\nsystemctl stop "$UNIT"\n',
        # Braced reference.
        f"#!/usr/bin/env bash\nUNIT={UNIT}\nsystemctl stop ${{UNIT}}\n",
        # Quoted assignment value.
        f'#!/usr/bin/env bash\nUNIT="{UNIT}"\nsystemctl restart $UNIT\n',
        # `export` prefix and a different variable name.
        f"#!/usr/bin/env bash\nexport GATEWAY_UNIT={UNIT}\nsystemctl disable ${{GATEWAY_UNIT}}\n",
        # Verb and reference split across lines via a line continuation.
        f"#!/usr/bin/env bash\nUNIT={UNIT}\nsystemctl \\\n  stop \"$UNIT\"\n",
        # Declaration builtins common under `set -euo pipefail`.
        f'readonly UNIT={UNIT}\nsystemctl stop "$UNIT"\n',
        f'f() {{\n  local -r unit={UNIT}\n  systemctl try-restart "${{unit:-}}"\n}}\n',
        f'declare -r UNIT={UNIT}\nsystemctl mask "$UNIT"\n',
        f'typeset UNIT="{UNIT}"\nsystemctl kill "$UNIT"\n',
        # Control: the literal form already fired before this fix.
        f"#!/usr/bin/env bash\nsystemctl stop {UNIT}\n",
    ],
)
def test_variable_indirected_gateway_lifecycle_is_blocked(script):
    assert contains_gateway_lifecycle_command(script) is True


@pytest.mark.parametrize(
    "script",
    [
        # A non-gateway unit in the same variable shape stays allowed.
        '#!/usr/bin/env bash\nUNIT=nginx.service\nsystemctl stop "$UNIT"\n',
        # The label alone, with only a read-only verb, is not a lifecycle command.
        f'#!/usr/bin/env bash\nUNIT={UNIT}\nsystemctl is-active "$UNIT"\n',
        # `Restart` as a property name is not a verb.
        f'UNIT={UNIT}\nsystemctl show "$UNIT" -p Restart\n',
        f'UNIT={UNIT}\nsystemctl show "$UNIT" --property=Restart\n',
        # The label in a comment plus an unrelated lifecycle verb stays allowed.
        f'#!/usr/bin/env bash\n# restarts {UNIT} out of band\nUNIT=nginx.service\nsystemctl restart "$UNIT"\n',
    ],
)
def test_unrelated_scripts_still_pass(script):
    assert contains_gateway_lifecycle_command(script) is False


def test_many_assignments_and_spans_scan_quickly():
    """The scan runs inside the gateway, so it must not grow as variables x systemctl lines."""
    script = "".join(f"V{i}=hermes-gateway\n" for i in range(1000)) + "systemctl stop nginx\n" * 1000
    started = time.monotonic()
    assert contains_gateway_lifecycle_command(script) is False
    assert time.monotonic() - started < 5


def test_referenced_script_is_scanned_end_to_end(tmp_path):
    """The shape that took a production gateway down for 4h39m, via the real entry point."""
    script = tmp_path / "vacuum_state_db.sh"
    script.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        f"UNIT={UNIT}\n"
        "echo stopping\n"
        'systemctl stop "$UNIT"\n'
        "sqlite3 state.db 'VACUUM;'\n"
        'systemctl start "$UNIT"\n',
        encoding="utf-8",
    )
    assert contains_gateway_lifecycle_command_or_referenced_script(f"bash {script}") is True
