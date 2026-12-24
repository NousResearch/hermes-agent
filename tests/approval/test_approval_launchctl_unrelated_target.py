"""Tests for launchctl target scoping in terminal dangerous-command detection.

Regression for #171579: a `.hermes` path or `hermes` token in another command
must not cause a `launchctl` command with a concrete, unrelated LaunchAgent
service target to be classified as stopping/restarting the Hermes launchd
service, while genuine Hermes targets, plist paths (whose Label lives inside the
file), domain-wide teardowns, and unresolved targets remain guarded.
"""

import pytest

from approval.detection.patterns import detect_dangerous_command


class TestLaunchctlUnrelatedTargetsNotFlagged:
    @pytest.mark.parametrize(
        "command",
        [
            'printf \'%s\\n\' "$HOME/.hermes/kanban/attachments/example.patch" && launchctl kickstart -k gui/501/com.example.notes-admin',
            "cat ~/.hermes/notes.txt; launchctl bootout gui/501/com.example.notes-admin",
            "ls ~/.hermes; launchctl bootout system/com.example.unrelated",
            'ls "$HOME/.hermes/logs" && sudo launchctl stop com.example.worker',
            'echo "checking .hermes notes" && launchctl kill SIGTERM gui/501/com.example.worker',
            'cat ~/.hermes/x && launchctl kickstart -k "gui/$uid/com.example.notes-admin"',
        ],
    )
    def test_concrete_unrelated_launchctl_target_is_allowed(self, command):
        dangerous, _, _ = detect_dangerous_command(command)
        assert dangerous is False, command


class TestLaunchctlHermesAndAmbiguousTargetsGuarded:
    @pytest.mark.parametrize(
        "command",
        [
            "launchctl stop ai.hermes.gateway",
            "launchctl kickstart -k gui/501/ai.hermes.gateway",
            "launchctl unload ~/Library/LaunchAgents/ai.hermes.gateway.plist",
            "printf '%s\\n' \"$HOME/.hermes/a.patch\" && launchctl kickstart -k gui/501/ai.hermes.gateway",
            'cat ~/.hermes/notes.txt && launchctl bootout "gui/$uid/$label"',
            "echo ai.hermes.gateway | xargs launchctl stop",
            "cat ~/.hermes/notes.txt && launchctl bootout gui/501",
            "ls ~/.hermes; launchctl bootout system",
            "cat ~/.hermes/kanban/item.md && launchctl bootout gui/501 /Library/LaunchAgents/com.example.notes-admin.plist",
            'printf \'%s\\n\' "$HOME/.hermes/a.patch" && launchctl unload "$HOME/Library/LaunchAgents/com.example.notes-admin.plist"',
            "cp ~/Library/LaunchAgents/ai.hermes.*way.plist /tmp/x.plist && launchctl unload /tmp/x.plist",
            "cp ~/Library/LaunchAgents/ai.hermes.dashboard.plist /tmp/d.plist && launchctl bootout gui/501 /tmp/d.plist",
            "launchctl stop com.example.sync; launchctl list | grep hermes | awk '{print $3}' | xargs -n1 launchctl stop",
            "launchctl stop com.example.sync; find ~/Library/LaunchAgents -name 'ai.hermes*' -exec launchctl unload {} \\;",
            "ls ~/.hermes; cd ~/Library && launchctl unload LaunchAgents",
            "ls ~/.hermes; cd ~/Library && launchctl bootout gui/501 LaunchAgents",
            "cat ~/.hermes/notes.txt && launchctl unload ~/Library/LaunchAgents/*.plist",
            (
                "uid=$(id -u); for item in 'ai.hermes.gateway-apollo:/a.plist' "
                "'ai.hermes.gateway:/Users/botuser/Library/LaunchAgents/ai.hermes.gateway.plist'; "
                "do label=${item%%:*}; plist=${item#*:}; "
                'launchctl bootout "gui/$uid/$label"; '
                'launchctl bootstrap "gui/$uid" "$plist"; done'
            ),
        ],
    )
    def test_hermes_or_ambiguous_launchctl_target_is_flagged(self, command):
        dangerous, key, _ = detect_dangerous_command(command)
        assert dangerous is True, command
        assert key == "stop/restart hermes launchd service (kills running agents)"
