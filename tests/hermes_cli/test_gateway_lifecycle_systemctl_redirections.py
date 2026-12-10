"""Shell redirections must not become systemctl actions or unit operands."""

import pytest

from cron.lifecycle_guard import (
    contains_gateway_lifecycle_command,
    contains_gateway_lifecycle_command_or_referenced_script,
)


@pytest.mark.parametrize("text", [
    "systemctl --user 2>/dev/null restart hermes-gateway",
    "systemctl --user 2> /dev/null try-restart hermes-gateway.service",
    "systemctl --user >/dev/null stop hermes-gateway.service",
    "systemctl --user >>/dev/null start hermes-gateway.service",
    "systemctl --user </dev/null kill hermes-gateway.service",
    "systemctl --user 2>&1 reload-or-restart hermes-gateway.service",
    "systemctl --user 0<&0 reload-or-try-restart hermes-gateway.service",
    "systemctl --user &>/dev/null condrestart hermes-gateway.service",
    "systemctl --user >|/dev/null --now disable hermes-gateway.service",
    "systemctl --user <>/dev/null mask --now hermes-gateway.service",
    "systemctl --user <<< 'input data' try-restart hermes-gateway.service",
    "systemctl --user <<'EOF' try-restart hermes-gateway.service\nEOF",
    "systemctl --host 2>/dev/null example.invalid try-restart hermes-gateway.service",
    "sudo /bin/systemctl --user 2>/dev/null try-restart hermes-gateway.service",
    'sh -c \'system"ctl" --user 2>/dev/null try-restart hermes-gateway.service\'',
    'systemctl status "$(systemctl --user 2>/dev/null try-restart hermes-gateway.service)"',
    'systemctl status "`systemctl --user 2>/dev/null try-restart hermes-gateway.service`"',
    "systemctl --user < <(:) try-restart hermes-gateway.service",
    "systemctl --user 2> >(:) try-restart hermes-gateway.service",
    'systemctl --user < ""<(:) try-restart hermes-gateway.service',
    "systemctl --user 2> ''>(:) try-restart hermes-gateway.service",
    'systemctl --user < <(:)"" try-restart hermes-gateway.service',
    "systemctl --host < <(:) example.invalid try-restart hermes-gateway.service",
    "systemctl --user < <(cat <(:)) try-restart hermes-gateway.service",
    "systemctl --user 2> >(cat >(:)) try-restart hermes-gateway.service",
    "systemctl --user < <((:)) try-restart hermes-gateway.service",
    "systemctl --user < <(printf '%s' ')') try-restart hermes-gateway.service",
    'systemctl --user 2> >(printf "%s" ")") try-restart hermes-gateway.service',
    r"systemctl --user < <(printf %s \)) try-restart hermes-gateway.service",
    'systemctl --user < <(printf "%s" "$(printf %s x)") try-restart hermes-gateway.service',
    "systemctl --user < <(: # ignored )\n) try-restart hermes-gateway.service",
    "sh -c 'systemctl --user < <(:) try-restart hermes-gateway.service'",
    "systemctl status < <(systemctl try-restart hermes-gateway.service)",
    "systemctl status 2> >(systemctl try-restart hermes-gateway.service)",
    "systemctl status < <(cat <(systemctl try-restart hermes-gateway.service))",
    "systemctl status 2> >(cat >(systemctl try-restart hermes-gateway.service))",
    'systemctl status < <(printf "%s" "$(systemctl try-restart hermes-gateway.service)")',
    "sh -c 'systemctl status < <(systemctl try-restart hermes-gateway.service)'",
])
def test_systemctl_shell_redirections_do_not_hide_lifecycle_actions(text):
    assert contains_gateway_lifecycle_command(text), text
    assert contains_gateway_lifecycle_command_or_referenced_script(text), text


@pytest.mark.parametrize("text", [
    "systemctl --user 2>/dev/null status hermes-gateway.service",
    "systemctl --user 2>/dev/null try-restart nginx.service",
    "systemctl --user 2>/dev/null disable hermes-gateway.service",
    "systemctl --user 2>/dev/null mask hermes-gateway.service",
    "systemctl --user 2>hermes-gateway.service try-restart nginx.service",
    "systemctl --user 2>--now disable hermes-gateway.service",
    "systemctl --user 2>/dev/null disable hermes-gateway.service; echo --now",
    "systemctl --user 2>/dev/null try-restart nginx.service; echo hermes-gateway.service",
    "systemctl --user '2>/dev/null' try-restart hermes-gateway.service",
    'systemctl --user "2>/dev/null" try-restart hermes-gateway.service',
    r"systemctl --user 2\>/dev/null try-restart hermes-gateway.service",
    'subprocess.run(["systemctl", "--user", "2>/dev/null", "try-restart", "hermes-gateway.service"])',
    'subprocess.run(["systemctl", "status", "$(systemctl --user 2>/dev/null try-restart hermes-gateway.service)"])',
    "systemctl status '$(systemctl --user 2>/dev/null try-restart hermes-gateway.service)'",
    "systemctl status --property 'systemctl --user 2>/dev/null try-restart hermes-gateway.service'",
    "systemctl --user < <(:) status hermes-gateway.service",
    "systemctl --user 2> >(:) try-restart nginx.service",
    'systemctl --user < ""<(:) status hermes-gateway.service',
    "systemctl --user 2> ''>(:) try-restart nginx.service",
    'systemctl --user < <(:)"" status hermes-gateway.service',
    "systemctl --user < <(printf %s --now) disable hermes-gateway.service",
    "systemctl --user 2> >(printf %s hermes-gateway.service) try-restart nginx.service",
    "systemctl --user < <(cat <(:)) status hermes-gateway.service",
    "systemctl --user 2> >(cat >(:)) mask hermes-gateway.service",
    "systemctl --user '< <(:)' try-restart hermes-gateway.service",
    'systemctl --user "2> >(:)" try-restart hermes-gateway.service',
    r"systemctl --user \<\ \<\(:\) try-restart hermes-gateway.service",
    "systemctl status '<(systemctl try-restart hermes-gateway.service)'",
    'systemctl status ">(systemctl try-restart hermes-gateway.service)"',
    'subprocess.run(["systemctl", "--user", "< <(:)", "try-restart", "hermes-gateway.service"])',
    'subprocess.run(["systemctl", "status", ">(systemctl try-restart hermes-gateway.service)"])',
])
def test_systemctl_redirection_handling_preserves_argument_ownership(text):
    assert not contains_gateway_lifecycle_command(text), text
    assert not contains_gateway_lifecycle_command_or_referenced_script(text), text
