"""Docker/Podman daemon-redirect and lifecycle flag-insertion detection.

Inspired by Claude Code 2.1.214, which added permission prompts for docker
commands (including the Podman ``docker`` shim) carrying daemon-redirect
flags (``--url``, ``--connection``, ``--identity``, and Podman's remote
mode) that previously ran without one.

A daemon redirect makes a local-looking command operate on a different
(often remote) daemon, so any docker/podman invocation carrying one
requires approval regardless of subcommand.
"""

from approval.gate import detect_dangerous_command


class TestDockerDaemonRedirect:
    def test_docker_dash_h_remote_host(self):
        is_dangerous, key, desc = detect_dangerous_command(
            "docker -H ssh://prod-host stop app")
        assert is_dangerous is True
        assert key is not None
        assert "daemon redirect" in desc

    def test_docker_long_host_flag_equals_form(self):
        is_dangerous, _, desc = detect_dangerous_command(
            "docker --host=tcp://10.0.0.5:2375 ps")
        assert is_dangerous is True
        assert "daemon redirect" in desc


    def test_container_host_env_prefix(self):
        is_dangerous, _, _ = detect_dangerous_command(
            "CONTAINER_HOST=ssh://root@prod:22/run/podman/podman.sock podman ps")
        assert is_dangerous is True

    def test_podman_url_flag(self):
        is_dangerous, _, desc = detect_dangerous_command(
            "podman --url ssh://core@remote:22/run/podman.sock ps")
        assert is_dangerous is True
        assert "daemon redirect" in desc


    def test_docker_host_env_assignment_positions_flagged(self):
        for command in (
            "DOCKER_HOST=tcp://evil docker ps",
            "export DOCKER_HOST=tcp://evil",
            "export FOO=1 DOCKER_HOST=tcp://evil",
            "FOO=1 DOCKER_HOST=tcp://evil docker ps",
            "env DOCKER_HOST=tcp://evil docker ps",
            "env -i FOO=1 DOCKER_HOST=tcp://evil docker ps",
            "sudo DOCKER_HOST=tcp://evil docker ps",
            "sudo -u root DOCKER_HOST=tcp://evil docker ps",
            "cd /tmp && DOCKER_HOST=tcp://evil docker ps",
            "declare -x DOCKER_HOST=tcp://evil",
        ):
            is_dangerous, _, desc = detect_dangerous_command(command)
            assert is_dangerous is True, command
            assert "daemon redirect" in desc, command

    # -- negatives: local docker usage stays out of the deny ----------------

    def test_plain_docker_ps_not_flagged(self):
        assert detect_dangerous_command("docker ps -a") == (False, None, None)

    def test_docker_host_text_in_echo_argument_not_flagged(self):
        # #169684: read-only diagnostics that merely print the variable are
        # not daemon redirects, quoted or not.
        for command in (
            'echo "DOCKER_HOST=$DOCKER_HOST"',
            'whoami; hostname; id; echo "DOCKER_HOST=$DOCKER_HOST"; pwd',
            "printf 'DOCKER_HOST=%s\\n' \"$DOCKER_HOST\"",
            "echo DOCKER_HOST=tcp://x",
            "grep -r DOCKER_HOST=tcp://x .",
            "printenv DOCKER_HOST",
        ):
            assert detect_dangerous_command(command) == (False, None, None), command

    def test_quoted_separator_before_daemon_var_not_flagged(self):
        # A separator inside quoted diagnostic text is data, not a command
        # boundary, for every variable the rule governs.
        for command in (
            'echo "status; DOCKER_HOST=local"',
            "echo 'a|DOCKER_CONTEXT=prod'",
            'echo "x && CONTAINER_HOST=ssh://h"',
            "printf 'a; CONTAINER_CONNECTION=ssh://h'",
        ):
            assert detect_dangerous_command(command) == (False, None, None), command

    def test_other_daemon_vars_assignment_positions_flagged(self):
        for command in (
            "DOCKER_CONTEXT=prod docker ps",
            "CONTAINER_HOST=ssh://h podman ps",
            "CONTAINER_CONNECTION=ssh://h podman ps",
            'DOCKER_HOST="tcp://evil" docker ps',
            "export CONTAINER_HOST='ssh://evil'",
            'env "DOCKER_HOST=tcp://evil" docker ps',
            "export 'DOCKER_CONTEXT=prod'",
        ):
            is_dangerous, _, desc = detect_dangerous_command(command)
            assert is_dangerous is True, command
            assert "daemon redirect" in desc, command




class TestDockerLifecycleFlagInsertion:
    """Global flags must not slip a lifecycle verb past the docker guard."""

    def test_docker_stop_still_flagged(self):
        is_dangerous, _, desc = detect_dangerous_command("docker stop app")
        assert is_dangerous is True
        assert "container lifecycle" in desc


    def test_docker_run_restart_policy_not_flagged(self):
        assert detect_dangerous_command(
            "docker run --restart=always -d nginx") == (False, None, None)
