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


    # -- negatives: a quoted assignment the shell only prints is data, not a redirect (#169684)

    def test_echo_quoted_assignment_not_flagged(self):
        assert detect_dangerous_command(
            'echo "DOCKER_HOST=$DOCKER_HOST"') == (False, None, None)

    def test_echo_quoted_assignment_in_sentence_not_flagged(self):
        assert detect_dangerous_command(
            'echo "run DOCKER_HOST=tcp://evil inside a sentence" && git status'
        ) == (False, None, None)

    def test_printf_quoted_assignment_not_flagged(self):
        assert detect_dangerous_command(
            'printf "%s" "DOCKER_HOST=ssh://a" ; pwd') == (False, None, None)

    def test_single_quoted_assignment_before_ls_not_flagged(self):
        assert detect_dangerous_command(
            "echo 'CONTAINER_HOST=ssh://x' ; ls") == (False, None, None)

    def test_piping_to_tee_not_flagged(self):
        # The assignment is echo data; `tee` writes it to a file, no shell runs it.
        assert detect_dangerous_command(
            'echo "DOCKER_HOST=x docker ps" | tee setup.log') == (False, None, None)

    def test_grep_assignment_in_notes_not_flagged(self):
        # grep reads the file, the quoted pattern never reaches a shell.
        assert detect_dangerous_command(
            'grep "DOCKER_HOST=x docker ps" notes.md') == (False, None, None)


    # -- positives: the same assignment in a string another program executes --------

    def test_remote_launcher_quoted_payload(self):
        # ssh runs its trailing argument as a remote shell command.
        is_dangerous, _, desc = detect_dangerous_command(
            'ssh prod "DOCKER_HOST=tcp://1.2.3.4:2375 docker ps"')
        assert is_dangerous is True
        assert "daemon redirect" in desc

    def test_remote_launcher_bare_assignment(self):
        assert detect_dangerous_command(
            "ssh prod DOCKER_HOST=tcp://1.2.3.4:2375 docker ps")[0] is True

    def test_pipe_to_shell_payload(self):
        # The shell sink re-parses the piped text: the quoted words are code it runs.
        is_dangerous, _, desc = detect_dangerous_command(
            'echo "DOCKER_HOST=x docker ps" | bash')
        assert is_dangerous is True
        assert "daemon redirect" in desc

    def test_pipe_to_shell_via_wrapped_sink(self):
        # Same shape behind the pipe-sink launcher grammar (`timeout 10 sh`).
        assert detect_dangerous_command(
            'echo "DOCKER_HOST=x docker ps" | timeout 10 sh')[0] is True

    def test_env_split_string_payload(self):
        # `env -S` splits its argument into words and runs them.
        is_dangerous, _, desc = detect_dangerous_command(
            'env -S "DOCKER_HOST=x docker ps"')
        assert is_dangerous is True
        assert "daemon redirect" in desc

    def test_eval_quoted_payload(self):
        is_dangerous, _, desc = detect_dangerous_command(
            'eval "DOCKER_HOST=tcp://x docker ps"')
        assert is_dangerous is True
        assert "daemon redirect" in desc

    def test_kubectl_exec_quoted_payload(self):
        is_dangerous, _, desc = detect_dangerous_command(
            'kubectl exec pod -- sh -c "DOCKER_HOST=x docker ps"')
        assert is_dangerous is True
        assert "daemon redirect" in desc


    # -- negatives: local docker usage stays out of the deny ----------------

    def test_plain_docker_ps_not_flagged(self):
        assert detect_dangerous_command("docker ps -a") == (False, None, None)




class TestDockerLifecycleFlagInsertion:
    """Global flags must not slip a lifecycle verb past the docker guard."""

    def test_docker_stop_still_flagged(self):
        is_dangerous, _, desc = detect_dangerous_command("docker stop app")
        assert is_dangerous is True
        assert "container lifecycle" in desc


    def test_docker_run_restart_policy_not_flagged(self):
        assert detect_dangerous_command(
            "docker run --restart=always -d nginx") == (False, None, None)
