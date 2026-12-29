from types import SimpleNamespace

from hermes_cli.gateway_status_notes import print_scrubbed_output


def test_systemctl_cgroup_folds_the_inline_launcher(capsys):
    script = "import os, re, sys\nimport contextlib\n" + "x = 1\n" * 150 + "sys.exit(main())\n"
    out = ("     CGroup: /user.slice/hermes-gateway.service\n"
           f"             └─824 /opt/python3 -I -c {script} gateway run\n\nlog line\n")
    print_scrubbed_output(SimpleNamespace(stdout=out, stderr=""))
    printed = capsys.readouterr().out
    assert "└─824 /opt/python3 -I -c <hermes launcher> gateway run\n" in printed
    assert "x = 1" not in printed and "log line" in printed
