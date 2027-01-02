"""Machine facts for the prompt: the shell probe reports the cgroup's memory and CPUs, not the host's."""

from __future__ import annotations

import os
import subprocess

import pytest

from hermes_cli.machine_facts import _facts_sh, parse_facts, split_probe_output

GIB = 1024**3


def _host_mem_kb() -> int:
    with open("/proc/meminfo", "r", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("MemTotal:"):
                return int(line.split()[1])
    raise AssertionError("no MemTotal")


@pytest.mark.platforms("linux")
@pytest.mark.parametrize(
    ("memory_max", "cpu_max", "memory_gb", "cores"),
    [
        (f"{4 * GIB}\n", "300000 100000\n", 4, 3),
        ("max\n", "max 100000\n", None, None),
    ],
)
def test_probe_clamps_reported_memory_and_cores_to_the_cgroup(
        tmp_path, memory_max, cpu_max, memory_gb, cores):
    """Regression for #177902: inside a container the probe clamped to nothing reported the host."""
    root = tmp_path / "cgroup"
    leaf = root / "kubepods" / "pod1"
    leaf.mkdir(parents=True)
    (root / "memory.max").write_text(memory_max, encoding="utf-8")
    (root / "kubepods" / "memory.max").write_text("max\n", encoding="utf-8")
    (leaf / "cpu.max").write_text(cpu_max, encoding="utf-8")
    procs = tmp_path / "cgroup.procs"
    procs.write_text("0::/kubepods/pod1\n", encoding="utf-8")

    result = subprocess.run(["sh", "-c", _facts_sh(str(root), str(procs))], capture_output=True,
                            text=True, encoding="utf-8", timeout=30, check=False, stdin=subprocess.DEVNULL)
    facts = parse_facts("Linux", "x86_64", "box", split_probe_output(result.stdout)[1])

    host_gb = round(_host_mem_kb() / 2**20)
    assert facts["memory_gb"] == (host_gb if memory_gb is None else min(host_gb, memory_gb))
    host_cores = len(os.sched_getaffinity(0))
    assert facts["cores"] == (host_cores if cores is None else min(host_cores, cores))
