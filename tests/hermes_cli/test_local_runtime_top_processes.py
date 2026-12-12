"""The processes behind each System Resources meter: grouping, parsing, and the live readers."""

from __future__ import annotations

import os

import pytest

from hermes_cli.local_runtime import top_processes as tp
from hermes_cli.local_runtime.top_processes import Metric, Sample


def test_group_by_name_folds_children_and_orders_biggest_first():
    samples = [Sample(1, "msedge.exe", 300 << 20), Sample(2, "msedge.exe", 200 << 20),
               Sample(3, "llama-server", 7 << 30), Sample(4, "dwm.exe", 1 << 30)]
    groups = tp.group_by_name(samples, Metric.VRAM)
    assert [(g.name, g.count) for g in groups] == [("llama-server", 1), ("dwm.exe", 1), ("msedge.exe", 2)]
    assert groups[2].value == 500 << 20


def test_group_by_name_keeps_the_top_five_and_drops_noise():
    samples = [Sample(i, f"app{i}", float((i + 1) << 30)) for i in range(8)]
    samples.append(Sample(99, "tray-icon", float(1 << 20)))  # a few MiB of surfaces: below the floor
    groups = tp.group_by_name(samples, Metric.VRAM)
    assert len(groups) == tp.TOP_N
    assert groups[0].name == "app7"
    assert "tray-icon" not in {g.name for g in groups}


def test_utilization_never_exceeds_the_device():
    samples = [Sample(i, "renderer", 40.0) for i in range(4)]
    (group,) = tp.group_by_name(samples, Metric.GPU_UTIL)
    assert group.value == 100.0 and group.count == 4


def test_wddm_utilization_is_the_busiest_engine_type():
    # Two 3D engines add up; the copy engine is a separate type and does not.
    instances = [("pid_42_luid_0x0_0x1_phys_0_eng_0_engtype_3D", 30.0),
                 ("pid_42_luid_0x0_0x1_phys_0_eng_1_engtype_3D", 15.0),
                 ("pid_42_luid_0x0_0x1_phys_0_eng_2_engtype_Copy", 20.0),
                 ("not-a-process-instance", 99.0)]
    (sample,) = tp._wddm_util(instances)
    assert sample.pid == 42 and sample.value == 45.0


def test_wddm_memory_sums_adapters_per_process():
    instances = [("pid_7_luid_0x0_0x1_phys_0", float(2 << 30)), ("pid_7_luid_0x0_0x2_phys_0", float(1 << 30))]
    (sample,) = tp._wddm_vram(instances)
    assert sample.pid == 7 and sample.value == 3 << 30


def test_compute_apps_parse_drops_unreported_rows():
    stdout = "4242, /usr/bin/llama-server, 7168\n4343, python3, [N/A]\n"
    samples = tp._parse_compute_apps(stdout)
    assert [(s.pid, s.value) for s in samples] == [(4242, 7168 << 20)]


def test_pmon_parse_reads_columns_by_header():
    stdout = ("# gpu         pid   type     sm    mem    enc    dec    jpg    ofa    command\n"
              "# Idx           #    C/G      %      %      %      %      %      %    name\n"
              "    0       4242     C     87     40      -      -      -      -    llama-server\n"
              "    0       4343     G      -      -      -      -      -      -    Xorg\n")
    samples = {s.pid: s.value for s in tp._parse_pmon(stdout)}
    assert samples == {4242: 87.0, 4343: 0.0}


def test_ram_reader_sees_this_process():
    groups = tp.top_processes(Metric.RAM, limit=10_000)
    assert groups["unit"] == "bytes"
    assert any(row["value"] > 0 for row in groups["processes"])
    own = os.getpid()
    assert any(s.pid == own for s in tp._ram())


@pytest.mark.platforms("windows")
def test_windows_counters_answer_without_nvidia_smi():
    # Both PDH counter sets exist on every WDDM 2.x host, GPU or not; a missing set would be None.
    assert tp._pdh_instances(r"\GPU Process Memory(*)\Dedicated Usage", rate=False) is not None
    assert tp._pdh_instances(r"\GPU Engine(*)\Utilization Percentage", rate=True) is not None
