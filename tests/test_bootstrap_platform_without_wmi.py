"""``platform`` on Windows gives the same answers without WMI (#177122)."""
import collections
import platform
import sys

import pytest

import hermes_bootstrap

Windows = collections.namedtuple(
    "Windows", "major minor build platform_version product_type service_pack_major service_pack_minor")


@pytest.mark.parametrize("running, kernel32, registry, version", [
    ((10, 0, 26100), (10, 0, 26100), "26100", "10.0.26100"),
    ((10, 0, 19045), (10, 0, 19041), "19045", "10.0.19045"),  # a feature update leaves kernel32.dll behind
    ((6, 2, 9200), (10, 0, 19041), "19045", "10.0.19045"),  # a program without a manifest sees Windows 8
    ((6, 2, 9200), (10, 0, 22621), "22631", "10.0.22631"),
    ((10, 0, 19045), (10, 0, 19041), None, "10.0.19045"),
    ((6, 1, 7601), None, None, "6.1.7601")])
def test_the_installed_build_is_named_whichever_source_is_behind(running, kernel32, registry, version):
    values = {} if registry is None else {
        "CurrentMajorVersionNumber": 10, "CurrentMinorVersionNumber": 0, "CurrentBuildNumber": registry}
    answers = hermes_bootstrap._os_answers(Windows(*running, kernel32, 3, 0, 0), values)

    assert answers == {"Version": version, "ProductType": "3", "BuildType": "Multiprocessor Free",
                       "ServicePackMajorVersion": "0", "ServicePackMinorVersion": "0"}


@pytest.mark.skipif(sys.version_info < (3, 12), reason="platform asks WMI from Python 3.12")
@pytest.mark.platforms("windows")
def test_this_windows_reads_the_same_with_and_without_wmi():
    import _wmi

    def ask(table, *keys):
        rows = _wmi.exec_query(f"SELECT {','.join(keys)} FROM {table}").split("\0")
        return tuple(dict(row.partition("=")[::2] for row in rows)[key] for key in keys)

    os_keys = ("Version", "ProductType", "BuildType", "ServicePackMajorVersion", "ServicePackMinorVersion")
    # Through ``platform``'s own hook: the bootstrap has replaced it in this process.
    assert tuple(platform._wmi_query("OS", *os_keys)) == ask("Win32_OperatingSystem", *os_keys)
    assert tuple(platform._wmi_query("CPU", "Architecture")) == ask("Win32_Processor", "Architecture")
    with pytest.raises(OSError):  # not answered here: ``platform`` falls back by itself, WMI is not asked
        platform._wmi_query("CPU", "Manufacturer", "Caption")
