import ctypes

import pytest

from hermes_cli.execution_isolation.windows.native import (
    CREATE_SUSPENDED,
    CREATE_UNICODE_ENVIRONMENT,
    EXTENDED_STARTUPINFO_PRESENT,
    PROCESS_INFORMATION,
    STARTUPINFO,
    STARTUPINFOEX,
    build_command_line,
    build_environment_block,
)


def test_startupinfo_structure_contains_expected_fields():
    names = [name for name, _ in STARTUPINFO._fields_]

    assert "cb" in names
    assert "dwFlags" in names
    assert "hStdInput" in names
    assert "hStdOutput" in names
    assert "hStdError" in names


def test_startupinfoex_contains_attribute_list():
    names = [name for name, _ in STARTUPINFOEX._fields_]

    assert names == ["StartupInfo", "lpAttributeList"]


def test_process_information_contains_process_and_thread_handles():
    names = [name for name, _ in PROCESS_INFORMATION._fields_]

    assert names == [
        "hProcess",
        "hThread",
        "dwProcessId",
        "dwThreadId",
    ]


def test_native_creation_flags():
    assert CREATE_SUSPENDED == 0x00000004
    assert CREATE_UNICODE_ENVIRONMENT == 0x00000400
    assert EXTENDED_STARTUPINFO_PRESENT == 0x00080000


def test_build_command_line_returns_writable_buffer():
    buffer = build_command_line(
        ("C:\\Python314\\python.exe", "-c", "print('hello world')"),
    )

    assert isinstance(buffer, ctypes.Array)
    assert "hello world" in buffer.value


def test_build_command_line_handles_spaces_and_quotes():
    buffer = build_command_line(
        ("python.exe", "-c", "print('hello world')"),
    )

    assert isinstance(buffer.value, str)
    assert len(buffer.value) > 0


def test_build_command_line_rejects_invalid_arguments():
    with pytest.raises(ValueError):
        build_command_line(())

    with pytest.raises(ValueError):
        build_command_line(("python.exe", "bad\x00argument"))


def test_environment_block_is_sorted_and_double_null_terminated():
    block = build_environment_block(
        {
            "ZEBRA": "last",
            "PATH": "C:\\Python314",
            "APP_MODE": "isolated",
        }
    )

    value = block[:]

    assert value.endswith("\x00\x00")
    assert value.index("APP_MODE=") < value.index("PATH=")
    assert value.index("PATH=") < value.index("ZEBRA=")


def test_empty_environment_block():
    block = build_environment_block({})

    assert block[:].startswith("\x00\x00")


def test_environment_rejects_duplicate_case_insensitive_keys():
    with pytest.raises(ValueError):
        build_environment_block(
            {
                "PATH": "one",
                "Path": "two",
            }
        )


@pytest.mark.parametrize(
    "environment",
    [
        {"": "value"},
        {"BAD=NAME": "value"},
        {"BAD\x00NAME": "value"},
        {"VALID": "bad\x00value"},
    ],
)
def test_environment_rejects_invalid_entries(environment):
    with pytest.raises(ValueError):
        build_environment_block(environment)


def test_environment_rejects_non_string_values():
    with pytest.raises(TypeError):
        build_environment_block({"VALID": 123})
