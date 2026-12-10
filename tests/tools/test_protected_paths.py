from tools import protected_paths


def test_is_protected_path_matches_system_locations():
    assert protected_paths.is_protected_path("C:\\Windows\\System32\\drivers")
    assert protected_paths.is_protected_path("c:\\windows\\system32")
    assert not protected_paths.is_protected_path("C:\\Users\\Asus\\Windows")
    assert protected_paths.is_protected_path("/etc/passwd")
    assert not protected_paths.is_protected_path("/home/u/etc/x")
    assert not protected_paths.is_protected_path("C:\\Windows\\..\\Users\\Asus")
    assert protected_paths.is_protected_path("/boot/efi")
    assert not protected_paths.is_protected_path("etc/x")
    assert protected_paths.is_protected_path("C:\\Program Files\\app\\x")
    assert protected_paths.is_protected_path("/System/Library")


def test_is_protected_path_leaves_application_data_alone():
    """A bare /var (or /var/data) is application data, not an OS-owned tree:
    blocking it would refuse ordinary work the human gate already covers."""
    assert not protected_paths.is_protected_path("/var/data")
    assert not protected_paths.is_protected_path("/var/www")
    assert not protected_paths.is_protected_path("/var/lib/postgresql")
    assert protected_paths.is_protected_path("/var/log")
    assert protected_paths.is_protected_path("/var/lib/docker")


def test_find_protected_in_command_flags_destructive_uses():
    assert len(protected_paths.find_protected_in_command("rm -rf C:\\Windows\\System32")) == 1
    assert protected_paths.find_protected_in_command("dir C:\\Windows") == []
    assert protected_paths.find_protected_in_command("del /s /q C:\\EFI")
    assert protected_paths.find_protected_in_command("cat /etc/hostname") == []
    assert protected_paths.find_protected_in_command("echo x > C:\\pagefile.sys")
    assert protected_paths.find_protected_in_command("ls ~") == []
    assert protected_paths.find_protected_in_command("rm -rf /home/user/project") == []


def test_find_protected_in_code_flags_write_targets():
    assert protected_paths.find_protected_in_code("open('C:/Windows/win.ini','w')")
    assert protected_paths.find_protected_in_code("import shutil; shutil.rmtree('/etc/x')")
    assert protected_paths.find_protected_in_code("print(open('/etc/hostname').read())") == []
    assert protected_paths.find_protected_in_code("Path('/boot/x').write_text('y')")


def test_load_protected_config_replaces_patterns_from_config():
    enabled, patterns = protected_paths.load_protected_config(
        {"protected_paths": ["^/home/secret"]}
    )
    assert enabled is True
    assert protected_paths.is_protected_path("/home/secret/a", patterns)
    assert not protected_paths.is_protected_path("/etc/passwd", patterns)


def test_load_protected_config_honors_disabled_flag():
    enabled, _ = protected_paths.load_protected_config({"protected_paths_enabled": False})
    assert enabled is False


def test_load_protected_config_env_off_disables(monkeypatch):
    monkeypatch.setenv("HERMES_PROTECTED_PATHS", "off")
    enabled, _ = protected_paths.load_protected_config(None)
    assert enabled is False


def test_load_protected_config_env_list_replaces_defaults(monkeypatch):
    monkeypatch.setenv("HERMES_PROTECTED_PATHS", "^/home/secret")
    enabled, patterns = protected_paths.load_protected_config(None)
    assert enabled is True
    assert protected_paths.is_protected_path("/home/secret/a", patterns)
    assert not protected_paths.is_protected_path("/etc/passwd", patterns)


def test_load_protected_config_skips_broken_regex_keeps_defaults(monkeypatch):
    monkeypatch.setenv("HERMES_PROTECTED_PATHS", "^/home/secret,[unterminated")
    enabled, patterns = protected_paths.load_protected_config(None)
    assert enabled is True
    assert "[unterminated" not in patterns
    assert protected_paths.is_protected_path("/home/secret/a", patterns)
    assert protected_paths.is_protected_path("/etc/passwd", patterns)


def test_block_message_names_hit_and_override():
    message = protected_paths.block_message(["C:\\Windows\\System32"])
    assert "C:\\Windows\\System32" in message
    assert "protected_paths_enabled: false" in message
    assert "HERMES_PROTECTED_PATHS=off" in message
