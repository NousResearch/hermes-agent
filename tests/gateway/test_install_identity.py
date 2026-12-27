"""Boot identity detects a replaced executable or package file."""

from gateway.install_identity import identity_replaced, install_identity


def test_current_install_identity_matches_itself():
    stamp = install_identity()
    assert stamp["executable"]["path"]
    assert identity_replaced(stamp) is False


def test_changed_mtime_is_a_replaced_install():
    stamp = install_identity()
    stamp["executable"] = {**stamp["executable"], "mtime_ns": str(int(stamp["executable"]["mtime_ns"]) + 1)}
    assert identity_replaced(stamp) is True


def test_missing_recorded_path_is_a_replaced_install():
    assert identity_replaced({"executable": {"path": "/no/such/hermes-python", "ino": 1}}) is True


def test_absent_identity_is_not_treated_as_replaced():
    assert identity_replaced(None) is False
    assert identity_replaced({}) is False
