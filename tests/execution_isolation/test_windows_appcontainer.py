import ctypes

import pytest

from hermes_cli.execution_isolation.windows.appcontainer import (
    AppContainerProfile,
    HRESULT_ALREADY_EXISTS,
)


class FakeFunction:
    def __init__(self, callback):
        self.callback = callback
        self.argtypes = None
        self.restype = None

    def __call__(self, *args):
        return self.callback(*args)


class FakeUserEnv:
    def __init__(
        self,
        *,
        create_result=0,
        derive_result=0,
        delete_result=0,
    ):
        self.create_result = create_result
        self.derive_result = derive_result
        self.delete_result = delete_result

        self.free_calls = []
        self.delete_calls = []
        self.create_calls = []
        self.derive_calls = []

        self.CreateAppContainerProfile = FakeFunction(self.create)
        self.DeriveAppContainerSidFromAppContainerName = FakeFunction(
            self.derive
        )
        self.FreeSid = FakeFunction(self.free)
        self.DeleteAppContainerProfile = FakeFunction(self.delete)

    @staticmethod
    def set_pointer(pointer, value):
        ctypes.cast(
            pointer,
            ctypes.POINTER(ctypes.c_void_p),
        ).contents.value = value

    def create(self, name, display, description, capabilities, count, output):
        self.create_calls.append(name)

        if self.create_result == 0:
            self.set_pointer(output, 12345)

        return self.create_result

    def derive(self, name, output):
        self.derive_calls.append(name)

        if self.derive_result == 0:
            self.set_pointer(output, 67890)

        return self.derive_result

    def free(self, sid):
        self.free_calls.append(sid)
        return None

    def delete(self, name):
        self.delete_calls.append(name)
        return self.delete_result


def test_creates_new_profile():
    api = FakeUserEnv()

    profile = AppContainerProfile("Hermes-Test", api=api)

    assert profile.sid == 12345
    assert profile.created_by_instance is True
    assert profile.profile_exists is True


def test_existing_profile_derives_sid():
    api = FakeUserEnv(create_result=HRESULT_ALREADY_EXISTS)

    profile = AppContainerProfile("Hermes-Test", api=api)

    assert profile.sid == 67890
    assert profile.created_by_instance is False
    assert api.derive_calls == ["Hermes-Test"]


def test_creation_failure():
    api = FakeUserEnv(create_result=0x80070005)

    with pytest.raises(OSError):
        AppContainerProfile("Hermes-Test", api=api)


def test_derive_failure():
    api = FakeUserEnv(
        create_result=HRESULT_ALREADY_EXISTS,
        derive_result=0x80070005,
    )

    with pytest.raises(OSError):
        AppContainerProfile("Hermes-Test", api=api)


def test_close_releases_sid_once():
    api = FakeUserEnv()
    profile = AppContainerProfile("Hermes-Test", api=api)

    profile.close()
    profile.close()

    assert api.free_calls == [12345]

    with pytest.raises(RuntimeError):
        _ = profile.sid


def test_close_does_not_delete_profile():
    api = FakeUserEnv()
    profile = AppContainerProfile("Hermes-Test", api=api)

    profile.close()

    assert api.delete_calls == []
    assert profile.profile_exists is True


def test_delete_profile_releases_sid_and_deletes_owned_profile():
    api = FakeUserEnv()
    profile = AppContainerProfile("Hermes-Test", api=api)

    assert profile.delete_profile() is True

    assert api.free_calls == [12345]
    assert api.delete_calls == ["Hermes-Test"]
    assert profile.profile_exists is False
    assert profile.created_by_instance is False


def test_existing_profile_is_never_deleted():
    api = FakeUserEnv(create_result=HRESULT_ALREADY_EXISTS)
    profile = AppContainerProfile("Hermes-Test", api=api)

    assert profile.delete_profile() is False

    assert api.free_calls == [67890]
    assert api.delete_calls == []


def test_delete_failure_can_be_retried():
    api = FakeUserEnv(delete_result=0x80070005)
    profile = AppContainerProfile("Hermes-Test", api=api)

    with pytest.raises(OSError):
        profile.delete_profile()

    assert profile.profile_exists is True

    api.delete_result = 0

    assert profile.delete_profile() is True
    assert api.delete_calls == ["Hermes-Test", "Hermes-Test"]


@pytest.mark.parametrize(
    "name",
    [
        "",
        "x" * 65,
        "invalid/name",
        "invalid:name",
    ],
)
def test_invalid_profile_names(name):
    with pytest.raises(ValueError):
        AppContainerProfile(name, api=FakeUserEnv())
