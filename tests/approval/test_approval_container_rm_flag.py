"""``docker run --rm`` is not an ``rm`` command (#132313); a real ``rm`` beside it still asks."""

import pytest

from approval.detection.patterns import detect_dangerous_command


@pytest.mark.parametrize("command", [
    "docker run --rm --network=none alpine:3.20 true",
    "docker run --rm -v /srv/app:/x alpine:3.20 ls -r",
    "podman run -it --rm -v /srv/app:/x alpine:3.20",
    "docker compose run --rm web pytest -r a",
    "docker run --rm --mount type=bind,source=/srv/app,target=/etc/app,readonly alpine ls -r /",
    "docker run --rm --network=none --security-opt no-new-privileges -v /home/me/etc:/etc/x alpine",
    "printf '%s\\n' a b | xargs -I{} docker run --rm {} true",
])
def test_the_rm_flag_of_a_container_does_not_ask(command):
    assert detect_dangerous_command(command) == (False, None, None)


@pytest.mark.parametrize("command", [
    "docker run --rm alpine rm -rf /data",
    "docker run --rm alpine true && rm -r build",
    "docker run --rm alpine sh -c 'rm build -rf'",
    "ls | xargs docker run --rm alpine rm",
    "docker run --rm -v /:/host alpine chroot /host",
    "docker run --rm -v /var/run/docker.sock:/var/run/docker.sock alpine",
    "docker run --privileged --rm --network=none alpine",
    "docker run --rm -v '/':/host alpine",
    "docker run --rm -v /./:/host alpine",
    "docker run --rm --mount type=bind,target=/x,source=/etc alpine ls -r",
    "docker run --rm -v /etc/ssh:/x alpine",
    "docker run --rm -v /run:/run alpine",
    "podman run --rm -v /srv/podman.sock:/s alpine",
    "docker run --rm --device /dev/sda alpine",
    "docker run --rm --volumes-from db alpine",
    "docker run --rm --userns=host alpine",
])
def test_deletes_and_containers_with_host_access_still_ask(command):
    assert detect_dangerous_command(command)[0]
