# shellcheck shell=sh
# Installed as /etc/profile.d/hermes.sh. Debian's /etc/profile resets PATH for
# every login shell (`bash -l`, `docker exec <c> bash -l`, ssh, the terminal
# tool's background `bash -lic`), dropping the image's ENV PATH dirs, so bare
# `hermes` exits 127 there. Put them back in the ENV PATH order; dirs a login
# PATH already lists keep their position.
__hermes_dirs="/opt/hermes/.venv/bin /opt/hermes/bin"
# The hermes user's ~/.local/bin (profile wrappers, pip --user, uv tool) lives on
# the hermes-writable data volume: only non-root shells get it, after the venv bin.
[ "$(/usr/bin/id -u)" = 0 ] || __hermes_dirs="/opt/data/.local/bin $__hermes_dirs"
for __hermes_p in $__hermes_dirs; do
    case ":$PATH:" in
        *":$__hermes_p:"*) ;;
        *) PATH="$__hermes_p:$PATH" ;;
    esac
done
unset __hermes_p __hermes_dirs
export PATH
