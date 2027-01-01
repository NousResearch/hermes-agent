#!/bin/sh
# s6-overlay stage2 hook — runs as root after the supervision tree is
# up but before user services start. Handles UID/GID remap, volume
# chown, config seeding, and skills sync.
#
# Per-service privilege drop happens inside each service's `run` script
# (and in main-wrapper.sh) via s6-setuidgid, not here.
#
# Wired into the image as /etc/cont-init.d/01-hermes-setup by the
# Dockerfile. The shim at docker/entrypoint.sh forwards to this script
# so external references to docker/entrypoint.sh still work.
#
# NB: cont-init.d scripts run with no arguments — the user's CMD args
# are NOT visible here. That's fine: we use Architecture B (s6-overlay
# main-program model), so main-wrapper.sh runs the CMD with full
# stdin/stdout/stderr access and handles arg parsing there.

set -eu

# This hook runs as root: resolve its own commands from system directories
# only, never from the inherited PATH. Commands run as hermes get the inherited
# PATH back, with the hermes user's ~/.local/bin right after the venv bin, and resolve
# their command name after the drop.
hermes_path=":${PATH:-/opt/hermes/bin:/opt/hermes/.venv/bin:/usr/local/bin:/usr/bin:/bin}:"
case "$hermes_path" in
    *:/opt/data/.local/bin:*) ;;
    *:/opt/hermes/.venv/bin:*)
        hermes_path="${hermes_path%%:/opt/hermes/.venv/bin:*}:/opt/hermes/.venv/bin:/opt/data/.local/bin:${hermes_path#*:/opt/hermes/.venv/bin:}" ;;
    *) hermes_path=":/opt/data/.local/bin$hermes_path" ;;
esac
hermes_path="${hermes_path#:}"
hermes_path="${hermes_path%:}"
PATH=/command:/usr/sbin:/usr/bin:/sbin:/bin
export PATH

HERMES_HOME="${HERMES_HOME:-/opt/data}"
INSTALL_DIR="/opt/hermes"

# Run "$@" as hermes: the drop tool by absolute path, the command looked up after the drop
# and run by /bin/sh as given (env alone would read a leading word containing "=" as a variable).
drop_to_hermes() { /command/s6-setuidgid hermes /usr/bin/env PATH="$hermes_path" /bin/sh -c 'exec "$@"' sh "$@"; }
# drop_to_hermes, but skip the drop when already non-root.
as_hermes() { [ "$(/usr/bin/id -u)" = 0 ] || { (PATH="$hermes_path"; exec "$@"); return; }; drop_to_hermes "$@"; }

# --- Reject the unsupported `docker run --user <uid>:<gid>` start ---
# Detect the case where the container was launched with `--user` pinned to an
# arbitrary host UID (the classic `--user $(id -u):$(id -g)` invocation people
# used in the tini era to make container-written files match their host user).
#
# Under s6-overlay this no longer works: the bootstrap (UID remap, data-volume
# ownership, config seeding) requires root, and it is skipped when the container
# starts non-root. The baked install tree under /opt/hermes is intentionally
# root-owned and non-writable; mutable runtime state must live under
# $HERMES_HOME. An arbitrary `--user` UID therefore cannot repair or populate
# the data volume, and startup fails with EACCES. See #34837 for the
# supervision-tree side of this.
#
# The supported way to match host-side ownership is to start as root (the image
# default) and pass HERMES_UID/HERMES_GID — or the PUID/PGID aliases — which the
# remap block below consumes via usermod/groupmod + targeted chown. That gives
# the exact same outcome (files owned by your host UID) without breaking s6.
#
# preinit runs setuid-root (euid=0) but cont-init.d hooks run with the real UID
# the container was started as, so `id -u` here is the host UID (e.g. 1000), and
# `id -u hermes` is the unremapped build UID (10000) because no root-only remap
# could run. root starts (id -u = 0) and the normal supervised drop to the
# hermes UID are both unaffected.
cur_uid="$(/usr/bin/id -u)"
if [ "$cur_uid" != 0 ] && [ "$cur_uid" != "$(/usr/bin/id -u hermes)" ]; then
    cat >&2 <<EOF
[stage2] ERROR: container started with --user $cur_uid (an arbitrary, non-hermes UID).

This is not supported under the s6-overlay image. The container bootstrap
(UID remap, data-volume ownership, config seeding) needs to start as root,
and the baked /opt/hermes install tree is intentionally root-owned and
non-writable, so a pinned --user UID cannot repair startup state — startup
will fail.

To make container-written files match your HOST user, DON'T use --user.
Start the container as root (the default) and pass your host UID/GID instead:

    docker run -e HERMES_UID=\$(id -u) -e HERMES_GID=\$(id -g) ...

NAS users (Synology / unRAID / UGOS) can use the PUID/PGID aliases:

    docker run -e PUID=\$(id -u) -e PGID=\$(id -g) ...

The image remaps the hermes user to that UID/GID at boot and chowns the data
volume accordingly, so files land owned by your host user — the same outcome
--user was being used for, without breaking the supervision tree.
EOF
    exit 1
fi

# --- Bootstrap HERMES_HOME as root ---
# Create the directory (and any missing parents) while we still have root
# privileges so the chown checks below see real metadata and the later
# `s6-setuidgid hermes mkdir -p` block doesn't EACCES on root-owned
# ancestors. Without this, custom HERMES_HOME paths whose parents only
# root can create (e.g. `HERMES_HOME=/home/hermes/.hermes` in a Compose
# file, or any path under a fresh / not pre-populated by the image)
# fail on first boot with `mkdir: cannot create directory '/...': Permission
# denied` and the cont-init hook exits non-zero. Idempotent — `mkdir -p`
# is a no-op if the dir already exists. (#18482, salvages #18488)
mkdir -p "$HERMES_HOME"

# Numeric UID/GID validation: must be digits only, non-root, 1-65534.
# NAS hosts such as Unraid commonly use low non-root IDs (99:100).
validate_uid_gid() {
    case "$1" in
        ''|*[!0-9]*) return 1 ;;
        *) [ "$1" -ge 1 ] && [ "$1" -le 65534 ] ;;
    esac
}

# --- UID/GID remap ---
# Accept PUID/PGID as aliases for HERMES_UID/HERMES_GID.  NAS users (UGOS,
# Synology, unRAID) expect the LinuxServer.io PUID/PGID convention and
# bind-mount /opt/data from a host directory owned by their own UID; without
# this alias those vars are silently ignored and the s6-setuidgid drop to
# UID 10000 leaves the runtime unable to read the volume.  HERMES_UID/
# HERMES_GID still win when both are set.  See #15290, salvages #25872.
HERMES_UID="${HERMES_UID:-${PUID:-}}"
HERMES_GID="${HERMES_GID:-${PGID:-}}"

# Remap the hermes UID without letting usermod walk the data volume. `usermod -u`
# re-owns every file under the user's passwd home, and that home is /opt/data:
# a big volume costs a full walk on EVERY boot with a non-default PUID (the
# image's passwd always starts at its build UID), ~35 min on a TrueNAS ixVolume,
# and a FUSE mount inside it can hang the walk forever (#77072, #35025). Point the
# passwd home at an empty private dir for the UID change instead; the build UID's
# files are re-owned by reown_build_uid_files below.
remap_hermes_uid() {
    new_uid="$1"
    original_home=$(getent passwd hermes | cut -d: -f6)
    [ -n "$original_home" ] || original_home="${HERMES_HOME:-/opt/data}"
    # Private, unpredictable scratch. Do not fall back to a fixed
    # /tmp/hermes-uid-remap path — that name can already be a symlink
    # into $HERMES_HOME / FUSE mounts (#77072).
    staging=$(mktemp -d /tmp/hermes-uid-remap.XXXXXX) || {
        echo "[stage2] ERROR: failed to create private UID-remap staging directory" >&2
        return 1
    }
    chmod 700 "$staging"
    usermod -d "$staging" hermes
    usermod_rc=0
    usermod -u "$new_uid" hermes || usermod_rc=$?
    # Always restore home even if the UID change failed mid-flight.
    usermod -d "$original_home" hermes
    rm -rf "$staging"
    return "$usermod_rc"
}

# Re-own the files the image's build UID left in the passwd home to the UID hermes
# runs as, on every boot, until a walk to that UID has completed — whether this
# boot remapped hermes or an earlier boot of the same container did (`docker
# restart` keeps the remapped /etc/passwd, so the remap step above is skipped).
#
# The volume records the completed walk explicitly: UID_REMAP_MARKER in the home
# holds the UID its files were last re-owned to, written only after the walk
# finished. No other evidence counts. The home's own owner proves nothing (a
# host-owned root can already be the new UID with restored build-UID files below
# it, and a walk stopped part-way leaves the same picture). A boot under the build
# UID drops the record, since what it writes was never re-owned. Only a regular
# file is read: anything else at that path (a planted FIFO would block the read
# and the boot forever) is removed and the walk runs.
UID_REMAP_MARKER=".hermes-uid-remap"
BUILD_UID=$(cat /etc/hermes/build-uid 2>/dev/null) || BUILD_UID=""
validate_uid_gid "$BUILD_UID" || BUILD_UID=$(/usr/bin/id -u hermes)  # read before any remap below

reown_build_uid_files() {
    home=$(getent passwd hermes | cut -d: -f6)
    uid=$(/usr/bin/id -u hermes)
    [ -n "$home" ] && [ -d "$home" ] && [ ! -L "$home" ] || return 0
    marker="$home/$UID_REMAP_MARKER"
    recorded=""
    if [ ! -L "$marker" ] && [ -f "$marker" ]; then
        recorded=$(head -c 16 "$marker" 2>/dev/null | tr -d '[:space:]') || recorded=""
    fi
    if [ "$uid" = "$BUILD_UID" ] || [ "$recorded" != "$uid" ]; then
        if [ -e "$marker" ] || [ -L "$marker" ]; then
            rm -f "$marker" 2>/dev/null || true
        fi
    fi
    [ "$uid" != "$BUILD_UID" ] && [ "$recorded" != "$uid" ] || return 0
    echo "[stage2] Re-owning $home files from UID $BUILD_UID to $uid (no completed re-own to this UID recorded)"
    if ! find "$home" -xdev -user "$BUILD_UID" -exec chown -h "$uid" {} + 2>/dev/null; then
        echo "[stage2] Warning: re-owning files under $home failed (rootless container?) — continuing"
        return 0
    fi
    # noclobber: anything planted at the path since the rm is refused, never followed.
    if (set -C && printf '%s\n' "$uid" > "$marker") 2>/dev/null; then
        chown -h "$uid" "$marker" 2>/dev/null || true
    else
        echo "[stage2] Warning: could not record the re-own in $marker — the next boot walks again"
    fi
}

if [ -n "${HERMES_UID:-}" ] && validate_uid_gid "$HERMES_UID" && [ "$HERMES_UID" != "$(/usr/bin/id -u hermes)" ]; then
    echo "[stage2] Changing hermes UID to $HERMES_UID"
    remap_hermes_uid "$HERMES_UID"
fi
reown_build_uid_files
if [ -n "${HERMES_GID:-}" ] && validate_uid_gid "$HERMES_GID" && [ "$HERMES_GID" != "$(/usr/bin/id -g hermes)" ]; then
    echo "[stage2] Changing hermes GID to $HERMES_GID"
    # -o allows non-unique GID (e.g. macOS GID 20 "staff" may already
    # exist as "dialout" in the Debian-based container image).
    groupmod -o -g "$HERMES_GID" hermes 2>/dev/null || true
fi

# --- Docker socket group membership (docker-in-docker / DooD) ---
# When the user bind-mounts the host Docker daemon socket
# (`-v /var/run/docker.sock:/var/run/docker.sock`) to use the `docker`
# terminal backend from inside the container, the socket is owned by the
# host's `docker` group (or root). The supervised hermes user (UID 10000)
# is not a member of any group that matches the socket's GID, so every
# `docker` invocation EACCES'es and `check_terminal_requirements()` fails.
# See #16703.
#
# Granting the supp group via `docker run --group-add <gid>` alone is
# NOT sufficient with our s6-setuidgid privilege drop: s6-setuidgid (and
# gosu, the older shim) calls initgroups() for the target user, which
# rebuilds the supplementary group list from /etc/group. Without an
# /etc/group entry whose GID matches the socket, the kernel-granted
# supp group is silently wiped between PID 1 and the dropped process.
# Confirmed empirically: `--group-add 998` alone leaves the dropped
# hermes process with `Groups: 10000` (998 gone); after this hook adds
# the entry, the dropped process has `Groups: 998 10000` as expected.
#
# Fix: detect the socket's GID at boot and ensure /etc/group has a
# matching entry that includes hermes. Idempotent across container
# restarts. Skipped silently when no socket is bind-mounted.
#
# Handles the awkward corner cases:
#   - socket owned by GID 0 (root) — some Podman setups; usermod -aG root
#   - socket GID already used by a known container group (e.g. tty=5):
#     reuse that group's name rather than creating a duplicate
#   - hermes is already a member of the right group (idempotent restart)
#   - chown/groupadd failures under rootless containers — non-fatal
for sock in /var/run/docker.sock /run/docker.sock; do
    [ -S "$sock" ] || continue
    sock_gid=$(stat -c '%g' "$sock" 2>/dev/null) || continue
    [ -n "$sock_gid" ] || continue
    # Already a member? Nothing to do.
    if /usr/bin/id -G hermes 2>/dev/null | tr ' ' '\n' | grep -qx "$sock_gid"; then
        echo "[stage2] hermes already in group $sock_gid for $sock"
        break
    fi
    # Resolve or create a group name for this GID.
    sock_group=$(getent group "$sock_gid" 2>/dev/null | cut -d: -f1)
    if [ -z "$sock_group" ]; then
        sock_group="hostdocker"
        if ! groupadd -g "$sock_gid" "$sock_group" 2>/dev/null; then
            echo "[stage2] Warning: groupadd -g $sock_gid $sock_group failed; skipping docker socket group setup"
            break
        fi
        echo "[stage2] Created group $sock_group (GID $sock_gid) for Docker socket"
    fi
    if usermod -aG "$sock_group" hermes 2>/dev/null; then
        echo "[stage2] Added hermes to group $sock_group (GID $sock_gid) for $sock"
    else
        echo "[stage2] Warning: usermod -aG $sock_group hermes failed; docker backend may fail with EACCES"
    fi
    break
done

# --- Fix ownership of data volume ---
# When HERMES_UID is remapped or the top-level $HERMES_HOME isn't owned by
# the runtime hermes UID, restore ownership to hermes — but ONLY for the
# directories hermes actually writes to. The full $HERMES_HOME may be a
# host-mounted bind containing unrelated user files; `chown -R` would
# silently destroy host ownership of those (see issue #19788).
#
# The canonical list of hermes-owned subdirs is the same one the s6-setuidgid
# mkdir -p block below seeds. Keep them in sync if the seed list changes.
actual_hermes_uid=$(/usr/bin/id -u hermes)

path_has_symlink_component() {
    path="$1"
    root="${2:-$HERMES_HOME}"
    while [ -n "$path" ] && [ "$path" != "/" ]; do
        if [ -L "$path" ]; then
            return 0
        fi
        if [ "$path" = "$root" ]; then
            break
        fi
        parent="$(dirname "$path")"
        if [ "$parent" = "$path" ]; then
            break
        fi
        path="$parent"
    done
    return 1
}

refuse_symlinked_path() {
    action="$1"
    target="$2"
    if path_has_symlink_component "$target"; then
        echo "[stage2] Warning: refusing $action through symlinked path $target — continuing"
        return 0
    fi
    return 1
}

chown_hermes_tree() {
    target="$1"
    if refuse_symlinked_path "recursive chown" "$target"; then
        return 0
    fi
    chown -R hermes:hermes "$target" 2>/dev/null || \
        echo "[stage2] Warning: chown $target failed (rootless container?) — continuing"
}

tree_has_non_hermes_owner() {
    target="$1"
    find "$target" \( ! -user hermes -o ! -group hermes \) -print -quit 2>/dev/null | grep -q .
}

# The part of a PM dependency tree a start has to wait for: everything except the inside of a
# package directory hermes owns, i.e. an unpacked wheel in uv's cache (archive-v*/<id>) or a
# package in an environment (site-packages/<name>). The locks, indexes and directories the
# services write are all outside those. This is NOT the whole check: repair_pm_tree_in_background
# covers the files it leaves out, so never call one without the other.
pm_tree_has_non_hermes_owner() {
    target="$1"
    find "$target" -type d -user hermes -group hermes \
        \( -path "$HERMES_HOME/cache/uv/archive-v*/*" -o -path "$HERMES_HOME/installs/*/site-packages/*" \) -prune \
        -o \( ! -user hermes -o ! -group hermes \) -print -quit 2>/dev/null | grep -q .
}

# Check every file of a PM dependency tree and re-own the ones hermes does not own, without
# holding up the start. Runs next to the uid-hermes services, so no path may be looked up again
# after its check: the tree is entered before the walk goes to the background, -execdir runs
# chown inside the directory find already holds open, and -h never follows a link swapped in.
repair_pm_tree_in_background() {
    target="$1"
    [ "$(/usr/bin/id -u)" = 0 ] || return 0
    if refuse_symlinked_path "ownership repair" "$target"; then
        return 0
    fi
    (
        cd "$target" || exit 0
        nice -n 19 ionice -t -c 3 find . \( ! -user hermes -o ! -group hermes \) \
            -execdir chown -h hermes:hermes {} + </dev/null >/dev/null 2>&1 &
    )
}

# PM trees whose every file was already checked on this start; a second full walk finds nothing new.
_pm_repaired=""

# Check every file of a PM dependency tree and re-own it now, before something deletes from it.
repair_pm_tree_now() {
    case " $_pm_repaired " in *" $1 "*) return 0 ;; esac
    _pm_repaired="$_pm_repaired $1"
    [ -d "$HERMES_HOME/$1" ] || return 0
    if tree_has_non_hermes_owner "$HERMES_HOME/$1"; then
        chown_hermes_tree "$HERMES_HOME/$1"
    fi
}

needs_chown=false
if [ "$(stat -c %u "$HERMES_HOME" 2>/dev/null)" != "$actual_hermes_uid" ]; then
    needs_chown=true
fi
if [ "$needs_chown" = true ]; then
    echo "[stage2] Fixing ownership of $HERMES_HOME (targeted) to hermes ($actual_hermes_uid)"
    # In rootless Podman the container's "root" is mapped to an
    # unprivileged host UID — chown will fail. That's fine: the volume
    # is already owned by the mapped user on the host side.
    #
    # Top-level $HERMES_HOME: chown the directory itself (not its contents)
    # so hermes can mkdir new subdirs but bind-mounted host files keep
    # their existing ownership.
    if refuse_symlinked_path "chown" "$HERMES_HOME"; then
        :
    else
        chown hermes:hermes "$HERMES_HOME" 2>/dev/null || \
            echo "[stage2] Warning: chown $HERMES_HOME failed (rootless container?) — continuing"
    fi
    # Hermes-owned subdirs: recursive chown is safe here because these are
    # created and managed exclusively by hermes (see the s6-setuidgid mkdir
    # -p block below for the canonical list).
    for sub in cron sessions logs hooks memories skills skins plans workspace home profiles pairing platforms/pairing; do
        if [ -e "$HERMES_HOME/$sub" ] && tree_has_non_hermes_owner "$HERMES_HOME/$sub"; then
            chown_hermes_tree "$HERMES_HOME/$sub"
        fi
    done
fi

# --- Immutable install tree ---
# Do not chown runtime code or dependency trees under $INSTALL_DIR back to the
# hermes user. Hosted/container instances keep mutable state under
# $HERMES_HOME (/opt/data) and run with PYTHONDONTWRITEBYTECODE. Keeping
# /opt/hermes root-owned and non-writable prevents an agent session from
# self-modifying the installed source, venv, TUI bundle, or node_modules and
# bricking the gateway. On-demand dependency installs go to PM generations
# under $HERMES_HOME/installs, never into this tree.

# Trees the uid-hermes runtime must write that a root-run Hermes command leaves root-owned
# (`docker exec` with HERMES_DOCKER_EXEC_AS_ROOT=1, `docker run --entrypoint` naming the venv
# binary). Healed on every boot, not only when $HERMES_HOME itself is mis-owned (needs_chown
# above), so a restart self-heals:
#   profiles           the hermes-run reconciler (02-reconcile-profiles) walks it
#   cron               the scheduler reads and rewrites jobs.json
#   installs           a root-created locks/install.lock stops every supervised service, which
#                      tears the container down into a restart loop (#159960)
#   cache/uv           PM's shared uv cache, written by the same root-run builds; left root-owned,
#                      every later uid-hermes uv build fails "Could not acquire lock"
#   platforms/pairing  0600 root-owned approvals leave approved users unauthorized (#10270)
#   pairing            the legacy pairing location
# A correctly owned tree costs one read-only walk; rootless containers warn and continue. The two
# PM trees reach hundreds of thousands of files, and waiting for a full walk of them held a TrueNAS
# container on hard drives here for 58 minutes on every start. Only their start-critical part is
# checked here; the last step of this script checks every file of both in the background.
for sub in profiles cron platforms/pairing pairing; do
    if [ -d "$HERMES_HOME/$sub" ] && tree_has_non_hermes_owner "$HERMES_HOME/$sub"; then
        chown_hermes_tree "$HERMES_HOME/$sub"
    fi
done
for sub in installs cache/uv; do
    [ -d "$HERMES_HOME/$sub" ] || continue
    if pm_tree_has_non_hermes_owner "$HERMES_HOME/$sub"; then
        chown_hermes_tree "$HERMES_HOME/$sub"
        _pm_repaired="$_pm_repaired $sub"
    fi
done

# Always ensure logs/gateways is hermes-owned (#45258). Formerly healed by
# restartable gateway log/run chown — removed due to symlink TOCTOU
# (CWE-59/367). The targeted data-volume chown above only runs when the
# top-level $HERMES_HOME is mis-owned, so a warm volume with hermes-owned
# HERMES_HOME but root-owned logs/gateways would otherwise leave
# s6-setuidgid hermes mkdir failing with Permission denied. Non-recursive:
# profile leaf dirs are each created/owned by their own log/run as hermes.
if [ -d "$HERMES_HOME/logs/gateways" ]; then
    if refuse_symlinked_path "chown" "$HERMES_HOME/logs/gateways"; then
        :
    else
        chown hermes:hermes "$HERMES_HOME/logs/gateways" 2>/dev/null || true
    fi
fi

# Reset ownership of hermes-owned top-level state files on every boot.
# The targeted data-volume chown above only covers hermes-owned
# *subdirectories*; loose state files living directly under $HERMES_HOME
# are missed. When those files are created or rewritten by
# `docker exec <container> hermes …` (root unless `-u` is passed) they
# land root-owned, and the unprivileged hermes runtime then hits
# PermissionError on next startup (e.g. gateway.lock / state.db /
# auth.json), producing a gateway restart loop.
#
# We use an explicit allowlist rather than a blanket `find -user root`
# sweep so host-owned files in a bind-mounted $HERMES_HOME are never
# touched — same targeted-ownership contract as the subdir chown above
# (issue #19788, PR #19795). The list mirrors the top-level *file*
# entries of hermes_cli.profile_distribution.USER_OWNED_EXCLUDE plus the
# runtime lock files; keep them in sync if that set changes.
for f in \
    auth.json auth.lock .env \
    state.db state.db-shm state.db-wal \
    hermes_state.db \
    response_store.db response_store.db-shm response_store.db-wal \
    gateway.pid gateway.lock gateway_state.json processes.json \
    active_profile; do
    if [ -e "$HERMES_HOME/$f" ]; then
        if refuse_symlinked_path "chown" "$HERMES_HOME/$f"; then
            :
        else
            chown hermes:hermes "$HERMES_HOME/$f" 2>/dev/null || true
        fi
    fi
done

# --- config.yaml permissions ---
# Ensure config.yaml is readable by the hermes runtime user even if it
# was edited on the host after initial ownership setup.
if [ -f "$HERMES_HOME/config.yaml" ]; then
    if refuse_symlinked_path "chown/chmod" "$HERMES_HOME/config.yaml"; then
        :
    else
        chown hermes:hermes "$HERMES_HOME/config.yaml" 2>/dev/null || true
        chmod 640 "$HERMES_HOME/config.yaml" 2>/dev/null || true
    fi
fi

# --- Seed directory structure as hermes user ---
# Run as hermes via s6-setuidgid so dirs end up owned correctly (matters
# under rootless Podman where chown back to root would fail).
#
# Use direct `mkdir -p` invocation (no `sh -c "..."` wrapper) so the
# shell isn't a second interpreter — defends against $HERMES_HOME values
# containing shell metacharacters. PR #30136 review item O2.
as_hermes mkdir -p \
    "$HERMES_HOME/backups" \
    "$HERMES_HOME/cron" \
    "$HERMES_HOME/sessions" \
    "$HERMES_HOME/logs" \
    "$HERMES_HOME/logs/gateways" \
    "$HERMES_HOME/hooks" \
    "$HERMES_HOME/memories" \
    "$HERMES_HOME/skills" \
    "$HERMES_HOME/skins" \
    "$HERMES_HOME/plans" \
    "$HERMES_HOME/workspace" \
    "$HERMES_HOME/home" \
    "$HERMES_HOME/pairing" \
    "$HERMES_HOME/platforms/pairing"

# --- XDG_RUNTIME_DIR ---
# 0700 as dbus requires. It lives in world-writable /tmp under a predictable name
# and holds the display-allocation lock, so it is a security boundary: refuse a
# symlink or a directory someone else owns (chowning that one would hand hermes a
# directory whose creator keeps an fd into it), and chown rather than assume —
# `usermod -u` above does not chown outside the home dir, so a HERMES_UID remap
# would leave it owned by the old uid and every Xfce/dbus/lock open would EACCES.
if [ -n "${XDG_RUNTIME_DIR:-}" ]; then
    xdg_owner=""
    if [ -e "$XDG_RUNTIME_DIR" ]; then xdg_owner=$(stat -c %u "$XDG_RUNTIME_DIR" 2>/dev/null || echo unknown); fi
    if refuse_symlinked_path "create" "$XDG_RUNTIME_DIR"; then
        :
    elif [ -n "$xdg_owner" ] && [ "$xdg_owner" != "0" ] && [ "$xdg_owner" != "$actual_hermes_uid" ]; then
        echo "[stage2] Warning: $XDG_RUNTIME_DIR is owned by uid $xdg_owner (not root or hermes) — refusing to adopt it"
    else
        mkdir -p "$XDG_RUNTIME_DIR" 2>/dev/null || \
            echo "[stage2] Warning: could not create XDG_RUNTIME_DIR $XDG_RUNTIME_DIR (continuing)"
        if [ -d "$XDG_RUNTIME_DIR" ]; then
            chown hermes:hermes "$XDG_RUNTIME_DIR" 2>/dev/null || \
                echo "[stage2] Warning: could not chown XDG_RUNTIME_DIR $XDG_RUNTIME_DIR (rootless?)"
            chmod 0700 "$XDG_RUNTIME_DIR" 2>/dev/null || true
        fi
    fi
fi

# --- Install-method stamp ---
# The 'docker' stamp is baked into the immutable install tree at
# /opt/hermes/.install_method (see Dockerfile), NOT written here into
# $HERMES_HOME. detect_install_method() reads the code-scoped stamp first.
#
# Why we no longer stamp $HERMES_HOME: it is a shared DATA volume, commonly
# bind-mounted from the host (~/.hermes:/opt/data) and sometimes shared with a
# host-side Desktop/CLI install. Stamping 'docker' here clobbered that host
# install's marker, so its in-app updater read 'docker' and refused to run
# 'hermes update'. To heal homes already poisoned by older images, remove a
# stale 'docker' stamp from $HERMES_HOME if one is present (the host install's
# own installer re-creates its code-scoped stamp; a genuine container relies on
# the baked /opt/hermes stamp, so deleting the data-dir copy is safe).
if [ -f "$HERMES_HOME/.install_method" ]; then
    stamped="$(tr -d '[:space:]' < "$HERMES_HOME/.install_method" 2>/dev/null || true)"
    if [ "$stamped" = "docker" ]; then
        rm -f "$HERMES_HOME/.install_method" 2>/dev/null || true
    fi
fi

# --- Seed config files (only on first boot) ---
seed_one() {
    dest=$1
    src=$2
    if [ ! -f "$HERMES_HOME/$dest" ] && [ -f "$INSTALL_DIR/$src" ]; then
        if refuse_symlinked_path "seed" "$HERMES_HOME/$dest"; then
            :
        else
            as_hermes cp "$INSTALL_DIR/$src" "$HERMES_HOME/$dest"
        fi
    fi
}
# .env receives a generated API_SERVER_KEY below: seed it owner-only so it is
# never 0644 under the ambient umask even if the later chmod 600 fails.
(umask 077 && seed_one ".env" ".env.example")
seed_one "config.yaml" "cli-config.yaml.example"
seed_one "SOUL.md" "docker/SOUL.md"

# --- Ensure a gateway api_server key exists (loopback control plane) ---
# The gateway's aiohttp api_server refuses to start without a strong
# API_SERVER_KEY (>=16 chars; startup guard in gateway/platforms/api_server.py).
# Hosted deployments need that listener on loopback so the dashboard — the
# container's only public HTTP door — can forward Chronos cron fires into the
# GATEWAY process, where the live platform adapters (relay, E2EE) live. The
# cron-fire route itself is NAS-JWT-authed, not key-authed; the key gates the
# rest of the api_server surface. Generate once, persist in .env (mounted
# volume), never overwrite an operator-provided value. Loopback-only: the
# default bind host is 127.0.0.1 and the Fly service only exposes the
# dashboard's port, so this listener is never publicly reachable.
#
# CREATE .env when it is missing rather than requiring it to exist (OOF-285):
# the first-boot seed above depends on /opt/hermes/.env.example being present
# in the image, and when it isn't (the .dockerignore excluded it for a long
# stretch of releases) seed_one is a silent no-op, no .env ever exists, this
# keygen never ran, the api_server never started, and every scheduled cron
# fire on the instance was silently lost. The key must not depend on the
# example-file seed having worked.
#
# OPERATOR-PROVIDED KEYS WIN: if the container environment already carries
# API_SERVER_KEY (documented `docker run -e API_SERVER_KEY=...` flow), do
# not generate one. Hermes loads $HERMES_HOME/.env with override=True, so
# a generated key written here would silently SHADOW the operator's env
# key and 401 every client still using the supplied credential.
if [ -n "${API_SERVER_KEY:-}" ]; then
    if [ -f "$HERMES_HOME/.env" ] && grep -q '^API_SERVER_KEY=..*' "$HERMES_HOME/.env" 2>/dev/null; then
        echo "[stage2] Warning: API_SERVER_KEY is set in both the container environment and $HERMES_HOME/.env — the .env value wins at runtime (loaded with override=True)"
    else
        # The env key is the effective key on this boot (no .env key wins
        # over it). The api_server startup guard refuses keys shorter than
        # 16 chars; since this branch skips generation, a weak operator key
        # means the server stays DOWN (cron fires lost), not just 401s.
        # Warn where the operator will look — the boot log. Checked only in
        # this branch: when a strong .env key wins at runtime, the warning
        # would be false (the server does start).
        if [ "${#API_SERVER_KEY}" -lt 16 ]; then
            echo "[stage2] Warning: container-provided API_SERVER_KEY is shorter than 16 characters — the gateway api_server will refuse to start (cron fires unavailable). Generate a strong secret, e.g. \`openssl rand -hex 32\`."
        fi
        # A stale empty `API_SERVER_KEY=` line (left by an old seed) would
        # clobber the container-provided key at runtime: .env is loaded with
        # override=True and python-dotenv sets the empty string, which fails
        # the api_server's startup guard — the exact silent-cron-loss symptom
        # this hook exists to prevent. Drop it so the operator key wins.
        if [ -f "$HERMES_HOME/.env" ] && ! refuse_symlinked_path "clean" "$HERMES_HOME/.env"; then
            sed -i '/^API_SERVER_KEY=$/d' "$HERMES_HOME/.env" 2>/dev/null || true
        fi
        echo "[stage2] API_SERVER_KEY provided via container environment — skipping generation"
    fi
elif ! grep -q '^API_SERVER_KEY=..*' "$HERMES_HOME/.env" 2>/dev/null; then
    if refuse_symlinked_path "append" "$HERMES_HOME/.env"; then
        :
    else
        if [ ! -f "$HERMES_HOME/.env" ]; then
            # Create an empty, owner-only .env so the append below (and any
            # later runtime save_env_value writes) have a durable target.
            # Created under a restrictive umask so the file is 0600 from the
            # first instant — no touch→chmod window, and no dependence on a
            # silenced chmod succeeding. The chown/chmod block below still
            # re-tightens perms every boot.
            (umask 077 && as_hermes touch "$HERMES_HOME/.env") 2>/dev/null || true
        fi
        if [ -f "$HERMES_HOME/.env" ]; then
            _gen_key=$(head -c 32 /dev/urandom | od -An -tx1 | tr -d ' \n')
            if [ -n "$_gen_key" ]; then
                # Drop an empty assignment line if the seed left one behind,
                # then append the generated key. The append is guarded: on a
                # read-only volume / full disk it must degrade to the warning
                # below, not abort the whole stage2 hook under `set -e`.
                sed -i '/^API_SERVER_KEY=$/d' "$HERMES_HOME/.env" 2>/dev/null || true
                if printf 'API_SERVER_KEY=%s\n' "$_gen_key" >> "$HERMES_HOME/.env" 2>/dev/null; then
                    echo "[stage2] Generated API_SERVER_KEY for the loopback gateway api_server"
                else
                    echo "[stage2] Warning: could not write API_SERVER_KEY to $HERMES_HOME/.env (read-only volume?) — gateway api_server (cron fires) will be unavailable"
                fi
            fi
            unset _gen_key
        else
            echo "[stage2] Warning: could not create $HERMES_HOME/.env — gateway api_server (cron fires) will be unavailable"
        fi
    fi
fi

# --- Sync deploy-injected Nous routing overrides into every profile .env ---
# Under multiplex, hermes_cli.auth_nous reads HERMES_PORTAL_BASE_URL (or its
# NOUS_PORTAL_BASE_URL alias) and NOUS_INFERENCE_BASE_URL through the profile
# secret scope (agent.secret_scope.get_secret, #108319 / #111809), built from
# <profile>/.env with no os.environ fallback — a value that lives only in the
# container env is invisible on every routed turn, the Portal URL heals to
# production and a non-production login is quarantined. The deploy therefore
# carries the value into $HERMES_HOME/.env and every profiles/*/.env: the
# container wins over a stale line, an already-correct line is left alone, and
# lines written here carry a marker so a boot WITHOUT the variable removes them
# again (a hand-set line is never touched). Known gap: a profile created while the container
# runs is synced on the next boot. Interim until the managed scope
# (/etc/hermes/.env) composition reverted by #111600 is restored.
_ROUTING_MARK='# stage2-managed'
# rewrite_env_var FILE NAME DROP_PATTERN [LINE]: drop the lines matching DROP_PATTERN (a BRE),
# append LINE when given. Rewritten through the existing inode (owner and mode kept — sed -i would
# re-create the file). `grep -v` exits 1 when nothing remains (fine) and 2 when the file could not
# be read (then a rewrite would wipe every other secret — refuse). A read-only volume degrades to a
# warning, never a boot abort.
rewrite_env_var() {
    _rc=0
    _rest=$(grep -v -- "$3" "$1" 2>/dev/null) || _rc=$?
    if [ "$_rc" -gt 1 ]; then
        echo "[stage2] Warning: could not read $1 — leaving $2 untouched"
        return 1
    fi
    if [ $# -ge 4 ]; then
        _rest="${_rest:+$_rest
}$4"
    fi
    if printf '%s' "${_rest:+$_rest
}" 2>/dev/null > "$1"; then
        return 0
    fi
    echo "[stage2] Warning: could not write $2 to $1 (read-only volume?) — routed turns will fall back to the production Portal"
    return 1
}
sync_routing_overrides() {
    _file="$1"
    if refuse_symlinked_path "sync" "$_file"; then
        return 0
    fi
    for _name in HERMES_PORTAL_BASE_URL NOUS_PORTAL_BASE_URL NOUS_INFERENCE_BASE_URL; do
        eval "_value=\${$_name:-}"
        _managed="^$_name=.* $_ROUTING_MARK\$"
        if [ -z "$_value" ]; then
            if grep -q -- "$_managed" "$_file" 2>/dev/null && rewrite_env_var "$_file" "$_name" "$_managed"; then
                echo "[stage2] Removed $_name from $_file (no longer set in the container environment)"
            fi
            continue
        fi
        _line="$_name=$_value $_ROUTING_MARK"
        if grep -qxF -- "$_line" "$_file" 2>/dev/null; then
            continue
        fi
        if [ ! -f "$_file" ] && ! (umask 077 && as_hermes touch "$_file") 2>/dev/null; then
            echo "[stage2] Warning: could not create $_file — the Nous routing overrides will not reach this profile's secret scope"
            return 0
        fi
        if rewrite_env_var "$_file" "$_name" "^$_name=" "$_line"; then
            echo "[stage2] Synced $_name from the container environment into $_file"
        fi
    done
}
sync_routing_overrides "$HERMES_HOME/.env"
for _profile_dir in "$HERMES_HOME"/profiles/*/; do
    [ -d "$_profile_dir" ] || continue
    sync_routing_overrides "${_profile_dir}.env"
done
unset _profile_dir _file _name _value _managed _line _rest _rc

# .env holds API keys and secrets — restrict to owner-only access. Applied
# unconditionally (not only on first-seed) so a host-mounted .env that was
# created with a permissive umask gets tightened on every container start.
if [ -f "$HERMES_HOME/.env" ]; then
    if refuse_symlinked_path "chown/chmod" "$HERMES_HOME/.env"; then
        :
    else
        chown hermes:hermes "$HERMES_HOME/.env" 2>/dev/null || true
        chmod 600 "$HERMES_HOME/.env" 2>/dev/null || true
    fi
fi

# state.db holds every session and message: same owner-only contract as .env.
# The runtime tightens a store when it opens it writable, but one that nothing
# opens on this boot (an idle profile, a restored volume) keeps the mode it
# arrived with, and in a container Hermes leaves the directory modes alone. The
# sidecars carry the same rows; SQLite gives new ones the database file's mode.
# Deliberately not a process-wide `umask 077`: that would re-mode every socket
# and shared file the stack creates. chmod only after the chown worked, or a
# store hermes reaches through its group/other bits would lock it out.
for _dir in "$HERMES_HOME/" "$HERMES_HOME"/profiles/*/; do
    for _store in state.db state.db-wal state.db-shm; do
        [ -f "$_dir$_store" ] || continue
        if ! refuse_symlinked_path "chown/chmod" "$_dir$_store"; then
            { chown hermes:hermes "$_dir$_store" && chmod 600 "$_dir$_store"; } 2>/dev/null || true
        fi
    done
done
unset _dir _store

# --- Grant the gateway access to the Fly Machines API socket (scale-to-zero) ---
# On Fly, flyd mounts the local Machines API ("flaps") unix socket at /.fly/api
# owned root:root 0755. The gateway's scale-to-zero self-suspend
# (gateway/scale_to_zero.py suspend_self) must POST to it, but the gateway runs
# as the unprivileged `hermes` user — without this it gets EACCES on every
# suspend attempt and the machine can never sleep (fail-awake; verified live on
# staging 2026-08-20: "flaps suspend request failed: [Errno 13]"). This hook
# runs as root before user services (the gateway) start, so grant group access
# here. Scope note: group-write exposes the WHOLE local Machines API to the
# hermes group (any group member could e.g. stop/suspend this machine), not
# just the suspend endpoint — accepted because the agent already executes
# arbitrary user code as that same principal and the socket only controls THIS
# machine. No-op off Fly (socket absent).
if [ -S /.fly/api ]; then
    if refuse_symlinked_path "chgrp/chmod" /.fly/api; then
        :
    elif chgrp hermes /.fly/api 2>/dev/null && chmod g+w /.fly/api 2>/dev/null; then
        echo "[stage2] Granted hermes group access to the Fly Machines API socket"
    else
        echo "[stage2] Warning: could not grant group access to /.fly/api — scale-to-zero self-suspend will fail EACCES (fail-awake)"
    fi
fi

# --- Migrate persisted config schema ---
# Docker image upgrades replace the code under $INSTALL_DIR but preserve
# $HERMES_HOME on the mounted volume. Run the same safe, non-interactive
# config-schema migrations that `hermes update` runs for non-Docker installs,
# after first-boot seeding and before supervised gateway services start.
# Set HERMES_SKIP_CONFIG_MIGRATION=1 for controlled/manual migrations.
# Remote config mode (HERMES_CONFIG_BACKEND=remote) has no local config to migrate: the agent
# migrates the fetched document in memory and never writes it back, so a leftover config.yaml must
# not be migrated or treated as live. The backend is decided by the agent's own selection (same
# dotenv parser and precedence as at boot: container env, $HERMES_HOME/.env, managed .env), never
# by a second grammar here. If it cannot be decided, nothing is migrated: the agent still decides
# at boot, and a file-mode migration simply waits for the next boot.
_config_backend=$(as_hermes "$INSTALL_DIR/.venv/bin/python" -c '
import sys
from pathlib import Path
from hermes_cli.env_loader import selected_config_backend_name
print(selected_config_backend_name(Path(sys.argv[1])))
' "$HERMES_HOME" 2>/dev/null) || _config_backend=""
if [ "$_config_backend" = "remote" ]; then
    echo "[stage2] HERMES_CONFIG_BACKEND=remote: skipping docker_config_migrate.py"
elif [ -z "$_config_backend" ]; then
    echo "[stage2] Warning: could not determine the config backend; skipping docker_config_migrate.py"
elif [ -f "$HERMES_HOME/config.yaml" ]; then
    as_hermes "$INSTALL_DIR/.venv/bin/python" "$INSTALL_DIR/scripts/docker_config_migrate.py" \
        || echo "[stage2] Warning: docker_config_migrate.py failed; continuing"
fi

# The refresh can remove the uv cache and replace the current environment, and the collection after
# it deletes whole generations. A root-owned folder inside a package would stop either part way, so
# every file of a tree they are about to change is checked first. PM says as hermes which trees
# those are: a refresh that is only retried (offline, or no room on the volume) changes neither,
# and must not hold every start for both full walks. Only the two fixed names are read from the
# answer, never a path from the data volume.
if [ -d "$HERMES_HOME/installs" ]; then
    _pm_cleanup=$(as_hermes "$INSTALL_DIR/.venv/bin/python" -c '
from pathlib import Path
from pm.recovery import boot_cleanup_trees
print(*boot_cleanup_trees(Path("'"$INSTALL_DIR"'")))
') || _pm_cleanup="installs cache"
    case " $_pm_cleanup " in *" installs "*) repair_pm_tree_now installs ;; esac
    case " $_pm_cleanup " in *" cache "*) repair_pm_tree_now cache/uv ;; esac
fi

# --- Refresh the dependency generation for this image ---
# Opt-in dependencies (lazy extras, plugin deps) live in PM generations on the
# volume, selected by $HERMES_HOME/installs/*/facts.json. An image upgrade
# replaces uv.lock under that durable selection, so re-resolve it here, before
# any supervised service boots onto a generation built for the previous image.
# A selection the image's own environment already is boots that environment
# instead of a rebuilt copy on the volume. On failure (e.g. offline) or when the
# volume has no room for the rebuild, PM falls back to the image's own
# environment and keeps the extras recorded for the next boot or install. Then collect the
# generations nothing selects any more. Without the usual one-day grace (min_age_seconds=0): that
# grace covers processes a running install may have started from an old generation without a
# lease (an agent's background `python` resolved off a generation's bin/ on PATH), and a fresh
# container has none; every service starts after this, and a lease still held (a `docker exec`
# racing boot) keeps its generation as always. A volume that a day of rebuilds filled is reclaimed
# by the next restart instead of a day later.
# $1 is "retry" while the uv cache has not had its full ownership check on this start: a rebuild
# that stops at a file hermes may not read then changes nothing and asks for that check.
pm_refresh() {
    as_hermes "$INSTALL_DIR/.venv/bin/python" -c '
import sys
from pathlib import Path
from hermes_cli.runtime_state import collect_generations
from pm.environments import install_state_dir
from pm.recovery import refresh_dependencies, uv_cache_removal_unfinished
from pm.runtime import collect_runtime_generations
root = Path(sys.argv[1])
try:
    outcome = refresh_dependencies(root, retry_unreadable=sys.argv[2] == "retry")
except Exception:
    # Only a removal the fallback itself started is finished below. A failure before the fallback
    # (a facts.json that cannot be read) keeps its cache and is reported as before.
    if not uv_cache_removal_unfinished():
        raise
    print("[stage2] the fallback could not be recorded; finishing the uv cache removal")
    sys.exit(0)
print("[stage2] dependency environment:", outcome)
if outcome == "unreadable":
    sys.exit(0)
if uv_cache_removal_unfinished():
    print("[stage2] part of the uv cache is still there; finishing the uv cache removal")
removed = collect_generations(root, min_age_seconds=0) + collect_runtime_generations(install_state_dir(root) / "pm-runtime")
print("[stage2] collected", len(removed), "unused dependency generations")
' "$INSTALL_DIR" "$1"
}
_pm_refresh_failed=""
_pm_retry=retry
case " ${_pm_repaired:-} " in *" cache/uv "*) _pm_retry="" ;; esac
_pm_refresh=$(pm_refresh "$_pm_retry") || _pm_refresh_failed=1
# A root-owned file inside a package hermes owns passes the quick check, and a rebuild that only
# reads the cache is not held for the full one. When that build cannot read such a file, check the
# whole cache now and build once more, so the start does not fall back without the user's extras.
case "$_pm_refresh" in *"dependency environment: unreadable"*)
    echo "[stage2] the rebuild could not read a file in the uv cache; repairing the cache and retrying once"
    repair_pm_tree_now cache/uv
    _pm_refresh=$(pm_refresh "") || _pm_refresh_failed=1 ;;
esac
[ -z "$_pm_refresh" ] || printf '%s\n' "$_pm_refresh"
[ -z "$_pm_refresh_failed" ] || echo "[stage2] Warning: dependency refresh failed; continuing"
# A rebuild that filled the volume removes the uv cache only afterwards, which the check above
# cannot know. That removal stopped at a folder hermes does not own: repair the cache and finish
# it, whatever the free space reads now. The record and the collections run again, because the
# removal may have stopped before there was room for the record and nothing after it ran.
case "$_pm_refresh" in *"finishing the uv cache removal"*)
    repair_pm_tree_now cache/uv
    as_hermes "$INSTALL_DIR/.venv/bin/python" -c '
import sys
from pathlib import Path
from hermes_cli.runtime_state import collect_generations
from pm.environments import install_state_dir
from pm.recovery import finish_uv_cache_removal
from pm.runtime import collect_runtime_generations
root = Path(sys.argv[1])
finish_uv_cache_removal(root)
removed = collect_generations(root, min_age_seconds=0) + collect_runtime_generations(install_state_dir(root) / "pm-runtime")
print("[stage2] removed the rest of the uv cache; collected", len(removed), "unused dependency generations")
' "$INSTALL_DIR" || echo "[stage2] Warning: could not finish removing the uv cache; continuing" ;;
esac

# --- Ensure default catalog plugins are installed before services start ---
# Runs a bounded foreground pass as the hermes user so default plugins (and
# their Python dependency generations) are live for the very first session.
# It holds only for kinds read once at start; platform defaults go on
# installing in the background and the running gateway serves them as they land.
# Skipped when HERMES_CONFIG_BACKEND=remote (same gate as config migration
# above); any non-zero exit logs a warning and continues so boot never stalls.
if [ "$_config_backend" = "remote" ]; then
    echo "[stage2] HERMES_CONFIG_BACKEND=remote: skipping default plugins preflight"
else
    as_hermes "$INSTALL_DIR/.venv/bin/python" -m hermes_cli.default_plugins ensure \
        --json --timeout 300 \
        || echo "[stage2] Warning: default plugins not settled; continuing"
fi

# auth.json: bootstrap from env on first boot only. Same semantics as the
# pre-s6 entrypoint — the [ ! -f ] guard is critical to avoid clobbering
# rotated refresh tokens on container restart.
if [ ! -f "$HERMES_HOME/auth.json" ] && [ -n "${HERMES_AUTH_JSON_BOOTSTRAP:-}" ]; then
    if refuse_symlinked_path "seed" "$HERMES_HOME/auth.json"; then
        :
    else
        # Seed under a restrictive umask so the credential is 0600 from the
        # first instant — a plain root-context redirect lands 0644 under the
        # ambient umask and exposes the refresh token on host-shared mounts
        # until the chmod catches up (same hazard the .env seed guards
        # against above). The re-tighten is best-effort: under `set -eu` an
        # aborting chmod would leave the seeded credential behind with the
        # boot dead partway.
        (umask 077 && printf '%s' "$HERMES_AUTH_JSON_BOOTSTRAP" > "$HERMES_HOME/auth.json")
        chown hermes:hermes "$HERMES_HOME/auth.json" 2>/dev/null || true
        chmod 600 "$HERMES_HOME/auth.json" 2>/dev/null \
            || echo "[stage2] Warning: could not tighten auth.json permissions" >&2
    fi
fi

# auth.json: re-seed a TERMINALLY-DEAD Nous bootstrap session (self-heal).
#
# The [ ! -f ] guard above deliberately refuses to clobber an existing
# auth.json, so a container whose Nous bootstrap session took a terminal
# invalid_grant (tokens cleared, providers.nous.last_auth_error.relogin_required
# stamped) can NOT recover from a plain restart — it stays unauthenticated until
# the credential is replaced. An orchestrator that manages the container can
# supply a freshly-issued session via HERMES_AUTH_JSON_REBOOTSTRAP (distinct
# from the create-only *_BOOTSTRAP var); this helper swaps ONLY the
# providers.nous entry when the on-disk entry is provably terminal OR the
# orchestrator seed has a later obtained_at timestamp. The latter covers the
# stop/update/start sequence where NAS already revoked the still-healthy-looking
# local session. Older/incomparable seeds remain no-ops, so leaving the env set
# cannot roll a healthy rotated token backward. Runs as its own stdlib-only
# subprocess (no app imports) and always exits 0.
if [ -f "$HERMES_HOME/auth.json" ] && [ -n "${HERMES_AUTH_JSON_REBOOTSTRAP:-}" ]; then
    if refuse_symlinked_path "reseed" "$HERMES_HOME/auth.json"; then
        :
    else
        as_hermes "$INSTALL_DIR/.venv/bin/python" \
            "$INSTALL_DIR/scripts/docker_rebootstrap_nous_session.py" \
            "$HERMES_HOME/auth.json" \
            || echo "[stage2] Warning: docker_rebootstrap_nous_session.py failed; continuing"
    fi
fi

# gateway_state.json: declare the gateway's INITIAL supervised state on a
# fresh volume. Same first-boot-only env-seed pattern as auth.json above.
#
# On a blank volume there is no gateway_state.json, so the boot reconciler
# (cont-init.d/02-reconcile-profiles → container_boot.reconcile_profile_gateways)
# registers the gateway-default s6 slot but leaves it DOWN — it only
# auto-starts when the recorded run intent is "running". That means a
# freshly-provisioned container comes up with the gateway down until
# someone starts it (e.g. from the dashboard). An orchestrator that
# provisions a fresh volume and wants the gateway running from first boot
# can set HERMES_GATEWAY_BOOTSTRAP_STATE=running; we seed the state file
# here, BEFORE 02-reconcile-profiles runs (cont-init.d scripts run in
# lexicographic order), so the reconciler sees prior_state=running and
# brings the supervised slot up on the very first boot.
#
# This is a generic container contract, not specific to any host: it seeds
# the SAME gateway_state.json the reconciler already consults, exactly as
# HERMES_AUTH_JSON_BOOTSTRAP seeds auth.json. The [ ! -f ] guard is the
# load-bearing part — on every subsequent boot the persisted state wins,
# so a gateway the operator deliberately stopped stays stopped across
# restarts and we never clobber real runtime state.
#
# Only a literal "running" is honoured (the sole value in the reconciler's
# _AUTOSTART_STATES); any other value is ignored so a typo can't write a
# bogus state the reconciler would treat as "no prior state" anyway.
if [ ! -f "$HERMES_HOME/gateway_state.json" ] && \
        [ "${HERMES_GATEWAY_BOOTSTRAP_STATE:-}" = "running" ]; then
    if refuse_symlinked_path "seed" "$HERMES_HOME/gateway_state.json"; then
        :
    else
        printf '{"gateway_state":"running"}\n' > "$HERMES_HOME/gateway_state.json"
        chown hermes:hermes "$HERMES_HOME/gateway_state.json" 2>/dev/null || true
        # Best-effort like the auth.json seed: under `set -eu` a failing chmod
        # on this non-secret file would otherwise abort the whole boot.
        chmod 644 "$HERMES_HOME/gateway_state.json" 2>/dev/null \
            || echo "[stage2] Warning: could not set gateway_state.json permissions" >&2
    fi
fi

# --- Sync bundled skills ---
# Invoke the venv's python by absolute path so we don't need a `sh -c`
# wrapper to source the activate script. This is safe because
# skills_sync.py doesn't depend on any environment exports beyond what
# the python binary's own bin-stub already sets up (sys.path is rooted
# at the venv's site-packages by virtue of running .venv/bin/python).
if [ -d "$INSTALL_DIR/skills" ]; then
    as_hermes "$INSTALL_DIR/.venv/bin/python" "$INSTALL_DIR/tools/skills_sync.py" \
        || echo "[stage2] Warning: skills_sync.py failed; continuing"
fi

# --- Check the pinned Chromium binary ---
# The image's Dockerfile pm-provisions pinned full Chromium into
# $HERMES_RUNTIME_DIR (/opt/hermes/tools) at BUILD time and bakes the
# resolved binary path into /etc/hermes/chromium-executable-path (the layout
# differs per arch, so it is resolved at build time, not hard-coded). Hermes
# reads that file itself (hermes_cli/browser_runtime.py) when pm's facts are
# hidden, so nothing is exported here: the hook only says, once per boot,
# when the baked path no longer names a runnable binary (a custom build that
# stripped the tool store), instead of leaving the first browser_exec call to
# discover it. No file at all is quiet: such builds never baked one.
if [ -f /etc/hermes/chromium-executable-path ]; then
    browser_bin="$(cat /etc/hermes/chromium-executable-path)"
    if [ -n "$browser_bin" ] && [ -x "$browser_bin" ]; then
        echo "[stage2] Using pinned Chromium binary: $browser_bin"
    else
        echo "[stage2] Warning: baked Chromium binary is missing (${browser_bin:-<empty>}); browser_exec cannot launch the pinned browser"
    fi
fi

# The rest of the ownership check above: every file of PM's dependency trees. Last, so it does not
# compete for the disk with the steps the start is waiting for.
for sub in installs cache/uv; do
    if [ -d "$HERMES_HOME/$sub" ]; then
        repair_pm_tree_in_background "$HERMES_HOME/$sub"
    fi
done

echo "[stage2] Setup complete; starting user services"
