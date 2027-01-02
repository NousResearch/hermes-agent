#!/usr/bin/env bash
# Consumes receipt-verified bytes; never builds, repairs, or relaxes Gatekeeper.
set -euo pipefail
fail() { printf '%s\n' "bundle smoke: $*" >&2; exit 1; }
artifact= arch= commit= tag= channel_request= work= out= variant=bundled python=
while (($#)); do
  (($# >= 2)) || fail "Missing value for $1"
  case "$1" in
    --artifact) artifact=$2;; --arch) arch=$2;; --commit) commit=$2;;
    --channel-request) channel_request=$2;; --tag) tag=$2;; --work) work=$2;; --out) out=$2;;
    --variant) variant=$2;; --python) python=$2;;
    *) fail "Unknown argument: $1";;
  esac
  shift 2
done
[[ -f $artifact && $artifact == /* && -n $work && -n $out ]] || fail 'Absolute artifact, work and out are required'
[[ $arch == arm64 || $arch == x64 ]] || fail 'Expected arm64 or x64'
[[ $commit =~ ^[a-f0-9]{40}$ ]] || fail 'Expected exact lowercase full commit SHA'
[[ $variant == bundled || ($variant == light && -x $python) ]] || fail 'Expected bundled, or light with the --python its gateway runs on'

# uname can report x86_64 under Rosetta; inspect the physical host as well.
host=x64
if [[ $(/usr/sbin/sysctl -in hw.optional.arm64) == 1 ]]; then host=arm64; fi
[[ $host == "$arch" ]] || fail "Requested $arch on native $host host"
[[ $(uname -m) == "${arch/x64/x86_64}" ]] || fail 'Adapter must not run under Rosetta'

assets=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/e2e-assets" && pwd -P)
node=$(command -v node)
[[ $("$node" -p 'process.arch') == "$arch" ]] || fail 'Driver Node must also use the native architecture'
metadata=$assets/bundle-smoke-metadata.mjs
identity_args=(--commit "$commit" --variant "$variant")
if [[ -n $tag ]]; then identity_args+=(--tag "$tag"); fi
if [[ -n $channel_request ]]; then identity_args+=(--channel-request "$channel_request"); fi
"$node" "$metadata" identity "${identity_args[@]}" >/dev/null
"$node" "$metadata" prepare --work "$work" --out "$out"
exec > >(tee "$out/native-install.log") 2>&1
mountpoint=
cleanup() {
  status=$?
  trap - EXIT
  if [[ -n $mountpoint ]]; then
    if ! /usr/bin/hdiutil detach "$mountpoint"; then status=1; fi
  fi
  printf '{"exitCode":%s}\n' "$status" > "$out/native-install-exit.json"
  exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

/usr/bin/shasum -a 256 "$artifact" > "$out/artifact-before.sha256"
mkdir "$work/install" "$work/home" "$work/user-data"
shopt -s nullglob
# The driver owns which artifacts need the outer DMG check. Asked before install it has no stamp yet, so it
# answers for releases and channels and leaves commit claims to the installed app's stamp. The assignment keeps a
# driver failure fatal under set -e.
dmg_check_needed() {
  need_dmg_verify=$("$node" "$metadata" should-verify-mac-dmg "${identity_args[@]}" "$@" \
    | "$node" -e 'console.log(JSON.parse(require("fs").readFileSync(0,"utf8")).verifyMacDmg ? "1" : "0")')
}
dmg_verified=0
artifact_source=
case "$artifact" in
  *.dmg)
    artifact_source=dmg
    dmg_check_needed
    if [[ $need_dmg_verify == 1 ]]; then
      "$node" "$metadata" verify-mac-dmg --dmg "$artifact" --out "$out/dmg-identity.json"
      dmg_verified=1
    fi
    mountpoint=$work/mount
    mkdir "$mountpoint"
    /usr/bin/hdiutil attach -readonly -nobrowse -noautoopen -mountpoint "$mountpoint" "$artifact"
    apps=("$mountpoint"/*.app)
    ((${#apps[@]} == 1)) || fail 'DMG must contain exactly one top-level .app'
    [[ -d ${apps[0]} && ! -L ${apps[0]} ]] || fail 'Application must be a directory, not a link'
    /usr/bin/ditto --rsrc --extattr --acl "${apps[0]}" "$work/install/$(basename "${apps[0]}")"
    /usr/bin/hdiutil detach "$mountpoint"
    mountpoint=
    ;;
  *.zip)
    artifact_source=zip
    /usr/bin/ditto -x -k --rsrc --extattr --acl "$artifact" "$work/install"
    ;;
  *) fail 'Expected a receipt-selected DMG or ZIP';;
esac
apps=("$work/install"/*.app)
((${#apps[@]} == 1)) || fail 'Installed artifact must contain exactly one top-level .app'
[[ -d ${apps[0]} && ! -L ${apps[0]} ]] || fail 'Installed application must not be a link'
"$node" "$metadata" verify-mac --app "${apps[0]}" --arch "$arch" --source "$artifact_source" "${identity_args[@]}" --out "$out/installed-identity.json"
if [[ $artifact == *.dmg ]]; then
  if ((dmg_verified == 0)); then
    dmg_check_needed --identity "$out/installed-identity.json"
    if [[ $need_dmg_verify == 1 ]]; then
      "$node" "$metadata" verify-mac-dmg --dmg "$artifact" --out "$out/dmg-identity.json"
      dmg_verified=1
    fi
  fi
  if ((dmg_verified == 1)); then
    "$node" -e 'const d = require(process.argv[1]), a = require(process.argv[2]); if (d.teamIdentifier !== a.teamIdentifier) throw new Error(`DMG signing team ${d.teamIdentifier} disagrees with app team ${a.teamIdentifier}`)' \
      "$out/dmg-identity.json" "$out/installed-identity.json"
  fi
fi
exe=$("$node" -e 'console.log(require(process.argv[1]).exe)' "$out/installed-identity.json")
root=$("$node" -e 'console.log(require(process.argv[1]).root)' "$out/installed-identity.json")
/usr/bin/shasum -a 256 "$artifact" > "$out/artifact-after.sha256"
cmp "$out/artifact-before.sha256" "$out/artifact-after.sha256"
cd "$work"
# What the app put outside itself for remote agents keeps the signatures it has inside.
verify_device_tools() {
  local file checked=0
  while IFS= read -r -d '' file; do
    [[ $(/usr/bin/file -b "$file") == Mach-O* ]] || continue
    /usr/bin/codesign --verify --strict "$file" || fail "A copied tool lost its signature: $file"
    checked=$((checked + 1))
  done < <(find "$1" -type f \( -perm +111 -o -name '*.dylib' -o -name '*.so' \) -print0)
  ((checked)) || fail "No tools for remote agents under $1"
}
if [[ $variant == light ]]; then
  "$node" "$assets/light-smoke.ts" --exe "$exe" --python "$python" --work "$work" --out "$out" --expect-commit "$commit"
  /usr/bin/codesign --verify --deep --strict --verbose=2 "${apps[0]}" || fail 'The app modified its own signed bundle while it ran'
  verify_device_tools "$work/user-data/light-tools"
  exit 0
fi
"$node" "$assets/desktop-smoke.ts" --exe "$exe" --root "$root" --origin bundled \
  --home "$work/home" --user-data "$work/user-data" --out "$out" --phase installed --expect-commit "$commit"
# The chat ran the bundle's own Python: a pyc written into the app breaks its seal, and Gatekeeper holds the next update.
/usr/bin/codesign --verify --deep --strict --verbose=2 "${apps[0]}" || fail 'The app modified its own signed bundle while it ran'
# The chat's processes keep their bytecode out of the app; the backend's detached actions (gateway
# start/stop/restart, update, skill and MCP installs) run `python -I -c <bootstrap>`
# (hermes_cli/_launchers.py runtime_command), where -I ignores PYTHONPYCACHEPREFIX. Run the
# cheapest command of that shape: only bytecode baked fresh into the payload keeps it out.
pythons=("$root"/tools/python-*/bin/python3)
((${#pythons[@]} == 1)) || fail 'Expected exactly one bundled interpreter'
/usr/bin/env -i HOME="$work/home" HERMES_HOME="$work/home" PATH=/usr/bin:/bin HERMES_RUNTIME_DIR="$root/tools" \
  "${pythons[0]}" -I -B -c 'import os, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from hermes_cli._launchers import runtime_command
command = runtime_command(Path(sys.argv[1]), sys.argv[2:])
os.execv(command[0], command)' "$root/hermes-agent" --version
/usr/bin/codesign --verify --deep --strict --verbose=2 "${apps[0]}" || fail 'A backend action wrote into the signed bundle'
# A remote agent uses this computer: its tools come out of the app, and nothing goes in. The app's own agent is the gateway.
# A retried older release is smoked by this script too, and its app has no such tools.
grep -q '"portable-git"' "$root/hermes-agent/pm/lock.json" || exit 0
mkdir "$work/remote"
"$node" "$assets/light-smoke.ts" --exe "$exe" --hermes "$root/bin/hermes" --work "$work/remote" --out "$out" --expect-commit "$commit"
/usr/bin/codesign --verify --deep --strict --verbose=2 "${apps[0]}" || fail 'Work on this computer wrote into the signed bundle'
verify_device_tools "$work/remote/user-data/device-tools"
