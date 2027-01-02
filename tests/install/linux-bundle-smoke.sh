#!/usr/bin/env bash
# Consumes receipt-verified bytes; never builds, repairs, or relaxes AppImage mount isolation.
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
[[ $artifact == *.AppImage ]] || fail 'Expected a receipt-selected .AppImage artifact'
[[ $arch == arm64 || $arch == x64 ]] || fail 'Expected arm64 or x64'
[[ $commit =~ ^[a-f0-9]{40}$ ]] || fail 'Expected exact lowercase full commit SHA'
[[ $variant == bundled || ($variant == light && -x $python) ]] || fail 'Expected bundled, or light with the --python its gateway runs on'
[[ $(uname -s) == Linux ]] || fail 'Linux bundle smoke must run on Linux'
expected_machine=x86_64
if [[ $arch == arm64 ]]; then expected_machine=aarch64; fi
[[ $(uname -m) == "$expected_machine" ]] || fail "Requested $arch on native $(uname -m) host"
[[ -c /dev/fuse ]] || fail 'FUSE (/dev/fuse) is required to smoke the AppImage mount path'
command -v fusermount >/dev/null 2>&1 || command -v fusermount3 >/dev/null 2>&1 \
  || fail 'fusermount/fusermount3 is required to mount the AppImage via FUSE'
[[ -n ${DISPLAY:-} ]] || fail 'DISPLAY must be set (start Xvfb before running Linux bundle smoke)'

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

mock_pid=
smoke_home="$work/home/.desktop-smoke-home"
bundles_root="$smoke_home/.local/share/hermes/bundles"

stop_isolated_gateway() {
  local state_file="$work/home/gateway_state.json"
  [[ -f $state_file ]] || return 0
  local pid exe
  pid=$("$node" -e '
    const fs = require("node:fs");
    try {
      const data = JSON.parse(fs.readFileSync(process.argv[1], "utf8"));
      if (Number.isInteger(data.pid) && data.pid > 1) console.log(data.pid);
    } catch {}
  ' "$state_file" 2>/dev/null || true)
  [[ -n $pid && -d /proc/$pid ]] || return 0
  exe=$(readlink -f "/proc/$pid/exe" 2>/dev/null || true)
  [[ $exe == "$bundles_root/"* ]] || return 0
  kill -TERM "$pid" 2>/dev/null || true
  for _ in $(seq 1 30); do
    [[ -d /proc/$pid ]] || return 0
    sleep 0.2
  done
  kill -KILL "$pid" 2>/dev/null || true
}

cleanup() {
  status=$?
  trap - EXIT
  stop_isolated_gateway || true
  if [[ -n $mock_pid ]]; then
    kill "$mock_pid" 2>/dev/null || true
    wait "$mock_pid" 2>/dev/null || true
  fi
  printf '{"exitCode":%s}\n' "$status" > "$out/native-install-exit.json"
  exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

wait_mount_gone() {
  local mount_dir=$1
  for _ in $(seq 1 100); do
    if ! "$node" -e '
      const fs = require("node:fs");
      const target = process.argv[1];
      const unescape = (s) => s.replace(/\\([0-7]{3})/g, (_, o) => String.fromCharCode(parseInt(o, 8)));
      const mounted = fs.readFileSync("/proc/mounts", "utf8").split("\n").some((line) => {
        const fields = line.split(" ");
        return fields.length >= 2 && unescape(fields[1]) === target;
      });
      process.exit(mounted ? 0 : 1);
    ' "$mount_dir"; then
      return 0
    fi
    sleep 0.2
  done
  fail "AppImage FUSE mount did not unmount after quit: $mount_dir"
}

sha256sum "$artifact" > "$out/artifact-before.sha256"
mkdir -p "$work/install" "$work/home" "$work/user-data"
installed="$work/install/$(basename -- "$artifact")"
cp -- "$artifact" "$installed"
chmod 0755 "$installed"

"$node" "$metadata" verify-linux --appimage "$installed" --arch "$arch" "${identity_args[@]}" \
  --stamp-out "$out/installed-stamp.json" --out "$out/installed-identity.json"

if [[ $variant == light ]]; then
  # Light mounts, connects to a gateway and leaves; it owns no payload copy, CLI link or gateway to check.
  (cd "$work" && "$node" "$assets/light-smoke.ts" --exe "$installed" --python "$python" --work "$work" --out "$out" --expect-commit "$commit")
  [[ ! -e $bundles_root ]] || fail "Hermes Light unpacked an agent payload under $bundles_root"
  sha256sum "$artifact" > "$out/artifact-after.sha256"
  cmp "$out/artifact-before.sha256" "$out/artifact-after.sha256"
  exit 0
fi

cli_name=$("$node" -e 'console.log(require(process.argv[1]).cliName)' "$out/installed-identity.json")
payload_key=$("$node" -e 'console.log(require(process.argv[1]).payloadKey)' "$out/installed-identity.json")
copy_dir="$bundles_root/$payload_key"
payload_root="$copy_dir/agent-payload"

"$node" "$assets/mock-provider.mjs" "$work/mock.url" > "$out/mock.log" 2>&1 &
mock_pid=$!
for _ in $(seq 1 50); do
  [[ -s $work/mock.url ]] && break
  sleep 0.2
done
[[ -s $work/mock.url ]] || fail 'Mock inference server did not come up'
mock_url=$(cat "$work/mock.url")

cd "$work"
"$node" "$assets/desktop-smoke.ts" \
  --exe "$installed" --root "$payload_root" --origin bundled --appimage \
  --stamp "$out/installed-stamp.json" --mock-url "$mock_url" \
  --home "$work/home" --user-data "$work/user-data" --out "$out" \
  --phase installed --expect-commit "$commit"

mount1=$("$node" -e 'console.log(require(process.argv[1]).running.appDir || "")' "$out/desktop-chat-installed.json")
gw_pid1=$("$node" -e 'console.log(require(process.argv[1]).backend.pid || "")' "$out/desktop-chat-installed.json")
[[ -n $mount1 && -n $gw_pid1 ]] || fail 'Installed smoke receipt did not record mount dir and gateway PID'
wait_mount_gone "$mount1"

[[ -f $copy_dir/complete.json && -d $payload_root ]] || fail "Stable AppImage payload copy missing after quit: $copy_dir"
complete_inode=$(stat -c '%i' "$copy_dir/complete.json")

cli_link="$smoke_home/.local/bin/$cli_name"
[[ -L $cli_link ]] || fail "Expected CLI symlink after quit: $cli_link"
[[ -x $cli_link ]] || fail "CLI symlink is dangling or not executable after quit: $cli_link"
cli_target=$(readlink -f "$cli_link")
[[ $cli_target == "$payload_root/bin/"* ]] || fail "CLI symlink resolves outside stable payload copy: $cli_target"

isolated_env=(
  env -i
  "HOME=$smoke_home"
  "HERMES_HOME=$work/home"
  "XDG_CONFIG_HOME=$smoke_home/.config"
  "XDG_DATA_HOME=$smoke_home/.local/share"
  "XDG_CACHE_HOME=$smoke_home/.cache"
  "PATH=$smoke_home/.local/bin:/usr/bin:/bin"
)
"${isolated_env[@]}" "$cli_link" --version | tee "$out/cli-version.log"
"${isolated_env[@]}" "$cli_link" pm doctor > "$out/pm-doctor.log" 2>&1 \
  || { tail -n 40 "$out/pm-doctor.log" >&2; fail 'Linked CLI pm doctor failed after quit'; }

[[ -d /proc/$gw_pid1 ]] || fail "Detached gateway PID $gw_pid1 died after app quit"
state_pid=$("$node" -e 'console.log(JSON.parse(require("node:fs").readFileSync(process.argv[1], "utf8")).pid || "")' "$work/home/gateway_state.json")
[[ $state_pid == "$gw_pid1" ]] || fail "gateway_state.json PID ($state_pid) differs from smoke backend PID ($gw_pid1)"
gw_exe=$(readlink -f "/proc/$gw_pid1/exe")
[[ $gw_exe == "$payload_root/"* ]] || fail "Surviving gateway runs outside stable payload copy: $gw_exe"
mount_maps=$(grep -Fc -- "$mount1" "/proc/$gw_pid1/maps" || true)
[[ $mount_maps == 0 ]] || fail "Surviving gateway still maps $mount_maps entries from unmounted $mount1"
mount_env=$(tr '\0' '\n' < "/proc/$gw_pid1/environ" | grep -Fc -- "$mount1" || true)
[[ $mount_env == 0 ]] || fail "Surviving gateway environment still references unmounted $mount1 ($mount_env entries)"
if grep -qE 'Bus error|Transport endpoint' "$work/home/logs/"*.log 2>/dev/null; then
  fail 'Found FUSE disconnect / Bus error in gateway logs after quit'
fi

"$node" "$assets/desktop-smoke.ts" \
  --exe "$installed" --root "$payload_root" --origin bundled --appimage \
  --stamp "$out/installed-stamp.json" --mock-url "$mock_url" \
  --home "$work/home" --user-data "$work/user-data" --out "$out" \
  --phase relaunch --expect-commit "$commit"

mount2=$("$node" -e 'console.log(require(process.argv[1]).running.appDir || "")' "$out/desktop-chat-relaunch.json")
gw_pid2=$("$node" -e 'console.log(require(process.argv[1]).backend.pid || "")' "$out/desktop-chat-relaunch.json")
[[ -n $mount2 && -n $gw_pid2 ]] || fail 'Relaunch smoke receipt did not record mount dir and gateway PID'
wait_mount_gone "$mount2"
[[ $gw_pid2 == "$gw_pid1" ]] || fail "Relaunch did not adopt surviving gateway (expected PID $gw_pid1, got $gw_pid2)"
[[ $mount2 != "$mount1" ]] || fail "Expected a fresh FUSE mount on relaunch, got identical $mount2"
[[ $(stat -c '%i' "$copy_dir/complete.json") == "$complete_inode" ]] || fail 'Relaunch replaced the existing stable payload copy'
unpack_count=$(grep -Fc '[payload] unpacking the AppImage payload' "$work/home/logs/desktop.log" || true)
[[ $unpack_count == 1 ]] || fail "Expected exactly one payload unpack across both launches, saw $unpack_count"

# A remote agent uses this computer: its tools come out of the app. The app's own agent is the gateway.
# A retried older release is smoked by this script too, and its app has no such tools.
if grep -q '"portable-git"' "$payload_root/hermes-agent/pm/lock.json"; then
  mkdir "$work/remote"
  "$node" "$assets/light-smoke.ts" --exe "$installed" --hermes "$cli_target" --work "$work/remote" --out "$out" --expect-commit "$commit"
fi

sha256sum "$artifact" > "$out/artifact-after.sha256"
cmp "$out/artifact-before.sha256" "$out/artifact-after.sha256"

"$node" -e '
  const fs = require("node:fs");
  const [out, payloadKey, completeInode, cliName, cliTarget, mount1, mount2, gwPid1, gwPid2, mountMaps, mountEnv, unpackCount] = process.argv.slice(1);
  fs.writeFileSync(out, JSON.stringify({
    payloadKey,
    completeInode: Number(completeInode),
    cliName,
    cliTarget,
    mount1,
    mount2,
    gatewayPid: { installed: Number(gwPid1), relaunch: Number(gwPid2), adopted: gwPid1 === gwPid2 },
    gatewayMountReferences: { maps: Number(mountMaps), environ: Number(mountEnv) },
    unpackCount: Number(unpackCount),
  }, null, 2) + "\n");
' "$out/linux-appimage-invariants.json" "$payload_key" "$complete_inode" "$cli_name" "$cli_target" \
  "$mount1" "$mount2" "$gw_pid1" "$gw_pid2" "$mount_maps" "$mount_env" "$unpack_count"
