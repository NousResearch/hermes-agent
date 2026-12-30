#!/usr/bin/env bash
# See action.yml. The mount point is the path the runner uses anyway (_runner_scratch_root), not a new
# TMPDIR: the runner ignores TMPDIR on POSIX, and tests depend on the path's shape and length.
set -euo pipefail
gb="$_SIZE_GB"
SECONDS=0
case "$RUNNER_OS" in
  Linux)
    grep -E '^(MemTotal|MemAvailable)' /proc/meminfo
    root="/var/tmp/hermes-pytest-$(id -u)"
    mkdir -p "$root"
    sudo mount -t tmpfs -o "size=${gb}g,mode=0755,uid=$(id -u),gid=$(id -g)" tmpfs "$root"
    findmnt -T "$root"
    [ "$(stat -f -c %T "$root")" = tmpfs ]
    ;;
  macOS)
    echo "memory: $(($(sysctl -n hw.memsize) / 1073741824)) GB"
    root="/var/tmp/hermes-pytest-$(id -u)"
    mkdir -p "$root"
    disk="$(hdiutil attach -nomount "ram://$((gb * 2097152))" | awk '{print $1}')"
    # APFS like the boot volume: same case folding, clones and xattrs as on disk.
    diskutil apfs create "$disk" HermesRam
    volume="$(diskutil info /Volumes/HermesRam | awk '/Device Node:/ {print $3}')"
    diskutil unmount /Volumes/HermesRam
    sudo mount -t apfs -o nobrowse,owners "$volume" "$root"
    sudo chown "$(id -u):$(id -g)" "$root"
    sudo mdutil -i off "$root" || true
    mount | grep hermes-pytest
    hdiutil info | grep -A12 -i 'ram://'
    [ "$(df "$root" | awk 'NR==2 {print $1}')" = "$volume" ]
    ;;
  Windows)
    # Windows has no RAM disk of its own. Arsenal Image Mounter's signed driver covers x64 and arm64.
    export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL='*'
    case "$RUNNER_ARCH" in ARM64) arch=arm64 ;; *) arch=x64 ;; esac
    commit=bff689ee1dcb0d5e403051daf1f8247dc5800b2b
    base="https://raw.githubusercontent.com/ArsenalRecon/Arsenal-Image-Mounter/$commit"
    cd "$RUNNER_TEMP"
    rm -rf aim && mkdir aim && cd aim
    curl -sSfL --retry 3 --retry-all-errors -o drivers.zip "$base/DriverSetup/DriverFiles.zip"
    curl -sSfL --retry 3 --retry-all-errors -o cli.zip "$base/Command%20line%20applications/aim_ll.zip"
    sha256sum -c - <<'SUMS'
48cad74fcc343f0936894310a288093c0bc3153f2bb127a1dc1c414bdc266080  drivers.zip
fd133dde40d92dca74598729c7ed96f48800885204f86e57685253523c98a4dd  cli.zip
SUMS
    /c/Windows/System32/tar.exe -xf drivers.zip
    mkdir cli && /c/Windows/System32/tar.exe -xf cli.zip -C cli
    aim="$PWD/cli/$arch/aim_ll.exe"
    "$aim" --install "$(cygpath -w "$PWD")"
    "$aim" -a -t vm -s "${gb}G" -m R: -p "/fs:ntfs /q /y"
    "$aim" -l | tee devices.txt
    grep -qi 'memory' devices.txt
    fsutil fsinfo volumeinfo R:
    mkdir -p /r/Temp
    # The GitHub arm64 image keeps Defender's real-time scan on but excludes C:\ and D:\. Give R:\ the same
    # treatment, or the comparison measures the virus scanner.
    pwsh -NoProfile -Command '
      try {
        $s = Get-MpComputerStatus -ErrorAction Stop
        "Defender real-time: $($s.RealTimeProtectionEnabled); excluded before: $((Get-MpPreference).ExclusionPath -join ", ")"
        if ($s.RealTimeProtectionEnabled) { Add-MpPreference -ExclusionPath "R:\" -ErrorAction Stop }
        "excluded after: $((Get-MpPreference).ExclusionPath -join ", ")"
      } catch { "Defender: $_" }'
    # run_tests.sh forwards TEMP and TMP; the runner derives its root from them.
    printf 'TEMP=R:\\Temp\nTMP=R:\\Temp\n' >> "$GITHUB_ENV"
    ;;
esac
echo "RAM disk ready in ${SECONDS}s"
