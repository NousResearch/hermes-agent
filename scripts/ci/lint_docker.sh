#!/usr/bin/env bash
# Lint the container inputs: `scripts/ci/lint_docker.sh [hadolint|shellcheck]` (default: both).
#
# hadolint runs from its image, pinned by digest, on the Dockerfiles; rules and ignores live in
# .hadolint.yaml. ShellCheck uses the same selector locally and in CI: the names and
# shebangs from ludeeus/action-shellcheck (00cae500). Locally it runs from PATH; CI downloads
# the pinned release and checks its sha256 (fetch_shellcheck below).
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
HADOLINT_IMAGE=ghcr.io/hadolint/hadolint:v2.12.0-debian@sha256:27173fe25e062448490a32de410c08491c626a0bef360aa2ce5d5bdd9384b50d
SHELLCHECK_VERSION=v0.12.0

run_hadolint() {
    docker run --rm --network none -v "$PWD:/repo:ro" -w /repo "$HADOLINT_IMAGE" \
        hadolint --config .hadolint.yaml --failure-threshold warning \
        Dockerfile docker/sandbox-desktop.Dockerfile
}

# The release CDN can answer with an error page, which the old action unpacked as an xz archive.
# curl -f refuses an error status and retries it; the sha256 refuses any other wrong body, and
# that is downloaded again too. The sums are the asset digests GitHub's release API reports
# (`gh api repos/koalaman/shellcheck/releases/tags/v0.12.0 --jq '.assets[].digest'`).
# Prints the binary's path.
fetch_shellcheck() {
    local arch sha dir asset attempt
    arch=$(uname -m)
    case "$arch" in
        x86_64) sha=28827970d4166f58329182a0593f506ea54b40e34f18414ff43392baff9dc754 ;;
        aarch64) sha=ce1d8583a588c1065afc6808ee2d80746d463228323281e625300b3c5df35491 ;;
        *) echo "no pinned ShellCheck for $arch" >&2; return 1 ;;
    esac
    dir="${RUNNER_TEMP:?}/shellcheck"
    asset="$dir/shellcheck-$SHELLCHECK_VERSION.linux.$arch.tar.xz"
    mkdir -p "$dir"
    for attempt in 1 2 3; do
        if curl -sSfL --retry 3 --retry-all-errors --retry-delay 5 --max-time 120 -o "$asset" \
                "https://github.com/koalaman/shellcheck/releases/download/$SHELLCHECK_VERSION/${asset##*/}" &&
            echo "$sha  $asset" | sha256sum -c --quiet - >&2; then
            tar -xJf "$asset" -C "$dir"
            echo "$dir/shellcheck-$SHELLCHECK_VERSION/shellcheck"
            return 0
        fi
        echo "ShellCheck download attempt $attempt of 3 failed" >&2
        if ((attempt < 3)); then sleep 5; fi
    done
    return 1
}

run_shellcheck() {
    local files=() file shellcheck=shellcheck
    while IFS= read -r -d '' file; do
        case "${file##*/}" in
            *.sh | *.bash | *.ksh | *.zsh | *.shlib | profile | .profile | suid_profile)
                files+=("$file") ;;
            .bashrc | bashrc | .bash_aliases | .bash_completion | .bash_login | .bash_logout)
                files+=("$file") ;;
            .bash_profile | bash_profile | .zlogin | zlogin | .zlogout | zlogout | .zprofile)
                files+=("$file") ;;
            zprofile | .zsenv | zsenv | .zshrc | zshrc) files+=("$file") ;;
            *.*) ;;
            *) if [ -x "$file" ] && head -n1 "$file" | grep -Eqs '^#! */[^ ]*/(env *)?[abk]*sh'; then
                   files+=("$file")
               fi ;;
        esac
    done < <(find docker -type f -print0)
    if [[ ${GITHUB_ACTIONS:-} == true ]]; then
        shellcheck=$(fetch_shellcheck) || return 1
    fi
    "$shellcheck" --severity=error "${files[@]}"
}

case "${1:-all}" in
    hadolint) run_hadolint ;;
    shellcheck) run_shellcheck ;;
    all) status=0; run_hadolint || status=1; run_shellcheck || status=1; exit "$status" ;;
    *) echo "usage: $0 [hadolint|shellcheck]" >&2; exit 2 ;;
esac
