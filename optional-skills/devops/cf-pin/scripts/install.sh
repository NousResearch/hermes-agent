#!/usr/bin/env bash
# cf-pin installer - puts `cf-pin` on your PATH and installs its two dependencies.
set -euo pipefail

SKILL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN_DIR="${HOME}/.local/bin"
OS="$(uname -s)"

say() { printf '  %-12s %s\n' "$1" "$2"; }

mkdir -p "$BIN_DIR"

if ! command -v npm >/dev/null 2>&1; then
  echo "error: npm not found. Install Node.js 20+ first (https://nodejs.org)." >&2
  exit 1
fi
say npm "$(npm --version)"

if command -v cf >/dev/null 2>&1; then
  say cf "$(cf --version 2>/dev/null | head -1)"
else
  say cf "installing ..."
  npm install --global cf >/dev/null 2>&1
  say cf "$(cf --version 2>/dev/null | head -1)"
fi

if command -v cloudflared >/dev/null 2>&1; then
  say cloudflared "$(cloudflared --version | awk '{print $3}')"
elif [ -x "${BIN_DIR}/cloudflared" ]; then
  say cloudflared "$(${BIN_DIR}/cloudflared --version | awk '{print $3}')"
else
  say cloudflared "downloading ..."
  case "$OS" in
    Linux)
      curl -fsSL -o "${BIN_DIR}/cloudflared" \
        https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64
      chmod +x "${BIN_DIR}/cloudflared"
      ;;
    Darwin)
      tmp="$(mktemp -d)"
      curl -fsSL -o "${tmp}/cloudflared.tgz" \
        https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-darwin-amd64.tgz
      tar -xzf "${tmp}/cloudflared.tgz" -C "${tmp}"
      mv "${tmp}/cloudflared" "${BIN_DIR}/cloudflared"
      chmod +x "${BIN_DIR}/cloudflared"
      rm -rf "${tmp}"
      ;;
    *)
      echo "error: unsupported OS ${OS}; download cloudflared manually." >&2
      exit 1
      ;;
  esac
  say cloudflared "$(${BIN_DIR}/cloudflared --version | awk '{print $3}')"
fi

chmod +x "${SKILL_DIR}/scripts/cf-pin"
ln -sf "${SKILL_DIR}/scripts/cf-pin" "${BIN_DIR}/cf-pin"

case ":${PATH}:" in
  *":${BIN_DIR}:"*) ;;
  *) echo
     echo "  note: ${BIN_DIR} is not on your PATH. Add this to your shell profile:"
     echo "        export PATH=\"\$HOME/.local/bin:\$PATH\""
     ;;
esac

echo
echo "installed. try:  cf-pin init"
