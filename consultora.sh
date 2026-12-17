#!/usr/bin/env bash
# Abre a conversa com a consultora (ou repassa argumentos ao hermes):
#   ./consultora.sh                  conversa interativa
#   ./consultora.sh tools --summary  qualquer comando do hermes
# Roda o Hermes deste repositório com hermes_home/ e a partir da raiz (ADRs 0007 e 0009).
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python="$repo/consultora/.venv/bin/python"
if [ ! -x "$python" ]; then
    echo "Ambiente não encontrado. Rode ./setup-consultora.sh primeiro." >&2
    exit 1
fi
exec "$python" "$repo/consultora/hermes_local.py" "$@"
