#!/usr/bin/env bash
# Setup da Consultora de Cardápio (Linux e macOS). Rode uma vez, da raiz do repositório:
#   ./setup-consultora.sh
# Depois preencha as chaves em hermes_home/.env e converse com: ./consultora.sh
#
# O que faz (ADRs 0002, 0007 e 0010):
#   1. prepara o ambiente do Hermes deste repositório, com HERMES_HOME em hermes_home/
#      e as ferramentas baixadas fora do repositório;
#   2. instala as dependências do servidor MCP em consultora/.venv, pelo uv.lock;
#   3. cria hermes_home/.env a partir do exemplo e grava nele os caminhos absolutos.
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
consultora="$repo/consultora"
hermes_home="$repo/hermes_home"
runtime="${HERMES_RUNTIME_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/consultora-cardapio/runtime}"

export HERMES_HOME="$hermes_home"
export HERMES_RUNTIME_DIR="$runtime"
mkdir -p "$runtime"

echo "1/3 Ambiente do Hermes (a primeira vez leva alguns minutos)..."
"$repo/setup-hermes.sh" --runtime-only

echo "2/3 Dependências do servidor MCP..."
uv_dir="$(find "$runtime" -maxdepth 1 -type d -name 'uv-*' | sort | tail -n 1)"
if [ -z "$uv_dir" ]; then
    echo "O uv do Hermes não foi encontrado em $runtime." >&2
    exit 1
fi
"$uv_dir/uv" sync --project "$consultora" --frozen

echo "3/3 Arquivo de ambiente..."
env_file="$hermes_home/.env"
[ -f "$env_file" ] || cp "$hermes_home/.env.example" "$env_file"
tmp="$(mktemp)"
grep -v -E '^(CONSULTORA_DIR|CONSULTORA_PYTHON|ESTADO_PATH|DESPENSA_XLSX)=' "$env_file" > "$tmp" || true
{
    echo "CONSULTORA_DIR=$consultora"
    echo "CONSULTORA_PYTHON=$consultora/.venv/bin/python"
    echo "ESTADO_PATH=$consultora/var/estado.json"
    echo "DESPENSA_XLSX=$repo/docs/despensa_dona_maria.xlsx"
} >> "$tmp"
mv "$tmp" "$env_file"

echo
echo "Pronto."
echo "  1. Preencha OPENAI_API_KEY (e TAVILY_API_KEY) em $env_file"
echo "  2. Converse com a consultora:  ./consultora.sh"
