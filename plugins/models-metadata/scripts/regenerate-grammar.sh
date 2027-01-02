#!/usr/bin/env bash
# Regenerate grammar.v0.paths.tsv from the pinned models-metadata spec.
#
#   scripts/regenerate-grammar.sh [SPEC_DIR]
#
# SPEC_DIR defaults to the checkout pinned by nix/grammar.nix (requires nix);
# pass a local models-metadata checkout to skip the fetch. Needs jq, as the
# upstream scripts/grammar.sh is jq-only.
set -euo pipefail

rev=9b7cc8abac8f537e6f471d5b907aa022e17393b4
url=https://github.com/0xCopy/models-metadata
here=$(cd "$(dirname "$0")/.." && pwd)

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

if [ "$#" -gt 0 ]; then
  spec=$1
else
  spec=""
  if command -v nix >/dev/null 2>&1; then
    spec=$(nix eval --raw --expr "(import $here/nix/grammar.nix { }).outPath" 2>/dev/null || true)
  fi
  if [ -z "$spec" ] || [ ! -d "$spec" ]; then
    git clone -q --no-checkout "$url" "$tmp/spec"
    git -C "$tmp/spec" checkout -q "$rev"
    spec=$tmp/spec
  fi
fi

( cd "$spec" && bash scripts/grammar.sh "$tmp/grammar.v0.json" )
cp "$tmp/grammar.v0.paths.tsv" "$here/grammar.v0.paths.tsv"
echo "wrote $here/grammar.v0.paths.tsv ($(wc -l < "$here/grammar.v0.paths.tsv" | tr -d ' ') paths)"
