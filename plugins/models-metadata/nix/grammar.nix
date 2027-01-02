# Pin of the models-metadata spec the plugin's grammar table is generated from.
#
#   nix eval --raw --expr '(import ./nix/grammar.nix { }).outPath'
#
# prints the checkout; feed it to scripts/regenerate-grammar.sh with jq on PATH.
# The rev is the one recorded in the plugin README; fetchGit records its narHash
# on first fetch, so a moved tag cannot silently change the grammar.
{
  url ? "https://github.com/0xCopy/models-metadata",
  rev ? "9b7cc8abac8f537e6f471d5b907aa022e17393b4",
}:
builtins.fetchGit { inherit url rev; }
