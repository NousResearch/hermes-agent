{
  description = "models-metadata grammar table for the Hermes models_metadata plugin";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    models-metadata = {
      url = "github:0xCopy/models-metadata/9b7cc8abac8f537e6f471d5b907aa022e17393b4";
      flake = false;
    };
  };

  outputs = { self, nixpkgs, models-metadata }:
    let
      systems = [ "aarch64-darwin" "x86_64-darwin" "aarch64-linux" "x86_64-linux" ];
      forAllSystems = f: nixpkgs.lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});
    in {
      packages = forAllSystems (pkgs: rec {
        default = grammar;
        grammar = pkgs.runCommand "models-metadata-grammar" {
          nativeBuildInputs = [ pkgs.bash pkgs.jq ];
        } ''
          cp -r ${models-metadata} src
          chmod -R u+w src
          cd src
          tmp=$(mktemp -d)
          bash scripts/grammar.sh "$tmp/grammar.v0.json"
          mkdir -p $out
          cp "$tmp/grammar.v0.paths.tsv" $out/grammar.v0.paths.tsv
        '';
      });
    };
}
