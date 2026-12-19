# nix/languagePacks.nix — bundled locales plus the reviewed official pack data.
#
# The pin has one owner, plugin-catalog/hermes-language-packs.yaml, which the
# native bundles stage from too. Only `sha` and `repo` are read here, and only the
# official repository is ever fetched: a catalog naming another repo fails
# evaluation. builtins.fetchGit fetches exactly that commit (Git authenticates
# it, so there is no second hash to drift) and the resulting `rev` is asserted.
# scripts/bundles/language_packs.py then re-reads the catalog, refuses any other
# revision and applies the native build's data checks, writing only catalogs,
# manifest and license under locales/language-packs/ so every pack language
# renders offline from first use.
{
  lib,
  runCommand,
  # An interpreter with ruamel.yaml (the core venv).
  python,
  builderSrc,
}:
let
  officialRepo = "https://github.com/NousResearch/hermes-language-packs";
  entry = ../plugin-catalog/hermes-language-packs.yaml;
  lines = lib.splitString "\n" (builtins.readFile entry);
  # The single top-level `key:` line, which must match `pattern` in full.
  field =
    key: pattern:
    let
      candidates = lib.filter (lib.hasPrefix "${key}:") lines;
      match = builtins.match "${key}: ${pattern}" (lib.head candidates);
    in
    if lib.length candidates != 1 then
      throw "${toString entry} must have exactly one `${key}:` line"
    else if match == null then
      throw "${toString entry} `${key}:` must match ${pattern}"
    else
      lib.head match;
  sha = field "sha" "([0-9a-f]{40})";
  repo = field "repo" "(.*)";
  checkout =
    if repo != officialRepo then
      throw "${toString entry} repo must be ${officialRepo}, got ${repo}"
    else
      builtins.fetchGit {
        url = officialRepo;
        rev = sha;
        shallow = true;
      };
in
assert lib.assertMsg (checkout.rev == sha) "fetched language packs ${checkout.rev}, pinned ${sha}";
runCommand "hermes-locales" { } ''
  mkdir -p code/plugin-catalog
  cp -r ${lib.cleanSource ../locales} code/locales
  chmod -R u+w code
  cp ${entry} code/plugin-catalog/hermes-language-packs.yaml
  PYTHONPATH=${builderSrc} ${python}/bin/python3 -c '
  import sys
  from pathlib import Path
  from scripts.bundles.language_packs import LanguagePackError, stage_fetched_checkout
  try:
      pin = stage_fetched_checkout(Path(sys.argv[1]), Path(sys.argv[2]), revision=sys.argv[3])
  except (LanguagePackError, OSError) as exc:
      sys.exit(f"language packs: {exc}")
  print(f"staged {pin.sha} ({len(pin.locales)} locales, {pin.version})")
  ' code ${checkout} ${sha}
  cp -r code/locales $out
''
