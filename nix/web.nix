# Dashboard compilation consumes prepared icons; no npm lifecycle preparation.
{ hermesNpmLib, generatedIcons, ... }:
hermesNpmLib.buildPnpmPackage {
  dirs = [
    "web"
    "apps/shared"
    "scripts/build/web.mjs"
    "scripts/build/run-tsrs.mjs"
    "scripts/build/freshness.mjs"
    "scripts/build/frontend-common.mjs"
    "scripts/build/react-compiler-cache.mjs"
    "scripts/build/react-compiler-worker.mjs"
    "scripts/build/direct-icon-imports.mjs"
  ];

  doCheck = false;

  buildPhase = ''
    runHook preBuild
    node scripts/build/web.mjs --source "$PWD" --icons ${generatedIcons} --out "$TMPDIR/web-product" --no-typecheck
    runHook postBuild
  '';

  installPhase = ''
    runHook preInstall
    mkdir -p $out
    cp -r "$TMPDIR/web-product/." $out/
    runHook postInstall
  '';
}
