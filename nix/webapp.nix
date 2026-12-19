# The Webapp: the Desktop renderer built for a browser. pnpmConfigHook has
# already installed the locked workspace (without lifecycle scripts, so no
# native module and no Electron binary), so it compiles there, with no
# private workspace.
{ hermesNpmLib, ... }:
hermesNpmLib.buildPnpmPackage {
  dirs = [
    "apps/desktop"
    "apps/shared"
    "apps/docs/public/img/catalog"
    "scripts/build/webapp.mjs"
    "scripts/build/startup-chunks.mjs"
    "scripts/build/node-deps.mjs"
    "scripts/build/node-deps-lock.mjs"
    "scripts/build/node-deps-heartbeat.mjs"
    "scripts/build/node-deps-watcher.mjs"
    "scripts/build/node-deps-relay.mjs"
    "scripts/build/freshness.mjs"
    "scripts/build/frontend-common.mjs"
    "scripts/build/react-compiler-cache.mjs"
    "scripts/build/react-compiler-worker.mjs"
    "scripts/build/direct-icon-imports.mjs"
  ];
  pname = "hermes-webapp";

  doCheck = false;

  buildPhase = ''
    runHook preBuild
    node --input-type=module -e '
      import { buildWebapp } from "./scripts/build/webapp.mjs"
      await buildWebapp({ source: process.cwd(), workspace: process.cwd(), out: `''${process.env.TMPDIR}/webapp-product` })
    '
    runHook postBuild
  '';

  installPhase = ''
    runHook preInstall
    mkdir -p $out
    cp -r "$TMPDIR/webapp-product/." $out/
    runHook postInstall
  '';
}
