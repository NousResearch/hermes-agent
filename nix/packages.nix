# nix/packages.nix — Hermes Agent package built with uv2nix
{ inputs, ... }:
{
  perSystem =
    {
      pkgs,
      lib,
      inputs',
      ...
    }:
    let

      sandbox = pkgs.callPackage ./sandbox.nix { };

      # pm/lock.json translated into derivations — one per tool package
      # with an artifact for this system. The lockfile carries resolved
      # urls + hashes, so nix consumes it as pure data. callPackage adds
      # .override/.overrideDerivation to the returned SET; keep only the
      # real derivations.
      pmPackages = lib.filterAttrs (_: lib.isDerivation) (
        pkgs.callPackage ./pm-packages.nix { }
      );

      dirtyRevision = inputs.self.dirtyRev or null;
      # inputs.self.sourceInfo is a string (store path) in current Nix, not a
      # record. The metadata fields are available as top-level attributes on
      # inputs.self directly. A flake URL's requested ref is intentionally not
      # exposed as self.ref after Nix resolves it to an immutable source, so
      # branch is normally null for remote flakes. Preserve null rather than
      # inventing a sentinel that could be a real branch name.
      rev =
        inputs.self.rev or (if dirtyRevision != null then builtins.substring 0 40 dirtyRevision else null);
      rawRef = inputs.self.ref or null;
      branch = if rawRef != null then builtins.replaceStrings [ "refs/heads/" ] [ "" ] rawRef else null;
      dirty = dirtyRevision != null;
      lastModified = inputs.self.lastModified or null;
      lastModifiedDate = inputs.self.lastModifiedDate or null;
      # pyproject.toml intentionally keeps a placeholder version for source
      # installs. Nix sources do not retain .git metadata, so pass the flake
      # tag (or the source date for branch evaluations) to the install stamp.
      version =
        if rawRef != null && lib.hasPrefix "refs/tags/" rawRef then
          lib.removePrefix "refs/tags/" rawRef
        else if lastModifiedDate != null then
          let
            # lastModifiedDate is zero-padded as %Y%m%d%H%M%S, not ISO-8601.
            # Keep the fields as strings so values such as "01" remain valid.
            year = builtins.substring 0 4 lastModifiedDate;
            month = builtins.substring 4 2 lastModifiedDate;
            day = builtins.substring 6 2 lastModifiedDate;
          in "${year}.${month}.${day}"
        else
          "0.0.0";
      minimal = pkgs.callPackage ./hermes-agent.nix {
        inherit (inputs) uv2nix pyproject-nix pyproject-build-systems;
        # Passed explicitly so `override (prev: ...)` sees it: a function form that appends to
        # `prev.extraDependencyGroups` worked before the shipped groups moved to
        # defaultDependencyGroups, and an argument default never lands in `prev`.
        extraDependencyGroups = [ ];
        inherit pmPackages;
        inherit
          version
          rev
          branch
          dirty
          lastModified
          lastModifiedDate
          ;
      };

      # All platform-portable optional integrations pre-built. These are the
      # variant's own groups, not the user's extras, so an
      # `.override { extraDependencyGroups = ...; }` adds to them.
      full = minimal.override {
        defaultDependencyGroups = [
          "anthropic"
          "azure-identity"
          "bedrock"
          "daytona"
          "edge-tts"
          "exa"
          "fal"
          "feishu"
          "firecrawl"
          "messaging"
          "modal"
          "parallel-web"
          "tts-premium"
          "vercel"
          "voice"
          "whisper"
        ]
        # matrix is Linux-only (oqs/liboqs lacks aarch64-darwin wheels).
        ++ lib.optionals pkgs.stdenv.hostPlatform.isLinux [ "matrix" "matrix-e2ee" ];
      };
    in
    {
      packages = {
        node-gyp =
          (pkgs.callPackage ./lib.nix {
            inherit pmPackages;
          }).node-gyp;
        default = full;

        inherit sandbox;

        inherit minimal;

        # Ships discord.py + python-telegram-bot + slack-sdk so a plain
        # `nix profile install .#messaging` connects to Discord/Telegram/Slack
        # on first run — lazy-install can't write to the read-only /nix/store.
        messaging = minimal.override {
          defaultDependencyGroups = [ "messaging" ];
        };

        tui = full.hermesTui;
        web = full.hermesWeb;
        webapp = full.hermesWebapp;
        desktop = full.hermesDesktop;

        # The fixed-output pnpm store every frontend installs from; its hash
        # lives in nix/pnpm-deps-hash (`nix run .#update-pnpm-lockfile`).
        pnpm-deps = full.hermesNpmLib.pnpmDeps;
        update-pnpm-lockfile = full.hermesNpmLib.updatePnpmLockfile;
      }
      # Every pm lockfile tool as its own installable derivation:
      # `nix build .#pm-ripgrep`, `nix build .#pm-gh`, ...
      // lib.mapAttrs' (name: drv: lib.nameValuePair "pm-${name}" drv) pmPackages;
    };
}
