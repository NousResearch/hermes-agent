"""Seed each eligible named profile lacking `.env` (update tail, every target 0.20.1-1.0.2).

Readers of the result: every later start's dotenv load of that profile, and every later sweep (which
skips a profile whose `.env` exists). From 0.22.6 the sweep no longer copies the root's secrets; a copy
made at an earlier target stays, as it stays after a real update (credentials.md dotenv-seed-profile).
"""

from pathlib import PurePath

from hermes_upgrade.passes.seed_profile_env_memory import PATH, State, outcome, pending_names, resolves

ROUTINE = "dotenv-seed-profile"


# Owner ruling F5=B: no contest between admissible eras; the target's sweep is taken as the release's.
# Original: needed exactly when the target's own sweep writes a file.
def pending(work: None, state: State) -> bool:
    return bool(pending_names(state.ctx, state.target, state.machine.platform))


# Later spans: see seed_profile_env_memory. Writes are staged in each profile's view; a copy keeps the
# source bytes but not its timestamps (the engine has no utime; deviation D6).
# Copied from hermes-agent v2026.8.3 hermes_cli/profiles.py:1229-1278; changes: staged writes, no utime
def run(work: None, state: State) -> None:
    platform = state.machine.platform
    failures = []
    root = PurePath(state.ctx.root.location())
    # D7: a held home stays byte-identical, also when another profile's link points into it.
    held = [PurePath(h.location()) for h in state.ctx.homes if h.id in state.ctx.held]
    for name in pending_names(state.ctx, state.target, platform):
        view = next(h for h in state.ctx.homes if h.profile == name)
        if not resolves(view, PATH):
            # The release's write fails with ELOOP; it prints and goes on (HI-12). The link stays.
            failures.append(f"{name}/.env: a link that cannot be resolved (a loop)")
            continue
        if view.info(PATH) is not None:  # an earlier alias in the sweep may have seeded it
            continue
        # Original: create() follows links but also creates parents and permits external writes.
        # Neither invent a parent the release requires nor export a profile seed outside the root.
        dest = PurePath(view.location(PATH))
        if not dest.is_relative_to(root):
            failures.append(f"{name}/.env: target outside the installation")
            continue
        if any(dest.is_relative_to(h) for h in held):
            failures.append(f"{name}/.env: target inside a held profile")
            continue
        if not state.ctx.root.is_dir(dest.parent.relative_to(root).as_posix()):
            failures.append(f"{name}/.env: missing target parent")
            continue
        result = outcome(state.ctx, name, state.target, platform)
        if result.image is None:
            failures.append(f"{name}/.env: could not read root .env")
            continue
        try:
            view.write_bytes(PATH, result.image.data)
            if result.image.mode is not None:
                view.chmod(PATH, result.image.mode)
        except OSError:
            view.discard(PATH)
            failures.append(f"{name}/.env: could not seed file")
    if failures:
        state.stop("seed-profile-env", "; ".join(failures))
