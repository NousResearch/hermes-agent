// Profile ids that cross into backend/TUI spawn argv must be non-empty
// PROFILE_ID_RE slugs. Anything else (a numeric roster/DB id, an empty string,
// a display label with spaces) must never reach `--profile <value>`: the CLI's
// normalize_profile_name used to str()-coerce non-strings, bootstrapping a
// phantom `profiles/0/` directory with state.db and SOUL.md but no config.yaml
// (#88842). This module mirrors the CLI's normalize semantics (trim +
// case-fold + slug test) without pulling desktop-profile's fs/path imports
// into the pure spawn-arg builders that need it.

// Relative, not `@hermes/shared/profile-id`: esbuild bundles electron/ without tsconfig paths.
import { PROFILE_ID_ARG_RE } from '../../shared/src/profile-id'

/**
 * A profile value safe to pin via `--profile <name>`, normalized the way the
 * CLI would normalize it; `null` when the value must not cross into argv.
 */
export function backendProfileArg(profile: unknown): string | null {
  if (typeof profile !== 'string') {
    return null
  }

  const name = profile.trim().toLowerCase()

  if (!name) {
    return null
  }

  // `default` is the RE-legal alias for ~/.hermes itself; every other id is a slug.
  return name === 'default' || PROFILE_ID_ARG_RE.test(name) ? name : null
}

/**
 * Refuse a named profile that cannot be pinned via `--profile <name>` before a
 * child process is started for it. A blank value is a start without the flag
 * and passes.
 */
export function assertBackendProfileArg(profile: unknown): void {
  if (profile !== null && profile !== undefined && String(profile).trim() && backendProfileArg(profile) === null) {
    throw new Error('Invalid profile name.')
  }
}
