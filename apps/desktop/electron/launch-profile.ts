import { existsSync, readFileSync } from 'node:fs'
import path from 'node:path'

import { createDesktopProfilePreferences, DESKTOP_PROFILE_NAME_RE } from './desktop-profile'
import { readLegacyActiveProfile } from './profile-migration'

/**
 * Profile from `--profile <name>` or `--profile=<name>`.
 *
 * Missing, empty, and invalid values are null so a launch without a usable
 * flag leaves the stored desktop profile alone. Names are trimmed and
 * lowercased to match the CLI's `-p` / `--profile` normalization.
 */
export function parseLaunchProfile(argv: readonly string[]): string | null {
  if (!Array.isArray(argv)) {
    return null
  }

  for (let index = 0; index < argv.length; index++) {
    const arg = argv[index]

    if (typeof arg !== 'string') {
      continue
    }

    if (arg === '--profile') {
      return normalizeLaunchProfile(argv[index + 1])
    }

    if (arg.startsWith('--profile=')) {
      return normalizeLaunchProfile(arg.slice('--profile='.length))
    }
  }

  return null
}

function normalizeLaunchProfile(raw: unknown): string | null {
  if (typeof raw !== 'string') {
    return null
  }

  const name = raw.trim().toLowerCase()

  return name && DESKTOP_PROFILE_NAME_RE.test(name) ? name : null
}

/**
 * Persist a launch-time profile before startHermes reads active-profile.json.
 * A missing or invalid flag does not call persist.
 */
export function applyLaunchProfileOverride(argv: readonly string[], persist: (name: string) => void): string | null {
  const name = parseLaunchProfile(argv)

  if (!name) {
    return null
  }

  persist(name)

  return name
}

/** `_under_gateway_supervisor` in `hermes_cli/main.py`: with any of these set, `hermes gateway ensure` without
 *  `--profile` runs the root home whatever `active_profile` says. A systemd desktop session hands its apps
 *  INVOCATION_ID. */
function ignoresSavedProfile(env: NodeJS.ProcessEnv): boolean {
  return (
    Boolean(env.HERMES_SUPERVISED_CHILD || env.HERMES_S6_SUPERVISED_CHILD || env.INVOCATION_ID) ||
    [env.HERMES_GATEWAY_EXTERNAL_SUPERVISOR, env.HERMES_GATEWAY_PROFILE_PIN].some(value =>
      ['1', 'on', 'true', 'yes'].includes((value ?? '').trim().toLowerCase())
    )
  )
}

/** The profile `hermes gateway ensure` runs without `--profile`. The name is as saved: not yet known to be valid. */
export function unnamedProfile(rootHome: string, env: NodeJS.ProcessEnv): string {
  try {
    return (
      (ignoresSavedProfile(env) ? '' : readFileSync(path.join(rootHome, 'active_profile'), 'utf8').trim()) || 'default'
    )
  } catch {
    return 'default'
  }
}

/**
 * The profile this launch opens, for code that runs before main does: `--profile`, then the saved desktop
 * choice (seeded from the CLI's on the first start), then the one the CLI runs without `--profile`.
 */
export function desktopLaunchProfile(
  argv: readonly string[],
  configPath: string,
  rootHome: string,
  env: NodeJS.ProcessEnv
): string {
  const seed = () =>
    existsSync(configPath)
      ? null
      : readLegacyActiveProfile(path.join(rootHome, 'active_profile'), readFileSync, name =>
          DESKTOP_PROFILE_NAME_RE.test(name)
        )

  return (
    parseLaunchProfile(argv) ??
    createDesktopProfilePreferences(configPath).readActive() ??
    seed() ??
    unnamedProfile(rootHome, env)
  )
}
