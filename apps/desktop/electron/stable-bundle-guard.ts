/**
 * Stable bundled Desktop eligibility and stamp-version helpers.
 *
 * Shared by macOS upgrade-in-place, Linux AppImage upgrade/downgrade guards,
 * CLI link downgrade protection, and source-to-bundle migration.
 *
 * Channel isolation invariant: Canary (`hermes-canary`), commit builds
 * (`hermes-<short-sha>`), custom channel builds, Light, bootstrap/source,
 * Nix, Docker, APT, dev, and automated/CI launches NEVER qualify.
 */
import fs from 'node:fs'
import path from 'node:path'

import { packagedReleaseChannel } from './app-version'
import { releaseTagVersion } from './feature-flags'
import type { InstallStamp } from './install-stamp'

function isTruthyEnv(value: string | undefined): boolean {
  const normalized = String(value ?? '')
    .trim()
    .toLowerCase()

  return (
    normalized !== '' && normalized !== '0' && normalized !== 'false' && normalized !== 'no' && normalized !== 'off'
  )
}

export function isAutomatedDesktopLaunch(env: NodeJS.ProcessEnv, argv: readonly string[]): boolean {
  if (
    isTruthyEnv(env.CI) ||
    isTruthyEnv(env.GITHUB_ACTIONS) ||
    isTruthyEnv(env.HERMES_DESKTOP_SKIP_QUIT_CONFIRM) ||
    Boolean(env.HERMES_DESKTOP_USER_DATA_DIR?.trim())
  ) {
    return true
  }

  return argv.some(arg => arg === '--remote-debugging-port' || arg.startsWith('--remote-debugging-port='))
}

const STABLE_UPDATE_MECHANISMS = new Set<InstallStamp['updateMechanism']>([
  'electron-updater',
  'app-installer',
  'microsoft-store'
])

const EXCLUDED_STAMP_SOURCES = new Set<NonNullable<InstallStamp['source']>>([
  'commit-build',
  'channel-build',
  'nix',
  'docker',
  'fallback'
])

const STABLE_CLI_NAME_RE = /^hermes(?:\.exe)?$/i
const STABLE_RELEASE_TAG_RE = /^v(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$/

function cliNameIsStable(
  stamp: Readonly<Partial<Pick<InstallStamp, 'runtime'>>> | null | undefined,
  explicitCliName?: string
): boolean {
  const candidate =
    explicitCliName ?? (stamp?.runtime?.commands?.hermes ? path.basename(stamp.runtime.commands.hermes) : null)

  return candidate === null ? true : STABLE_CLI_NAME_RE.test(candidate)
}

/**
 * True ONLY when *stamp* proves a Stable bundled Desktop release artifact
 * (macOS DMG/ZIP, Windows sideload MSIX or Microsoft Store MSIX, Linux AppImage).
 */
export function isStableBundledStamp(
  stamp:
    | Readonly<
        Partial<
          Pick<
            InstallStamp,
            'payload' | 'distribution' | 'source' | 'updateMechanism' | 'tag' | 'channelBuild' | 'runtime'
          >
        >
      >
    | null
    | undefined,
  explicitCliName?: string
): boolean {
  if (!stamp) {
    return false
  }

  if (stamp.payload !== 'bundled') {
    return false
  }

  if (stamp.distribution !== 'desktop-app') {
    return false
  }

  if (stamp.channelBuild) {
    return false
  }

  if (stamp.source && EXCLUDED_STAMP_SOURCES.has(stamp.source)) {
    return false
  }

  if (!stamp.updateMechanism || !STABLE_UPDATE_MECHANISMS.has(stamp.updateMechanism)) {
    return false
  }

  if (packagedReleaseChannel(stamp as Readonly<InstallStamp>) !== 'stable') {
    return false
  }

  if (!stamp.tag || !STABLE_RELEASE_TAG_RE.test(stamp.tag.trim())) {
    return false
  }

  return cliNameIsStable(stamp, explicitCliName)
}

export interface StableBundledDesktopContext {
  isPackaged: boolean
  stamp: Readonly<InstallStamp> | null
  env?: NodeJS.ProcessEnv
  argv?: readonly string[]
  cliName?: string
}

/**
 * Runtime admission gate for Stable bundled migration and direct-download
 * upgrade-in-place flows. Excludes dev runs, CI/Playwright automation, and
 * every non-Stable channel or steward.
 */
export function isStableBundledDesktop({
  isPackaged,
  stamp,
  env = process.env,
  argv = process.argv,
  cliName
}: StableBundledDesktopContext): boolean {
  if (!isPackaged) {
    return false
  }

  if (isAutomatedDesktopLaunch(env, argv)) {
    return false
  }

  return isStableBundledStamp(stamp, cliName)
}

/**
 * Extract an orderable SemVer version string from an install stamp (stripping a
 * leading `v` on release tags), falling back to *fallbackVersion* when provided.
 */
export function bundleStampVersion(
  stamp: Readonly<Partial<Pick<InstallStamp, 'tag' | 'displayVersion' | 'baseVersion'>>> | null | undefined,
  fallbackVersion?: string | null
): string | null {
  const candidates: Array<string | null | undefined> = [
    releaseTagVersion(stamp?.tag),
    stamp?.tag ? stamp.tag.replace(/^v(?=\d)/i, '') : null,
    stamp?.displayVersion,
    stamp?.baseVersion,
    fallbackVersion
  ]

  for (const raw of candidates) {
    const trimmed = typeof raw === 'string' ? raw.trim() : ''

    if (trimmed && trimmed !== '0.0.0' && trimmed !== 'v0.0.0') {
      return trimmed.replace(/^v(?=\d)/i, '')
    }
  }

  return null
}

/**
 * Read `install-stamp.json` from a bundled payload directory (`<build>/agent-payload`
 * or `<resources>/agent-payload`), returning null when absent or unreadable.
 */
export function readPayloadInstallStamp(
  payloadRoot: string,
  readFile: (file: string, encoding: BufferEncoding) => string = (file, encoding) => fs.readFileSync(file, encoding)
): Readonly<InstallStamp> | null {
  const candidates = [
    path.join(payloadRoot, 'hermes-agent', 'install-stamp.json'),
    path.join(payloadRoot, 'repo', 'install-stamp.json'),
    path.join(path.dirname(payloadRoot), 'install-stamp.json')
  ]

  for (const candidate of candidates) {
    try {
      const parsed = JSON.parse(readFile(candidate, 'utf8')) as InstallStamp | null

      if (parsed && typeof parsed === 'object' && 'payload' in parsed) {
        return parsed
      }
    } catch {
      // Try next standard location.
    }
  }

  return null
}
