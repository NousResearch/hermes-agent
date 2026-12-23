import { createHash, randomUUID } from 'node:crypto'

import { isLightVariant } from './install-stamp'

const featureFlags = {
  /** Local-models GUI surfaces (settings pane, pickers, statusbar, tips). */
  localModels: ({ argv }) =>
    process.platform === 'win32' ||
    process.platform === 'darwin' ||
    (process.platform === 'linux' && (process.arch === 'x64' || process.arch === 'arm64')) ||
    argv.includes('--local')
} satisfies Record<string, (args: FeatureFlagInput) => boolean>

export type FeatureFlags = { [K in keyof typeof featureFlags]: boolean }

/** Desktop's SSH connections attach to the remote host's own gateway (`hermes gateway attach`,
 *  ssh-gateway-attach.ts) instead of starting a private `serve --isolated` there. On unless the
 *  launch argv carries `--no-ssh-gateway-attach`; main reads it once at startup. */
export function sshGatewayAttachEnabled(argv: readonly string[]): boolean {
  return !argv.includes('--no-ssh-gateway-attach')
}

/** A canary tag: canary.<UTC stamp>-vX.Y.Z (hermes_cli/update_channel.py _CANARY_TAG_RE). */
export function isCanaryTag(tag: string | null | undefined): boolean {
  return /^canary\.20\d{6}T\d{6}Z-v\d+\.\d+\.\d+$/.test(tag || '')
}

/** The version a release identity tag carries: X.Y.Z, or X.Y.Z+canary.<stamp> /
 * X.Y.Z+commit.<stamp> for a canary or commit build (hermes_cli/update_channel.py release_version).
 * Never strip a leading `v`: canary and commit tags start with their kind. */
export function releaseTagVersion(tag: string | null | undefined): string | null {
  const match = /^(?:(canary|commit)\.(20\d{6}T\d{6}Z)-)?v(\d+\.\d+\.\d+)$/.exec(tag || '')

  if (!match) {
    return null
  }

  return match[1] ? `${match[3]}+${match[1]}.${match[2]}` : match[3]
}

export interface FeatureFlagInput {
  /** desktop launch flags */
  argv: readonly string[]
  /** Whether this artifact is a canary-channel build. */
  canary: boolean
}

export function resolveFeatureFlags(input: FeatureFlagInput): FeatureFlags {
  return Object.fromEntries(Object.entries(featureFlags).map(([k, v]) => [k, v(input)])) as FeatureFlags
}

/** This main process's identity: every window of one launch reads the same id, a relaunch mints a
 *  new one. The renderer keys per-launch choices on it (the redesign's rotating artwork). */
const LAUNCH_ID = randomUUID()

/** Secret-free descriptor of the remote primary a main window will dial, resolved before first paint. */
export interface RemoteLaunchTarget {
  /** Registry connection id when bound to a saved entry, else null (global/profile/env). */
  connectionId: null | string
  /** Normalized remote base URL for url/cloud; empty for ssh (whose loopback tunnel port rotates). */
  baseUrl: string
  remoteKind: 'cloud' | 'ssh' | 'url'
  authMode: 'oauth' | 'ssh' | 'token'
  /** SSH destination (`user@host`) when remoteKind === 'ssh'. */
  remoteHost?: string
  /** Non-default SSH port (omitted for 22) when remoteKind === 'ssh'. */
  sshPort?: number
  /** Target agent profile name (e.g. 'default'). */
  profile: string
  /** Domain-separated SHA-256 digest of the bound credential/account; never a raw secret. */
  identityFingerprint: string
  isCloud?: boolean
}

/** Compute a non-secret, domain-separated fingerprint binding saved launch state to one credential/identity. */
export function remoteLaunchIdentityFingerprint(
  kind: 'oauth' | 'ssh' | 'token',
  parts: readonly string[]
): string {
  const hash = createHash('sha256')
  hash.update(`hermes-desktop-launch-id-v1\0${kind}`)

  for (const part of parts) {
    hash.update('\0')
    hash.update(String(part.length))
    hash.update(':')
    hash.update(part)
  }

  return `${kind}:${hash.digest('hex').slice(0, 32)}`
}

export interface LaunchFacts extends FeatureFlags {
  assumeFreshInstall: boolean
  launchId: string
  /** The profile this machine serves the window's first connection as; null when that is elsewhere. */
  localProfile: null | string
  remoteOnlyBackend: boolean
  /** The remote primary this window will dial when credentials are already stored; null otherwise. */
  remoteLaunch: null | RemoteLaunchTarget
}

/** What `hermes:feature-flags` answers each window's preload before its first paint. */
export function resolveLaunchFacts(
  input: FeatureFlagInput & { localProfile?: null | string; packaged: boolean; remoteLaunch?: null | RemoteLaunchTarget }
): LaunchFacts {
  const remoteOnlyBackend = isLightVariant()

  return {
    ...resolveFeatureFlags(input),
    remoteOnlyBackend,
    // Dev-only: `--fresh-install` makes onboarding treat this launch as a fresh install.
    assumeFreshInstall: !input.packaged && input.argv.includes('--fresh-install'),
    launchId: LAUNCH_ID,
    localProfile: remoteOnlyBackend ? null : (input.localProfile ?? null),
    remoteLaunch: input.remoteLaunch ?? null
  }
}
