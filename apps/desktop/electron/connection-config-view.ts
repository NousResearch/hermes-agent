/**
 * Sanitize the legacy v1 connection config into the renderer-facing shape.
 * Kept out of main.ts (which is under a FILE_LINES ratchet) and pure apart from
 * injected secret / probe dependencies so it unit-tests without Electron.
 */

import {
  connectionScopeKey,
  modeIsRemoteLike,
  normalizeSshConfig,
  normAuthMode,
  profileLauncher,
  savedProfileSsh,
  tokenPreview
} from './connection-config'
import { resolveRemoteTokenPlainText } from './hardening'

export interface ConnectionConfigViewDeps {
  decryptSecret: (secret: unknown) => string
  probeSecureTokenStorage: () => boolean
  remoteOauthConnected: (authMode: string, remoteUrl: string) => Promise<boolean>
}

interface ConnectionScope {
  block: any
  key: null | string
  scoped: any
}

function resolveConnectionScope(config: any, profile: null | string | undefined): ConnectionScope {
  const key = connectionScopeKey(profile)
  const scoped = key ? config.profiles?.[key] || null : null
  const block = key ? scoped || {} : config.remote || {}

  return { block, key, scoped }
}

interface ConnectionTarget {
  authMode: 'oauth' | 'proxy' | 'token'
  envOverride: boolean
  mode: 'cloud' | 'local' | 'remote' | 'ssh'
  remoteOauthConnected: boolean
  remoteToken: string
  remoteTokenPlainText: boolean
  remoteUrl: string
  savedSsh: any
  secureTokenStorage: boolean
  ssh: any
}

async function resolveConnectionTarget(
  config: any,
  scope: ConnectionScope,
  deps: ConnectionConfigViewDeps
): Promise<ConnectionTarget> {
  const { block, key, scoped } = scope
  const envUrl = key ? '' : process.env.HERMES_DESKTOP_REMOTE_URL
  const envOverride = Boolean(envUrl)
  const savedMode = key ? scoped?.mode : config.mode
  const ssh = savedMode === 'ssh' ? normalizeSshConfig(block) : null
  const savedSsh = savedMode === 'local' ? (key ? savedProfileSsh(config, key) : normalizeSshConfig(block)) : null
  const remoteToken = deps.decryptSecret(block.token)
  const authMode = normAuthMode(block.authMode)
  const remoteUrl = envOverride ? String(envUrl || '') : String(block.url || '')
  const mode = envOverride ? 'remote' : savedMode === 'ssh' ? 'ssh' : modeIsRemoteLike(savedMode) ? savedMode : 'local'

  // Whether the OS keyring (safeStorage) can encrypt the saved token. When
  // false the renderer knows to offer the plain-text opt-in in Settings →
  // Gateway. With keychain encryption opted out (the default) this reports
  // true WITHOUT touching safeStorage — probing is itself a keychain touch
  // that raises the macOS password dialog (see probeSecureTokenStorage).
  const secureTokenStorage = deps.probeSecureTokenStorage()

  // Whether the renderer should warn that the saved token sits in plain text.
  // resolveRemoteTokenPlainText keeps this silent while keychain encryption is
  // opted out (the default) — plain text is the chosen mode there, not a
  // degraded state — and fires only when the token is plain AND the machine
  // cannot secure it (see probeSecureTokenStorage). The env override supplies
  // its token from the environment, so it never reports as plain text here.
  const remoteTokenPlainText = resolveRemoteTokenPlainText({ envOverride, secureTokenStorage, token: block.token })
  const remoteOauthConnected = await deps.remoteOauthConnected(authMode, remoteUrl)

  return {
    authMode,
    envOverride,
    mode,
    remoteOauthConnected,
    remoteToken,
    remoteTokenPlainText,
    remoteUrl,
    savedSsh,
    secureTokenStorage,
    ssh
  }
}

function sshFields(ssh: any, savedSsh: any) {
  const target = ssh || savedSsh

  return {
    sshHost: target?.host || '',
    sshUser: target?.user || '',
    sshPort: target?.port || null,
    sshKeyPath: target?.keyPath || '',
    sshRemoteHermesPath: target?.remoteHermesPath || '',
    sshRemoteProfile: target?.remoteProfile || ''
  }
}

// With no `profile` this describes the global/default connection (the existing
// behavior); with a `profile` it describes that profile's per-profile remote
// override (or an empty "local/inherit" view when the profile has none).
export async function sanitizeConnectionConfig(
  config: any,
  profile: null | string | undefined,
  deps: ConnectionConfigViewDeps
) {
  const scope = resolveConnectionScope(config, profile)
  const target = await resolveConnectionTarget(config, scope, deps)
  const { key, block } = scope

  return {
    mode: target.mode,
    // Echo the scope back so the UI knows which profile (if any) this reflects.
    profile: key,
    remoteAuthMode: target.authMode,
    remoteOauthConnected: target.remoteOauthConnected,
    remoteUrl: target.remoteUrl,
    // The persisted Hermes Cloud org (slug/id) for a cloud connection, or '' for
    // remote/local. Lets Settings → Gateway reopen into the same org.
    cloudOrg: target.mode === 'cloud' ? String(block.org || '') : '',
    remoteTokenPreview: tokenPreview(target.remoteToken),
    remoteTokenSet: Boolean(target.remoteToken),
    // Whether the OS keyring can encrypt a token; drives the plain-text opt-in
    // affordance in Settings → Gateway on keyring-less Linux.
    secureTokenStorage: target.secureTokenStorage,
    // Whether the saved token is persisted in plain text while this machine
    // cannot secure it (drives the warning banner in Settings → Gateway).
    remoteTokenPlainText: target.remoteTokenPlainText,
    ...sshFields(target.ssh, target.savedSsh),
    // The env override only forces the global/primary connection; a per-profile
    // scope is never overridden by HERMES_DESKTOP_REMOTE_URL.
    envOverride: target.envOverride,
    launcher: profileLauncher(config, key)
  }
}
