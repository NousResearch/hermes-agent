/**
 * Renderer-facing connection config for a window's active registry-scoped route.
 *
 * Electron owns the active route per webContents (`windowConnectionRoutes`) and
 * the v2 connections registry. The legacy `connection.json` read behind
 * `hermes:connection-config:get` can be stale/local while a window is booted on
 * a registry remote (e.g. an Auth proxy connection), so boot recovery must ask
 * what THIS window is actually pointed at. Pure apart from injected secret /
 * probe dependencies so it can be unit-tested without Electron.
 */

import { normalizeSshConfig, normAuthMode, tokenPreview } from './connection-config'
import type { RegistryConnection } from './connection-registry'
import { resolveRemoteTokenPlainText } from './hardening'
import type { WindowConnectionRoute } from './window-connection-route'

export interface WindowConnectionConfigDeps {
  decryptSecret: (secret: unknown) => string
  probeSecureTokenStorage: () => boolean
  remoteOauthConnected: (authMode: string, remoteUrl: string) => Promise<boolean>
}

export interface WindowConnectionConfig {
  cloudOrg: string
  connectionId: string
  connectionLabel: string
  envOverride: boolean
  launcher: null
  mode: 'cloud' | 'remote' | 'ssh'
  profile: null | string
  remoteAuthMode: 'oauth' | 'proxy' | 'token'
  remoteOauthConnected: boolean
  remoteTokenPlainText: boolean
  remoteTokenPreview: null | string
  remoteTokenSet: boolean
  remoteUrl: string
  secureTokenStorage: boolean
  sshHost: string
  sshKeyPath: string
  sshPort: null | number
  sshRemoteHermesPath: string
  sshRemoteProfile: string
  sshUser: string
}

function rowMode(row: RegistryConnection): 'cloud' | 'remote' | 'ssh' {
  if (row.kind === 'cloud') {
    return 'cloud'
  }

  return row.kind === 'ssh' ? 'ssh' : 'remote'
}

function rowSshFields(row: RegistryConnection) {
  const ssh =
    row.kind === 'ssh'
      ? normalizeSshConfig({
          host: row.host,
          keyPath: row.keyPath,
          mode: 'ssh',
          port: row.port,
          remoteHermesPath: row.remoteHermesPath,
          remoteProfile: row.remoteProfile,
          user: row.user
        })
      : null

  return {
    sshHost: ssh?.host || String(row.host || ''),
    sshKeyPath: ssh?.keyPath || String(row.keyPath || ''),
    sshPort: ssh?.port ?? (Number.isInteger(row.port) ? Number(row.port) : null),
    sshRemoteHermesPath: ssh?.remoteHermesPath || String(row.remoteHermesPath || ''),
    sshRemoteProfile: ssh?.remoteProfile || String(row.remoteProfile || ''),
    sshUser: ssh?.user || String(row.user || '')
  }
}

export async function registryWindowConnectionConfig(
  route: Pick<WindowConnectionRoute, 'connectionId' | 'profile' | 'registryScoped'> | null | undefined,
  registry: { connections?: readonly RegistryConnection[] } | null | undefined,
  deps: WindowConnectionConfigDeps
): Promise<null | WindowConnectionConfig> {
  if (!route?.registryScoped || !route.connectionId) {
    return null
  }

  const connections = Array.isArray(registry?.connections) ? registry.connections : []
  const row = connections.find(connection => connection.id === route.connectionId)

  if (!row || !row.kind || row.kind === 'local') {
    return null
  }

  const mode = rowMode(row)
  const authMode = normAuthMode(row.authMode)
  const remoteUrl = String(row.url || '')
  const secureTokenStorage = deps.probeSecureTokenStorage()
  const remoteToken = deps.decryptSecret(row.token)
  const remoteOauthConnected = await deps.remoteOauthConnected(authMode, remoteUrl)

  return {
    cloudOrg: row.kind === 'cloud' ? String(row.org || '') : '',
    connectionId: row.id,
    connectionLabel: row.label,
    envOverride: false,
    launcher: null,
    mode,
    profile: route.profile ?? null,
    remoteAuthMode: authMode,
    remoteOauthConnected,
    remoteTokenPlainText: resolveRemoteTokenPlainText({
      envOverride: false,
      secureTokenStorage,
      token: row.token
    }),
    remoteTokenPreview: tokenPreview(remoteToken),
    remoteTokenSet: Boolean(remoteToken),
    remoteUrl,
    secureTokenStorage,
    ...rowSshFields(row)
  }
}
