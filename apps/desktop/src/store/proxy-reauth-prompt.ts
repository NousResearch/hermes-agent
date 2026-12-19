import { isGatewayReauthRequired } from '@hermes/shared'
import { atom } from 'nanostores'

import { isRemoteReauthError } from '@/components/boot-failure-reauth'
import type { DesktopConnectionConfig, DesktopConnectionsRegistry, DesktopRegistryConnection } from '@/global'
import { translateNow } from '@/i18n'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { clearTimer, parksUntilSignIn, type Secondary } from '@/store/gateway-socket-entry'
import { notifyError, RECOVERY_ACTIONS } from '@/store/notifications'

export interface ProxyReauthPrompt {
  config: DesktopConnectionConfig
  error: string
}

/** A secondary proxy connection that needs a fresh sign-in, shown as a modal prompt. */
export const $proxyReauthPrompt = atom<ProxyReauthPrompt | null>(null)

let promptSeq = 0

function errorText(error: unknown): string {
  return error instanceof Error ? error.message : error == null ? '' : String(error)
}

function looksReauthShaped(error: unknown): boolean {
  const message = errorText(error)

  return isGatewayReauthRequired(error) || isRemoteReauthError(message) || message.toLowerCase().includes('401:')
}

/** Renderer-facing connection config for a registry remote/cloud Auth proxy row. */
export function proxyReauthConfigFromRow(
  row: DesktopRegistryConnection | null | undefined
): DesktopConnectionConfig | null {
  if (!row || (row.kind !== 'remote' && row.kind !== 'cloud') || row.authMode !== 'proxy') {
    return null
  }

  const remoteUrl = String(row.url || '')

  if (!remoteUrl) {
    return null
  }

  return {
    cloudOrg: row.kind === 'cloud' ? String(row.org || '') : '',
    connectionId: row.id,
    connectionLabel: row.label,
    envOverride: false,
    mode: row.kind === 'cloud' ? 'cloud' : 'remote',
    profile: null,
    remoteAuthMode: 'proxy',
    remoteOauthConnected: false,
    remoteTokenPlainText: false,
    remoteTokenPreview: null,
    remoteTokenSet: Boolean(row.tokenSet),
    remoteUrl,
    secureTokenStorage: false,
    sshHost: '',
    sshKeyPath: '',
    sshPort: null,
    sshRemoteHermesPath: '',
    sshRemoteProfile: '',
    sshUser: ''
  }
}

/** The proxy config for a registry connection id, when it is a remote/cloud Auth proxy row. */
export function proxyReauthConfigFor(connectionId: null | string | undefined): DesktopConnectionConfig | null {
  const id = String(connectionId ?? '').trim()

  if (!id) {
    return null
  }

  return proxyReauthConfigFromRow($connectionsRegistry.get()?.connections.find(connection => connection.id === id))
}

function promptForRow(row: DesktopRegistryConnection | null | undefined, error: unknown): ProxyReauthPrompt | null {
  const config = proxyReauthConfigFromRow(row)

  if (!config) {
    return null
  }

  // The registry row does not carry liveness; classify the error as reauth-shaped
  // (expired session / proxy rejection / structured reauth flag), never as a
  // disconnected proxy's transient transport failure.
  if (!looksReauthShaped(error)) {
    return null
  }

  return { config, error: errorText(error) }
}

function showProxyReauthPrompt(prompt: ProxyReauthPrompt): void {
  promptSeq += 1
  $proxyReauthPrompt.set(prompt)
}

export function dismissProxyReauthPrompt(): void {
  promptSeq += 1
  $proxyReauthPrompt.set(null)
}

async function promptFromWindowRegistry(connectionId: string, error: unknown, seq: number): Promise<void> {
  const list = typeof window === 'undefined' ? undefined : window.hermesDesktop?.connections?.list

  if (typeof list !== 'function') {
    return
  }

  let registry: DesktopConnectionsRegistry | null = null

  try {
    registry = await list()
  } catch {
    return
  }

  if (seq !== promptSeq) {
    return
  }

  const prompt = promptForRow(
    registry?.connections.find(connection => connection.id === connectionId),
    error
  )

  if (prompt) {
    showProxyReauthPrompt(prompt)
  }
}

/**
 * Show the reauth prompt for a secondary Auth proxy connection whose dial failed
 * with a reauth-shaped error. Re-prompts even when a prior prompt is already set
 * (a dismissed popup reopens on the next failed attempt). Resolves the registry
 * row lazily when the renderer cache has not loaded yet.
 */
export function promptProxyReauth(error: unknown, connectionId: null | string | undefined): void {
  const id = String(connectionId ?? '').trim()

  if (!id || !looksReauthShaped(error)) {
    return
  }

  const row = $connectionsRegistry.get()?.connections.find(connection => connection.id === id)

  if (row) {
    const prompt = promptForRow(row, error)

    if (prompt) {
      showProxyReauthPrompt(prompt)
    }

    return
  }

  const seq = ++promptSeq

  void promptFromWindowRegistry(id, error, seq)
}

/**
 * Note a secondary dial failure: prompt when it is a proxy reauth, and park
 * the scope until the user's explicit open when sign-in is the only way out.
 */
export function recordSecondaryReauth(
  failures: Map<string, { connectionId: null | string; error: Error }>,
  entry: Secondary,
  error: unknown,
  current: boolean
): void {
  promptProxyReauth(error, entry.connectionId)

  if (current && parksUntilSignIn(error)) {
    failures.set(entry.scope, { connectionId: entry.connectionId, error })
    entry.wantOpen = false
    clearTimer(entry)
  }
}

/**
 * Toast for a secondary whose reconnect ladder hit confirmed reauth: an Auth
 * proxy row gets a direct fast sign-in action; other connections keep the
 * existing Settings → Machines action.
 */
export function notifySecondaryReauth(error: unknown, connectionId: null | string | undefined): void {
  const config = proxyReauthConfigFor(connectionId)
  const title = translateNow('boot.errors.gatewaySignInRequired')

  if (config) {
    notifyError(error, title, {
      action: {
        label: translateNow('boot.errors.signInAgain'),
        onClick: () => {
          void import('@/components/boot-failure-proxy-signin').then(({ fastProxySignInFromNotification }) =>
            fastProxySignInFromNotification(config)
          )
        }
      }
    })

    return
  }

  notifyError(error, title, { action: RECOVERY_ACTIONS.openGateways() })
}
