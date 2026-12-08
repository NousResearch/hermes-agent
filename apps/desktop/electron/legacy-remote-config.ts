import { normalizeRemoteBaseUrl } from './connection-config'
import {
  connectionIdForPendingLogin,
  type ConnectionRegistry,
  reconcileAppliedGlobalConnection
} from './connection-registry'
import {
  type RemoteGatewayTunnelConfig,
  remoteGatewayTunnelFields,
  remoteGatewayTunnelLoginSource,
  type TunnelSource
} from './remote-gateway-tunnel'

interface TunnelFields {
  sshTunnel?: RemoteGatewayTunnelConfig
}

export function legacyRemoteTunnelFields(
  kind: 'cloud' | 'remote',
  url: unknown,
  incoming: unknown,
  existing?: RemoteGatewayTunnelConfig
): TunnelFields {
  if (incoming === null) {
    return {}
  }

  return remoteGatewayTunnelFields(kind, url, incoming === undefined ? existing : incoming)
}

export function legacyRemoteTunnelFieldsForMode(
  mode: unknown,
  url: unknown,
  incoming: unknown,
  existing?: RemoteGatewayTunnelConfig
): TunnelFields {
  if (mode === 'cloud' && incoming) {
    // An explicit tunnel on Cloud is rejected the same way the registry rejects it.
    return legacyRemoteTunnelFields('cloud', url, incoming)
  }

  return mode === 'remote' ? legacyRemoteTunnelFields('remote', url, incoming, existing) : {}
}

export function safeLegacyRemoteTunnelFields(mode: unknown, url: unknown, incoming: unknown): TunnelFields {
  try {
    return legacyRemoteTunnelFieldsForMode(mode, url, incoming)
  } catch {
    return {}
  }
}

export function sanitizedLegacyRemoteTunnel(mode: unknown, incoming: unknown): RemoteGatewayTunnelConfig | null {
  return mode === 'remote' && incoming && typeof incoming === 'object'
    ? ({ host: String((incoming as Record<string, unknown>).host || '') } as RemoteGatewayTunnelConfig)
    : null
}

/** An unsaved tunnelled draft reconciles in memory: its id keys the tunnel and its own cookie jar. */
export function legacyRemoteDraftSource(
  rawUrl: unknown,
  sshTunnel: unknown,
  registry: ConnectionRegistry
): TunnelSource {
  const url = normalizeRemoteBaseUrl(rawUrl)

  if (!sshTunnel) {
    return { url }
  }

  const remote = { url, authMode: 'oauth', ...legacyRemoteTunnelFields('remote', url, sshTunnel) }
  const reconciled = reconcileAppliedGlobalConnection(registry, { mode: 'remote', remote })
  const entry = reconciled.connections.find(connection => connection.id === reconciled.primary)

  return entry ? { ...(entry as TunnelSource), url } : { url }
}

interface PendingOauthLoginOptions {
  authMode?: unknown
  connectionId?: unknown
  kind?: unknown
  label?: unknown
  sshTunnel?: unknown
}

function registryLoginConnectionId(opts: PendingOauthLoginOptions | null | undefined, registry: ConnectionRegistry) {
  try {
    return connectionIdForPendingLogin({ connectionId: opts?.connectionId, label: opts?.label, registry })
  } catch {
    return ''
  }
}

/**
 * Who a sign-in before Save belongs to, and how it dials. A tunnelled Settings/First Launch draft
 * (no label or id) is a cookie-auth remote on its own jar; a registry draft keeps the id its save
 * will reuse. A tunnelled gateway signs in through its SSH tunnel, never its saved loopback URL.
 */
export function pendingOauthLogin(
  baseUrl: string,
  opts: PendingOauthLoginOptions | null | undefined,
  registry: ConnectionRegistry
) {
  const legacySource =
    opts?.sshTunnel && !opts.label && !opts.connectionId
      ? legacyRemoteDraftSource(baseUrl, opts.sshTunnel, registry)
      : null

  const loginConnectionId = legacySource?.id || legacySource?.connectionId || registryLoginConnectionId(opts, registry)

  return {
    loginConnectionId,
    pendingAuthMode: legacySource ? 'oauth' : typeof opts?.authMode === 'string' ? opts.authMode : '',
    pendingKind: legacySource ? 'remote' : typeof opts?.kind === 'string' ? opts.kind : '',
    source:
      legacySource ||
      remoteGatewayTunnelLoginSource(
        registry as unknown as { connections: TunnelSource[] },
        opts,
        loginConnectionId,
        baseUrl
      )
  }
}

/**
 * Registry id of the saved tunnelled v1 Remote gateway at `rawUrl`, or ''.
 * URL-only cookie calls (sign-out, session status) carry the saved gateway URL, which a tunnelled
 * connection never dials; without the id they would read the shared jar, not the one its login wrote.
 */
export function savedLegacyTunnelConnectionId(
  rawUrl: unknown,
  config: Record<string, any> | null | undefined,
  registry: ConnectionRegistry
): string {
  const remote = config?.mode === 'remote' ? config.remote : null

  if (!remote?.sshTunnel) {
    return ''
  }

  try {
    if (normalizeRemoteBaseUrl(rawUrl) !== normalizeRemoteBaseUrl(remote.url)) {
      return ''
    }

    const reconciled = reconcileAppliedGlobalConnection(registry, { mode: 'remote', remote })

    return registry.connections.some(connection => connection.id === reconciled.primary) ? reconciled.primary : ''
  } catch {
    return ''
  }
}
