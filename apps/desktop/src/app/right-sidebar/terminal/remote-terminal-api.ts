import { LOCAL_CONNECTION_ID } from '@hermes/shared'

import type { DesktopConnectionsRegistry, HermesTerminalSession } from '@/global'
import { createBrowserTerminal } from '@/lib/browser-terminal'
import { hostHas } from '@/lib/host-capabilities'
import { resolveSiblingWsUrl } from '@/lib/sibling-ws-url'

import type { TerminalGateway } from './terminal-gateway'

type TerminalApi = Window['hermesDesktop']['terminal']

// The remote gateway's own host terminal (/api/host-terminal): a shell run by that gateway as its
// user, opened with a one-use ticket the connection's own credential mints. The ticket rides the
// socket's subprotocols, never its URL.
const HOST_TERMINAL_PATH = '/api/host-terminal'
const TICKET_PATH = '/api/webapp/socket-ticket?socket=host-terminal'
const GATEWAY_PROTOCOL = 'hermes-gateway-v1'
const TICKET_PROTOCOL_PREFIX = 'hermes-gateway-ticket.'
const UNSUPPORTED_SURFACE_DETAIL = 'Webapp host-terminal tickets are unavailable on this surface'

/** A URL or Cloud gateway: no SSH tunnel, so its shell is the gateway's host terminal. */
export function runsOnHostTerminal(
  gateway: TerminalGateway | undefined,
  registry: DesktopConnectionsRegistry | null | undefined
): boolean {
  if (!gateway || !hostHas('remoteHostTerminals')) {
    return false
  }

  const kind = registry?.connections.find(connection => connection.id === gateway.connectionId)?.kind

  return kind === 'remote' || kind === 'cloud'
}

/** A remote that predates host terminals answers the ticket route 404. */
function isMissingRoute(error: unknown): boolean {
  const status = (error as { status?: number } | null)?.status
  const message = error instanceof Error ? error.message : String(error ?? '')

  return status === 404 || /\b404\b/.test(message)
}

/** A current backend whose selected surface deliberately excludes host terminals. */
function isUnsupportedSurface(error: unknown): boolean {
  const message = error instanceof Error ? error.message : String(error ?? '')

  return isMissingRoute(error) && message.includes(UNSUPPORTED_SURFACE_DETAIL)
}

class HostTerminalTooOld extends Error {}
class HostTerminalUnsupportedSurface extends Error {}

async function hostTerminalSocket(connectionId: string): Promise<{ url: string; protocols: string[] }> {
  const bridge = window.hermesDesktop

  const minted = await bridge
    .api<{ ticket?: string }>({ connectionId, method: 'POST', path: TICKET_PATH })
    .catch((error: unknown) => {
      if (isUnsupportedSurface(error)) {
        throw new HostTerminalUnsupportedSurface()
      }

      throw isMissingRoute(error) ? new HostTerminalTooOld() : error
    })

  if (!minted?.ticket) {
    throw new Error('The remote gateway did not issue a terminal ticket.')
  }

  // Beside the connection's own /api/ws, so a gateway served under a path prefix keeps it.
  const url = await resolveSiblingWsUrl({ connectionId }, HOST_TERMINAL_PATH, { stripGatewayCredential: true })

  return { url, protocols: [GATEWAY_PROTOCOL, `${TICKET_PROTOCOL_PREFIX}${minted.ticket}`] }
}

/** One terminal API per remote gateway, so each tab dials the gateway it was opened on. */
function createRemoteTerminalApi(connectionId: string): TerminalApi {
  const api = createBrowserTerminal({
    basePath: `native-remote:${connectionId}`,
    currentConnection: () => connectionId,
    // The host terminal is the gateway user's shell, whichever of its agents is in front.
    currentProfile: () => null,
    defaultCwd: async () => '',
    websocketUrl: () => hostTerminalSocket(connectionId)
  })

  const start: TerminalApi['start'] = async options =>
    api.start(options).catch((error: unknown): HermesTerminalSession => {
      if (error instanceof HostTerminalUnsupportedSurface) {
        return { connectionId, cwd: '', id: '', shell: '', unavailable: 'unsupported-surface' }
      }

      if (error instanceof HostTerminalTooOld) {
        return { connectionId, cwd: '', id: '', shell: '', unavailable: 'too-old' }
      }

      throw error
    })

  return { ...api, start }
}

const remoteApis = new Map<string, TerminalApi>()

/** Whether a tab on `gateway` must wait for the connection list before it can pick its API: a
 *  remote tab restored before the list loads would otherwise bind Electron's PTYs for good. */
export function awaitsConnectionList(
  gateway: TerminalGateway | undefined,
  registry: DesktopConnectionsRegistry | null | undefined
): boolean {
  return !registry && Boolean(gateway && gateway.connectionId !== LOCAL_CONNECTION_ID) && hostHas('remoteHostTerminals')
}

/** The terminal API a tab on `gateway` uses: the remote gateway's host terminal, or Electron's PTYs. */
export function terminalApiFor(
  gateway: TerminalGateway | undefined,
  registry: DesktopConnectionsRegistry | null | undefined
): TerminalApi | undefined {
  if (!gateway || !runsOnHostTerminal(gateway, registry)) {
    return window.hermesDesktop?.terminal
  }

  let api = remoteApis.get(gateway.connectionId)

  if (!api) {
    api = createRemoteTerminalApi(gateway.connectionId)
    remoteApis.set(gateway.connectionId, api)
  }

  return api
}

/** Drop a removed gateway's client: its dial credential is gone, so nothing may reuse it. */
export function forgetRemoteTerminalApi(connectionId: string): void {
  remoteApis.delete(connectionId)
}

/** A tab whose machine cannot be resolved: every start reports why instead of opening a shell. */
export function unavailableTerminalApi(
  reason: NonNullable<HermesTerminalSession['unavailable']>,
  connectionId: string
): TerminalApi {
  return {
    attach: async () => false,
    cwd: async () => null,
    dispose: async () => true,
    onData: () => () => undefined,
    onExit: () => () => undefined,
    resize: async () => false,
    start: async () => ({ connectionId, cwd: '', id: '', shell: '', unavailable: reason }),
    write: async () => false
  }
}
