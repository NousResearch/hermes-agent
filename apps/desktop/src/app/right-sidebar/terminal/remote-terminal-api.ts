import { LOCAL_CONNECTION_ID } from '@hermes/shared'

import type { DesktopConnectionsRegistry, HermesTerminalSession } from '@/global'
import { createBrowserTerminal } from '@/lib/browser-terminal'
import { isMissingRestEndpoint, isUnroutedRestPath } from '@/lib/gateway-rpc'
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

/** The gateway answered, but opens no terminal here: why, in the tab's own words. */
class HostTerminalUnavailable extends Error {
  constructor(readonly reason: NonNullable<HermesTerminalSession['unavailable']>) {
    super(reason)
  }
}

/** Why the ticket route refused, or undefined for a failure that says nothing about terminals.
 *  A Hermes without the route answers 405 (its page route takes GET only) or names the missing
 *  endpoint; a current one that serves none names its surface; any other 404 cannot tell. */
function ticketRefusal(error: unknown): HostTerminalUnavailable['reason'] | undefined {
  const message = error instanceof Error ? error.message : String(error ?? '')

  if (message.includes(UNSUPPORTED_SURFACE_DETAIL)) {
    return 'unsupported-surface'
  }

  if (/(?:^\s*|error:\s*)405\b/i.test(message) || isUnroutedRestPath(error)) {
    return 'too-old'
  }

  return isMissingRestEndpoint(error) ? 'no-terminal' : undefined
}

async function hostTerminalSocket(connectionId: string): Promise<{ url: string; protocols: string[] }> {
  const bridge = window.hermesDesktop

  const minted = await bridge
    .api<{ ticket?: string }>({ connectionId, method: 'POST', path: TICKET_PATH })
    .catch((error: unknown) => {
      const reason = ticketRefusal(error)

      throw reason ? new HostTerminalUnavailable(reason) : error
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
      if (error instanceof HostTerminalUnavailable) {
        return { connectionId, cwd: '', id: '', shell: '', unavailable: error.reason }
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
