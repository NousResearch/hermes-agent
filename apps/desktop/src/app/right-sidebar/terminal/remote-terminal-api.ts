import type { DesktopConnectionsRegistry, HermesTerminalSession } from '@/global'
import { createBrowserTerminal } from '@/lib/browser-terminal'
import { hostHas } from '@/lib/host-capabilities'

import type { TerminalGateway } from './terminal-gateway'

type TerminalApi = Window['hermesDesktop']['terminal']

// The remote gateway's own host terminal (/api/host-terminal): a shell run by that gateway as its
// user, opened with a one-use ticket the connection's own credential mints. The ticket rides the
// socket's subprotocols, never its URL.
const HOST_TERMINAL_PATH = '/api/host-terminal'
const TICKET_PATH = '/api/webapp/socket-ticket?socket=host-terminal'
const GATEWAY_PROTOCOL = 'hermes-gateway-v1'
const TICKET_PROTOCOL_PREFIX = 'hermes-gateway-ticket.'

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

class HostTerminalTooOld extends Error {}

async function hostTerminalSocket(connectionId: string): Promise<{ url: string; protocols: string[] }> {
  const bridge = window.hermesDesktop

  if (!bridge.getConnectionFor) {
    throw new Error('This Desktop build cannot reach registry connections.')
  }

  const connection = await bridge.getConnectionFor({ connectionId })

  const minted = await bridge
    .api<{ ticket?: string }>({ connectionId, method: 'POST', path: TICKET_PATH })
    .catch((error: unknown) => {
      throw isMissingRoute(error) ? new HostTerminalTooOld() : error
    })

  if (!minted?.ticket) {
    throw new Error('The remote gateway did not issue a terminal ticket.')
  }

  const url = new URL(HOST_TERMINAL_PATH, connection.baseUrl.replace(/\/*$/, '/'))
  url.protocol = url.protocol === 'https:' ? 'wss:' : 'ws:'

  return { url: url.toString(), protocols: [GATEWAY_PROTOCOL, `${TICKET_PROTOCOL_PREFIX}${minted.ticket}`] }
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
      if (error instanceof HostTerminalTooOld) {
        return { connectionId, cwd: '', id: '', shell: '', unavailable: 'too-old' }
      }

      throw error
    })

  return { ...api, start }
}

const remoteApis = new Map<string, TerminalApi>()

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
