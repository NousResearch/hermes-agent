import type { DesktopConnectionsRegistry } from '@/global'
import { hostHas } from '@/lib/host-capabilities'
import { $connectionsRegistry } from '@/store/connection-registry-state'

import { $terminalInjection, setTerminalTakeover } from '../store'

import { shellGatewayFor, type TerminalGateway } from './terminal-gateway'
import { $terminals, createTerminal, selectTerminal } from './terminals'

/** Where a shell on `connectionId`'s own machine runs from here, or undefined when none can. Native
 *  Desktop opens it over SSH or the gateway's host terminal (`shellGatewayFor`); the Webapp's
 *  terminal reaches every saved gateway through its relay. */
function machineGateway(
  connectionId: string,
  profile: null | string | undefined,
  registry: DesktopConnectionsRegistry | null | undefined
): TerminalGateway | undefined {
  if (!window.hermesDesktop?.terminal) {
    return undefined
  }

  if (!hostHas('remoteHostTerminals')) {
    return { connectionId }
  }

  const gateway = shellGatewayFor(connectionId, profile, registry)

  return gateway?.connectionId === connectionId ? gateway : undefined
}

/** Whether this Desktop can open a shell on `connectionId`'s own machine. */
export function terminalReaches(
  connectionId: string,
  profile: null | string | undefined,
  registry: DesktopConnectionsRegistry | null | undefined
): boolean {
  return Boolean(machineGateway(connectionId, profile, registry))
}

/** Open the terminal pane and run a command on `connectionId`'s machine. Used to disconnect
 *  external (CLI-managed) providers, which Hermes can't clear via the API: the user sees exactly
 *  what runs instead of Hermes silently deleting their creds. A tab already on that machine runs
 *  it, else a new one opens there; only that tab runs it, never one on another machine or the
 *  tab that happens to be in front. False when no shell on that machine is reachable from here. */
export function runInTerminal(command: string, connectionId: string, profile?: null | string): boolean {
  const trimmed = command.trim()
  const gateway = trimmed ? machineGateway(connectionId, profile, $connectionsRegistry.get()) : undefined

  if (!gateway) {
    return false
  }

  const tab = $terminals
    .get()
    .find(
      term =>
        term.kind === 'user' &&
        !term.run &&
        !term.gatewayRemoved &&
        term.connectionId === connectionId &&
        (term.profile ?? undefined) === gateway.profile
    )

  const terminalId = tab?.id ?? createTerminal(undefined, gateway)

  selectTerminal(terminalId)
  setTerminalTakeover(true)
  $terminalInjection.set({ command: trimmed, terminalId })

  return true
}
