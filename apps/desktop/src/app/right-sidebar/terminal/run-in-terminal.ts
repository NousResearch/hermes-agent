import type { DesktopConnectionsRegistry } from '@/global'
import { $connectionsRegistry } from '@/store/connection-registry-state'

import { $terminalInjection, setTerminalTakeover } from '../store'

import { shellGatewayFor } from './terminal-gateway'
import { $terminals, createTerminal, selectTerminal } from './terminals'

/** Whether this Desktop can open a shell on `connectionId`'s own machine. */
export function terminalReaches(
  connectionId: string,
  profile: null | string | undefined,
  registry: DesktopConnectionsRegistry | null | undefined
): boolean {
  return (
    Boolean(window.hermesDesktop?.terminal) &&
    shellGatewayFor(connectionId, profile, registry)?.connectionId === connectionId
  )
}

/** Open the terminal pane and run a command on `connectionId`'s machine. Used to disconnect
 *  external (CLI-managed) providers, which Hermes can't clear via the API: the user sees exactly
 *  what runs instead of Hermes silently deleting their creds. A tab already on that machine runs
 *  it, else a new one opens there; never a tab on another machine. False when no shell on that
 *  machine is reachable from here. */
export function runInTerminal(command: string, connectionId: string, profile?: null | string): boolean {
  const trimmed = command.trim()
  const gateway = shellGatewayFor(connectionId, profile, $connectionsRegistry.get())

  if (!trimmed || gateway?.connectionId !== connectionId) {
    return false
  }

  const tab = $terminals
    .get()
    .find(
      term =>
        term.kind === 'user' &&
        !term.gatewayRemoved &&
        term.connectionId === connectionId &&
        (term.profile ?? undefined) === gateway.profile
    )

  if (tab) {
    selectTerminal(tab.id)
  } else {
    createTerminal(undefined, gateway)
  }

  setTerminalTakeover(true)
  $terminalInjection.set({ command: trimmed, connectionId })

  return true
}
