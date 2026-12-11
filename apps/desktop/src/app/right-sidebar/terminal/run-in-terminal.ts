import type { DesktopConnectionsRegistry } from '@/global'
import { hostHas } from '@/lib/host-capabilities'
import { $connectionsRegistry } from '@/store/connection-registry-state'

import { $terminalInjection, setTerminalTakeover } from '../store'

import { shellGatewayFor } from './terminal-gateway'
import { $activeTerminal, $terminals, createTerminal, selectTerminal } from './terminals'

/** Whether this Desktop can open a shell on `connectionId`'s own machine. Native Desktop knows each
 *  tab's machine; the Webapp's tabs follow its window onto saved gateways through its relay, so
 *  there any terminal counts, as before. */
export function terminalReaches(
  connectionId: string,
  profile: null | string | undefined,
  registry: DesktopConnectionsRegistry | null | undefined
): boolean {
  if (!window.hermesDesktop?.terminal) {
    return false
  }

  return (
    !hostHas('remoteHostTerminals') || shellGatewayFor(connectionId, profile, registry)?.connectionId === connectionId
  )
}

/** The tab a command for `connectionId` runs in: one already on that machine, else a new one
 *  there (native Desktop); the Webapp keeps its tab in front, or a new one. Null when no shell
 *  on that machine is reachable from here. */
function terminalFor(connectionId: string, profile: null | string | undefined): null | string {
  const registry = $connectionsRegistry.get()

  if (!terminalReaches(connectionId, profile, registry)) {
    return null
  }

  if (!hostHas('remoteHostTerminals')) {
    return $activeTerminal.get()?.kind === 'user' ? $activeTerminal.get()!.id : createTerminal()
  }

  const gateway = shellGatewayFor(connectionId, profile, registry)!

  const tab = $terminals
    .get()
    .find(
      term =>
        term.kind === 'user' &&
        !term.gatewayRemoved &&
        term.connectionId === connectionId &&
        (term.profile ?? undefined) === gateway.profile
    )

  return tab?.id ?? createTerminal(undefined, gateway)
}

/** Open the terminal pane and run a command on `connectionId`'s machine. Used to disconnect
 *  external (CLI-managed) providers, which Hermes can't clear via the API: the user sees exactly
 *  what runs instead of Hermes silently deleting their creds. Only the tab picked here runs it,
 *  never another machine's. False when no shell on that machine is reachable from here. */
export function runInTerminal(command: string, connectionId: string, profile?: null | string): boolean {
  const trimmed = command.trim()
  const terminalId = trimmed ? terminalFor(connectionId, profile) : null

  if (!terminalId) {
    return false
  }

  selectTerminal(terminalId)
  setTerminalTakeover(true)
  $terminalInjection.set({ command: trimmed, terminalId })

  return true
}
