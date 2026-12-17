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

/** The bytes that run `command` in a shell, the way pasting it and pressing Enter would. One line is
 *  sent as typed. Several lines go inside a bracketed paste when the shell asked for one (bash 5.1+,
 *  zsh), so it takes the script as one entry and no line answers a prompt an earlier line opened;
 *  a shell without it gets the lines one by one, the same as a plain paste. */
export function terminalInputFor(command: string, bracketedPaste: boolean): string {
  const body = command.replace(/\r?\n/g, '\r')

  return body.includes('\r') && bracketedPaste ? `\x1b[200~${body}\x1b[201~\r` : `${body}\r`
}

/** How long a multi-line command waits for a fresh shell to turn on bracketed paste. */
const PASTE_MODE_WAIT_MS = 1_500

interface PasteModeTerminal {
  modes: { bracketedPasteMode: boolean }
  onWriteParsed: (listener: () => void) => { dispose: () => void }
}

/** Send `command` once the shell can take it whole. A just-opened tab is live before its shell has
 *  drawn a prompt (and asked for bracketed paste), so a multi-line command waits for that, bounded,
 *  and then goes out either way. */
export function sendWhenPasteReady(
  term: null | PasteModeTerminal | undefined,
  command: string,
  send: (data: string) => void
): void {
  if (!term || !/\r?\n/.test(command) || term.modes.bracketedPasteMode) {
    send(terminalInputFor(command, Boolean(term?.modes.bracketedPasteMode)))

    return
  }

  let sent = false

  const finish = () => {
    if (sent) {
      return
    }

    sent = true
    subscription.dispose()
    window.clearTimeout(timer)
    send(terminalInputFor(command, term.modes.bracketedPasteMode))
  }

  const subscription = term.onWriteParsed(() => term.modes.bracketedPasteMode && finish())
  const timer = window.setTimeout(finish, PASTE_MODE_WAIT_MS)
}

/** Open a new terminal tab where a new tab opens today (the machine picked in Sessions, the chat's
 *  folder) and run `command` there. Used by Run on a chat's shell code fence: a fresh tab, so the
 *  command never lands in a shell that is busy with something else. False when this host has no
 *  terminal. */
export function runInNewTerminal(command: string): boolean {
  const trimmed = command.trim()

  if (!trimmed || !window.hermesDesktop?.terminal) {
    return false
  }

  const terminalId = createTerminal()

  selectTerminal(terminalId)
  setTerminalTakeover(true)
  $terminalInjection.set({ command: trimmed, terminalId })

  return true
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
