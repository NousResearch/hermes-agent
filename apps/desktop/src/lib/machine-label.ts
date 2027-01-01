/** The generic title a saved connection carries until a real machine name is known. */
export const LOCAL_MACHINE_LABEL = 'This device'

/** Whether a machine label is that generic local placeholder rather than a name a person gave the
 *  machine. Display surfaces swap it for their own localized title; identity checks
 *  (`isMachineDisplayName`) already reject it. */
export function isLocalMachineLabel(label: null | string | undefined): boolean {
  const name = (label ?? '').trim()

  return name.toLowerCase() === LOCAL_MACHINE_LABEL.toLowerCase()
}

/** What a machine's untitled `default` agent reads as when the machine has no real name. */
export const DEFAULT_AGENT_NAME = 'Hermes'

const SCHEME = /^[a-z][a-z0-9+.-]*:\/\//i
const IPV4 = /^\d{1,3}(?:\.\d{1,3}){3}$/
const HOST_PORT = /^[^\s/:]+:\d{1,5}$/
const USER_HOST = /^[^\s]+@[^\s]+$/
const DOTTED_HOST = /^[^\s]+\.[^\s]+$/
const IPV6 = /^[0-9a-f:]+(?:%[0-9a-z._-]+)?$/i

/**
 * Whether a machine label is a real name a person can read as an agent name, rather than the
 * generic local title or a raw address / host-derived label (IP, localhost, host:port, dotted
 * hostname, user@host). Such a name lets the machine's untitled `default` agent read as "Spark"
 * instead of "Hermes"; `"This device"` and host-derived labels never do.
 */
export function isMachineDisplayName(label: null | string | undefined): boolean {
  const name = (label ?? '').trim()

  if (!name) {
    return false
  }

  const lowered = name.toLowerCase()

  if (
    lowered === LOCAL_MACHINE_LABEL.toLowerCase() ||
    lowered === 'this computer' ||
    lowered === 'hermes host' ||
    lowered === 'hermes machine' ||
    lowered === 'local' ||
    lowered === 'localhost'
  ) {
    return false
  }

  if (SCHEME.test(name) || IPV4.test(name) || HOST_PORT.test(name) || USER_HOST.test(name) || DOTTED_HOST.test(name)) {
    return false
  }

  // Bracketed or bare IPv6, including an address with a zone suffix.
  if (name.startsWith('[') && name.includes(']')) {
    return false
  }

  return !(IPV6.test(name) && name.includes(':'))
}

/** The name an agent shows: the default profile reads as a real machine name ("Spark"), else
 *  "Hermes"; every other profile keeps its id. */
export function agentDisplayName(name: string, machineName?: null | string): string {
  if (name.trim().toLowerCase() !== 'default') {
    return name
  }

  return isMachineDisplayName(machineName) ? machineName!.trim() : DEFAULT_AGENT_NAME
}

/** A name with its machine, unless the name already IS the machine ("Spark" on Spark). */
export function qualifiedAgentLabel(label: string, machineName?: null | string, separator = ' · '): string {
  const machine = (machineName ?? '').trim()

  return !machine || label.trim().toLowerCase() === machine.toLowerCase() ? label : `${label}${separator}${machine}`
}

interface MachineNameConnection {
  host?: null | string
  id: string
  label?: null | string
  url?: null | string
}

interface MachineNameSource {
  connectionId: string
  label?: null | string
}

/** Resolve a connection's displayable machine label, returning undefined when the label merely
 *  echoes the connection's host/URL address or browser origin host. */
export function connectionMachineName({
  browserHost,
  connectionId,
  connections,
  fallbackLabel,
  isActiveConnection,
  sources
}: {
  browserHost?: string
  connectionId: null | string
  connections?: readonly MachineNameConnection[]
  fallbackLabel?: string
  isActiveConnection: boolean
  sources?: readonly MachineNameSource[]
}): string | undefined {
  const registered = connections?.find(connection => connection.id === connectionId)
  const label = registered?.label ?? sources?.find(source => source.connectionId === connectionId)?.label ?? fallbackLabel

  const trimmed = label?.trim()

  if (!trimmed) {
    return undefined
  }

  const parsed = registered?.url && URL.canParse(registered.url) ? new URL(registered.url) : null
  const addresses = [parsed?.host, parsed?.hostname, registered?.host, isActiveConnection ? browserHost : ''].filter(
    (value): value is string => Boolean(value)
  )
  const lowered = trimmed.toLowerCase()

  return addresses.some(address => address.trim().toLowerCase() === lowered) ? undefined : label
}
