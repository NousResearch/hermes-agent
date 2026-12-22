/**
 * Change-only desktop.log trace for multi-connection identity decisions: which
 * socket a (connection, profile) request rides, the rows each connection
 * returned to the bot relay, and per-route bot titles. Two registry sources can
 * both expose `default`, so a request answered by the wrong backend looks
 * healthy everywhere except in these values; desktop.log is what a
 * `hermes debug share` bundle carries off the user's machine.
 *
 * A line is written only when a key's value changes, so a steady state costs
 * nothing per relay tick. Renderer console lines below error level never
 * reach desktop.log, hence the explicit `logLine` IPC.
 */

import { JsonRpcGatewayError } from '@hermes/shared'

import { redactBrowserLogText } from '@/lib/browser-client-log-redaction'

const lastTraced = new Map<string, string>()

/** Which renderer wrote the line (`win=` is how Electron tags every non-main
 *  window): each window runs its own stores and plugins. */
export function windowTraceTag(): string {
  return new URLSearchParams(window.location.search).get('win') || 'main'
}

export function traceIdentityChange(channel: string, key: string, value: string): void {
  const id = `${channel}\u0000${key}`

  if (lastTraced.get(id) === value) {
    return
  }

  lastTraced.set(id, value)
  window.hermesDesktop?.logLine?.(`[${channel} win=${windowTraceTag()}] ${key} ${value}`)
}

// One desktop.log line per socket field: no control character may forge a second line.
const escapeControl = (text: string): string =>
  // oxlint-disable-next-line no-control-regex -- matching control characters is the point
  text.replace(/[\u0000-\u001f\u007f-\u009f\u2028\u2029]/g, c => `\\u${c.charCodeAt(0).toString(16).padStart(4, '0')}`)

/** Connection ids are never logged raw (a legacy id can be a URL or a token-shaped string):
 *  `local`, else `<url host>#<hash>` or `#<hash>`. */
export function safeConnectionId(id: null | string | undefined): string {
  if (!id) {
    return '-'
  }

  if (id === 'local') {
    return id
  }

  let hash = 0x811c9dc5

  for (let index = 0; index < id.length; index++) {
    hash = Math.imul(hash ^ id.charCodeAt(index), 0x01000193)
  }

  const digest = (hash >>> 0).toString(16).padStart(8, '0')
  let host = ''

  try {
    host = new URL(id).hostname
  } catch {
    // Not a URL: the hash alone names it.
  }

  return escapeControl(host ? `${host}#${digest}` : `#${digest}`)
}

/** A close reason names an error by its class or code only: messages can carry URLs or tokens. */
export const errorKind = (error: unknown): string => {
  if (!(error instanceof Error)) {
    return typeof error
  }

  // Transport errors carry their discriminator on `kind`; a DOMException's numeric `code` is legacy noise.
  const kind = (error as { kind?: unknown }).kind
  const code = typeof DOMException !== 'undefined' && error instanceof DOMException ? undefined : (error as { code?: unknown }).code
  const raw = typeof kind === 'string' && kind ? kind : String(code ?? error.name)

  return /^[\w.-]{1,40}$/.test(raw) ? raw : 'Error'
}

export interface GatewayCloseFields {
  connectionId?: null | string
  profile?: null | string
  reason: string
  role: string
  sessions: readonly string[]
}

/** The `[gateway-close …]` desktop.log line for a socket this renderer closes itself. */
export function gatewayCloseLine({ connectionId, profile, reason, role, sessions }: GatewayCloseFields): string {
  const shown = sessions.slice(0, 5).map(escapeControl).join(',')
  const more = sessions.length > 5 ? `,+${sessions.length - 5}` : ''

  const fields = [
    `role=${escapeControl(role)}`,
    `conn=${safeConnectionId(connectionId)}`,
    `profile=${escapeControl(profile || '-')}`,
    `sessions=${shown || '-'}${more}`,
    `reason=${escapeControl(JSON.stringify(redactBrowserLogText(reason)))}`
  ]

  return `[gateway-close win=${escapeControl(windowTraceTag())}] ${fields.join(' ')}`
}

/** Why a one-off request socket closes. One rule: did the server answer? Any reply, an error reply included
 *  (a -32601 from an older backend), is `finished`; only no reply (timeout, abort, drop) is `failed: <kind>`. */
export const oneOffCloseReason = (method: string, failure?: unknown): string =>
  failure === undefined || failure instanceof JsonRpcGatewayError
    ? `one-off request ${method} finished`
    : `one-off request ${method} failed: ${errorKind(failure)}`

const ROUTINE_CLOSE = /^disposeSecondary: one-off request \S+ finished$/

/** The close line to write, or null. One rule: a one-off request socket that got its reply and served no
 *  session is routine (Bot Mode's roster sync closes one per isolated profile every minute) and writes
 *  nothing; a failed request, a socket that served a session, and every other close always log. */
export function closeLine(fields: GatewayCloseFields): null | string {
  return ROUTINE_CLOSE.test(fields.reason) && fields.sessions.length === 0 ? null : gatewayCloseLine(fields)
}
