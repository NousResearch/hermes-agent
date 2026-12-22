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
  const raw = error instanceof Error ? String((error as { code?: unknown }).code ?? error.name) : typeof error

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

const ROUTINE_CLOSE = /^disposeSecondary: one-off request \S+ finished$/
const ROUTINE_CLOSE_WINDOW_MS = 30 * 60_000
const routineCloses = new Map<string, { count: number; since: number }>()

/** The close line to write, or null: a one-off request socket closing after its reply is routine
 *  (Bot Mode's roster sync does it every minute per isolated profile), so each route and method
 *  logs once, then at most once per 30 minutes with the count it absorbed. Every other close logs. */
export function coalescedCloseLine(fields: GatewayCloseFields, now = Date.now()): null | string {
  if (!ROUTINE_CLOSE.test(fields.reason)) {
    return gatewayCloseLine(fields)
  }

  const key = `${fields.connectionId ?? ''}\u0000${fields.profile ?? ''}\u0000${fields.reason}`
  const seen = routineCloses.get(key)

  if (!seen) {
    routineCloses.set(key, { count: 0, since: now })

    return gatewayCloseLine(fields)
  }

  seen.count += 1

  if (now - seen.since < ROUTINE_CLOSE_WINDOW_MS) {
    return null
  }

  const absorbed = seen.count
  routineCloses.set(key, { count: 0, since: now })

  return gatewayCloseLine({ ...fields, reason: `${fields.reason} (x${absorbed} since last line)` })
}
