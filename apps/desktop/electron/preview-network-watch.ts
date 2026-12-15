/**
 * Failed-request watch for ONE in-app Browser guest.
 *
 * A missing image or a 500 from `fetch` usually leaves no `console-message`:
 * Chromium reports those only to DevTools' network log. The watch attaches the
 * guest's own debugger (so it can only ever see that one tab), listens to the
 * Network domain for a bounded time, and reports each failure as method,
 * sanitized URL (no credentials, query or fragment), status or net error,
 * resource type and initiator. Bodies are never requested and no header is
 * read, so cookies and tokens cannot reach the record.
 *
 * Opt-in and time-bounded: the host renderer starts it from the console's
 * toggle, it stops itself after `PREVIEW_NETWORK_WATCH_MS`, and it ends with
 * the guest.
 */

import type { WebContents } from 'electron'

export const PREVIEW_NETWORK_WATCH_MS = 5 * 60 * 1000
const MAX_PENDING_REQUESTS = 1000
const MAX_URL_CHARS = 512

export interface PreviewFailedRequest {
  error?: string
  initiator?: string
  method: string
  status?: number
  type?: string
  url: string
}

export type PreviewNetworkEvent =
  | { kind: 'ended'; reason: 'detached' | 'expired' | 'stopped' }
  | { kind: 'request'; request: PreviewFailedRequest }

/** The slice of `WebContents.debugger` the watch drives. */
export interface GuestDebugger {
  attach: (protocolVersion?: string) => void
  detach: () => void
  isAttached: () => boolean
  off: (event: 'detach' | 'message', listener: (...args: any[]) => void) => unknown
  on: (event: 'detach' | 'message', listener: (...args: any[]) => void) => unknown
  sendCommand: (method: string, params?: Record<string, unknown>) => Promise<unknown>
}

/** A URL as the strip may show it: scheme, host and path. Credentials, the
 *  query and the fragment are dropped; a dropped query leaves a `?…` mark so
 *  the reader knows one was there. Non-network schemes keep only the scheme. */
export function sanitizeRequestUrl(raw: string): string {
  let url: URL

  try {
    url = new URL(raw)
  } catch {
    return ''
  }

  if (url.protocol !== 'http:' && url.protocol !== 'https:' && url.protocol !== 'file:') {
    return `${url.protocol}…`
  }

  const base = url.protocol === 'file:' ? `file://${url.pathname}` : `${url.origin}${url.pathname}`
  const clipped = base.length > MAX_URL_CHARS ? `${base.slice(0, MAX_URL_CHARS)}…` : base

  return url.search ? `${clipped}?…` : clipped
}

interface PendingRequest {
  initiator?: string
  method: string
  type?: string
  url: string
}

function describeInitiator(initiator: any): string | undefined {
  if (!initiator || typeof initiator.type !== 'string') {
    return undefined
  }

  const frameUrl = initiator.stack?.callFrames?.find((frame: any) => frame?.url)?.url
  const source = typeof initiator.url === 'string' && initiator.url ? initiator.url : frameUrl
  const where = typeof source === 'string' ? sanitizeRequestUrl(source) : ''

  return where ? `${initiator.type} ${where}` : initiator.type
}

type MessageHandler = (pending: Map<string, PendingRequest>, params: any) => PreviewFailedRequest | null

function failureFrom(pending: Map<string, PendingRequest>, requestId: string, extra: Partial<PreviewFailedRequest>) {
  const request = pending.get(requestId)
  pending.delete(requestId)

  return request ? { ...request, ...extra } : null
}

const MESSAGE_HANDLERS = new Map<string, MessageHandler>([
  [
    'Network.requestWillBeSent',
    (pending, params) => {
      const url = String(params?.request?.url || '')

      // data:/blob: loads never fail on the network, and the pending map is
      // bounded so a page that never finishes requests cannot grow it.
      if (!/^(https?|file):/i.test(url) || pending.size >= MAX_PENDING_REQUESTS) {
        return null
      }

      pending.set(String(params.requestId), {
        initiator: describeInitiator(params.initiator),
        method: String(params.request.method || 'GET').toUpperCase(),
        type: typeof params.type === 'string' ? params.type : undefined,
        url: sanitizeRequestUrl(url)
      })

      return null
    }
  ],
  [
    'Network.responseReceived',
    (pending, params) => {
      const status = Number(params?.response?.status)

      if (!(status >= 400)) {
        return null
      }

      return failureFrom(pending, String(params.requestId), { status })
    }
  ],
  [
    'Network.loadingFailed',
    (pending, params) => {
      // A cancelled load (navigation away, aborted fetch) is the page's own
      // choice, not a failure worth a row.
      if (params?.canceled) {
        pending.delete(String(params.requestId))

        return null
      }

      const error = String(params?.blockedReason ? `blocked:${params.blockedReason}` : params?.errorText || 'failed')

      return failureFrom(pending, String(params.requestId), { error })
    }
  ],
  [
    'Network.loadingFinished',
    (pending, params) => {
      pending.delete(String(params?.requestId))

      return null
    }
  ]
])

export interface PreviewNetworkWatch {
  expiresAt: number
  stop: () => void
}

/**
 * Start watching `guest`. `emit` receives each failure and exactly one
 * `ended` event. Throws when another debugger already owns the guest.
 */
export function startPreviewNetworkWatch(
  guest: GuestDebugger,
  emit: (event: PreviewNetworkEvent) => void,
  options: { durationMs?: number; now?: () => number } = {}
): PreviewNetworkWatch {
  if (guest.isAttached()) {
    throw new Error('Another inspector is attached to this page')
  }

  const durationMs = options.durationMs ?? PREVIEW_NETWORK_WATCH_MS
  const pending = new Map<string, PendingRequest>()
  let ended = false

  const onMessage = (_event: unknown, method: string, params: unknown) => {
    const request = MESSAGE_HANDLERS.get(method)?.(pending, params)

    if (request && !ended) {
      emit({ kind: 'request', request })
    }
  }

  const finish = (reason: 'detached' | 'expired' | 'stopped') => {
    if (ended) {
      return
    }

    ended = true
    clearTimeout(timer)
    pending.clear()
    guest.off('message', onMessage)
    guest.off('detach', onDetach)

    if (reason !== 'detached' && guest.isAttached()) {
      try {
        guest.detach()
      } catch {
        // The guest went away between the check and the detach.
      }
    }

    emit({ kind: 'ended', reason })
  }

  const onDetach = () => finish('detached')

  guest.attach('1.3')
  guest.on('message', onMessage)
  guest.on('detach', onDetach)
  // Zero-size buffers: the debugger never holds a response body.
  void guest
    .sendCommand('Network.enable', { maxResourceBufferSize: 0, maxTotalBufferSize: 0 })
    .catch(() => finish('detached'))

  const timer = setTimeout(() => finish('expired'), durationMs)

  return { expiresAt: (options.now ?? Date.now)() + durationMs, stop: () => finish('stopped') }
}

/** Watches keyed by guest id, one per guest, owned by the host that started it. */
const watches = new Map<number, { host: WebContents; watch: PreviewNetworkWatch }>()

/** A host renderer may only watch a `<webview>` guest it embeds. */
export function ownedPreviewGuest(host: WebContents, guest: null | undefined | WebContents): null | WebContents {
  if (!guest || guest.isDestroyed() || guest.getType() !== 'webview' || guest.hostWebContents !== host) {
    return null
  }

  return guest
}

export const PREVIEW_NETWORK_EVENT_CHANNEL = 'hermes:preview-network:event'

export function startOwnedPreviewNetworkWatch(host: WebContents, guest: WebContents): { expiresAt: number } {
  const current = watches.get(guest.id)

  if (current) {
    return { expiresAt: current.watch.expiresAt }
  }

  const guestId = guest.id

  const watch = startPreviewNetworkWatch(guest.debugger as unknown as GuestDebugger, event => {
    if (event.kind === 'ended') {
      watches.delete(guestId)
    }

    if (!host.isDestroyed()) {
      host.send(PREVIEW_NETWORK_EVENT_CHANNEL, { event, webContentsId: guestId })
    }
  })

  watches.set(guestId, { host, watch })
  guest.once('destroyed', () => watches.get(guestId)?.watch.stop())

  return { expiresAt: watch.expiresAt }
}

export function stopOwnedPreviewNetworkWatch(host: WebContents, guestId: number): void {
  const current = watches.get(guestId)

  if (current && current.host === host) {
    current.watch.stop()
  }
}
