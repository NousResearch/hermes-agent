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
  off(event: 'detach', listener: () => void): unknown
  off(event: 'message', listener: DebuggerMessageListener): unknown
  on(event: 'detach', listener: () => void): unknown
  on(event: 'message', listener: DebuggerMessageListener): unknown
  sendCommand: (method: string, params?: Record<string, unknown>) => Promise<unknown>
}

type DebuggerMessageListener = (event: unknown, method: string, params: unknown) => void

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

/** The fields the watch reads from CDP's `Network.Initiator`. */
interface CdpInitiator {
  stack?: { callFrames: Array<{ url: string }> }
  type: string
  url?: string
}

/** The four Network events the watch handles, narrowed to the fields it reads. */
type NetworkMessage =
  | {
      method: 'Network.requestWillBeSent'
      params: { initiator?: CdpInitiator; request: { method: string; url: string }; requestId: string; type?: string }
    }
  | { method: 'Network.responseReceived'; params: { requestId: string; response: { status: number } } }
  | {
      method: 'Network.loadingFailed'
      params: { blockedReason?: string; canceled: boolean; errorText: string; requestId: string }
    }
  | { method: 'Network.loadingFinished'; params: { requestId: string } }

type NetworkMethod = NetworkMessage['method']
type ParamsOf<M extends NetworkMethod> = Extract<NetworkMessage, { method: M }>['params']

const isRecord = (value: unknown): value is Record<string, unknown> => typeof value === 'object' && value !== null
const stringOr = (value: unknown, fallback = ''): string => (typeof value === 'string' ? value : fallback)
const optionalString = (value: unknown): string | undefined => (typeof value === 'string' ? value : undefined)

function readInitiator(value: unknown): CdpInitiator | undefined {
  if (!isRecord(value) || typeof value.type !== 'string') {
    return undefined
  }

  const stack = isRecord(value.stack) && Array.isArray(value.stack.callFrames) ? value.stack.callFrames : []

  return {
    stack: { callFrames: stack.map(frame => ({ url: stringOr(isRecord(frame) ? frame.url : undefined) })) },
    type: value.type,
    url: optionalString(value.url)
  }
}

/**
 * The one unchecked conversion: the debugger's `(method, params: unknown)` into a
 * typed message, or null for a method the watch ignores or a message without a
 * request id.
 */
export function readNetworkMessage(method: string, raw: unknown): NetworkMessage | null {
  const params = isRecord(raw) ? raw : {}
  const requestId = typeof params.requestId === 'string' ? params.requestId : null

  if (requestId === null) {
    return null
  }

  switch (method) {
    case 'Network.requestWillBeSent': {
      const request = isRecord(params.request) ? params.request : {}

      return {
        method,
        params: {
          initiator: readInitiator(params.initiator),
          request: { method: stringOr(request.method, 'GET'), url: stringOr(request.url) },
          requestId,
          type: optionalString(params.type)
        }
      }
    }

    case 'Network.responseReceived': {
      const status = isRecord(params.response) ? Number(params.response.status) : NaN

      return { method, params: { requestId, response: { status } } }
    }

    case 'Network.loadingFailed':
      return {
        method,
        params: {
          blockedReason: optionalString(params.blockedReason),
          canceled: params.canceled === true,
          errorText: stringOr(params.errorText),
          requestId
        }
      }

    case 'Network.loadingFinished':
      return { method, params: { requestId } }

    default:
      return null
  }
}

function describeInitiator(initiator: CdpInitiator | undefined): string | undefined {
  if (!initiator) {
    return undefined
  }

  const source = initiator.url || initiator.stack?.callFrames.find(frame => frame.url)?.url
  const where = source ? sanitizeRequestUrl(source) : ''

  return where ? `${initiator.type} ${where}` : initiator.type
}

type Pending = Map<string, PendingRequest>

function failureFrom(pending: Pending, requestId: string, extra: Partial<PreviewFailedRequest>) {
  const request = pending.get(requestId)
  pending.delete(requestId)

  return request ? { ...request, ...extra } : null
}

const MESSAGE_HANDLERS: {
  [M in NetworkMethod]: (pending: Pending, params: ParamsOf<M>) => PreviewFailedRequest | null
} = {
  'Network.requestWillBeSent': (pending, params) => {
    const { url } = params.request

    // data:/blob: loads never fail on the network, and the pending map is
    // bounded so a page that never finishes requests cannot grow it.
    if (!/^(https?|file):/i.test(url) || pending.size >= MAX_PENDING_REQUESTS) {
      return null
    }

    pending.set(params.requestId, {
      initiator: describeInitiator(params.initiator),
      method: (params.request.method || 'GET').toUpperCase(),
      type: params.type,
      url: sanitizeRequestUrl(url)
    })

    return null
  },
  'Network.responseReceived': (pending, params) => {
    const { status } = params.response

    return status >= 400 ? failureFrom(pending, params.requestId, { status }) : null
  },
  'Network.loadingFailed': (pending, params) => {
    // A cancelled load (navigation away, aborted fetch) is the page's own
    // choice, not a failure worth a row.
    if (params.canceled) {
      pending.delete(params.requestId)

      return null
    }

    const error = params.blockedReason ? `blocked:${params.blockedReason}` : params.errorText || 'failed'

    return failureFrom(pending, params.requestId, { error })
  },
  'Network.loadingFinished': (pending, params) => {
    pending.delete(params.requestId)

    return null
  }
}

function handleNetworkMessage(pending: Pending, message: NetworkMessage): PreviewFailedRequest | null {
  // The mapped table keeps each handler paired with its own params; TypeScript
  // cannot correlate the union member here, so the pairing is asserted once.
  const handler = MESSAGE_HANDLERS[message.method] as (
    pending: Pending,
    params: NetworkMessage['params']
  ) => PreviewFailedRequest | null

  return handler(pending, message.params)
}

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

  const onMessage: DebuggerMessageListener = (_event, method, params) => {
    const message = readNetworkMessage(method, params)
    const request = message ? handleNetworkMessage(pending, message) : null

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

/**
 * Watches keyed by guest id, one per guest, owned by the host that started it.
 * `watchId` is the host's own id for that watch: every event carries it, so a
 * host that stops and restarts a watch can drop the late `ended` of the old one.
 */
const watches = new Map<number, { host: WebContents; watch: PreviewNetworkWatch; watchId: number }>()

/** A host renderer may only watch a `<webview>` guest it embeds. */
export function ownedPreviewGuest(host: WebContents, guest: null | undefined | WebContents): null | WebContents {
  if (!guest || guest.isDestroyed() || guest.getType() !== 'webview' || guest.hostWebContents !== host) {
    return null
  }

  return guest
}

export const PREVIEW_NETWORK_EVENT_CHANNEL = 'hermes:preview-network:event'

export function startOwnedPreviewNetworkWatch(
  host: WebContents,
  guest: WebContents,
  watchId: number
): { expiresAt: number } {
  const current = watches.get(guest.id)

  if (current) {
    if (current.host !== host) {
      throw new Error('Another window is watching this page')
    }

    // The host re-asked for the watch it already has: adopt its new id.
    current.watchId = watchId

    return { expiresAt: current.watch.expiresAt }
  }

  const guestId = guest.id
  const onDestroyed = () => watches.get(guestId)?.watch.stop()

  const watch = startPreviewNetworkWatch(guest.debugger as unknown as GuestDebugger, event => {
    // Read at send time: a re-ask may have re-tagged this watch.
    const id = watches.get(guestId)?.watchId ?? watchId

    if (event.kind === 'ended') {
      guest.off('destroyed', onDestroyed)
      watches.delete(guestId)
    }

    if (!host.isDestroyed()) {
      host.send(PREVIEW_NETWORK_EVENT_CHANNEL, { event, watchId: id, webContentsId: guestId })
    }
  })

  watches.set(guestId, { host, watch, watchId })
  guest.once('destroyed', onDestroyed)

  return { expiresAt: watch.expiresAt }
}

/** Stop the host's watch on `guestId`, only if it is still the one named `watchId`. */
export function stopOwnedPreviewNetworkWatch(host: WebContents, guestId: number, watchId: number): void {
  const current = watches.get(guestId)

  if (current && current.host === host && current.watchId === watchId) {
    current.watch.stop()
  }
}
