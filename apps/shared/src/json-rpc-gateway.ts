import type { CanonicalClientIdentity } from './gateway-contract.generated.js'
import type { GatewayEvent, GatewayEventName } from './gateway-events.js'
import { GatewayTransportError, isRelayGatewayCloseCode } from './gateway-failure.js'
import { type FreshAnswer, probeGatewayLiveness } from './gateway-liveness-policy.js'
import {
  DEFAULT_HEARTBEAT_DEADLINE_MS,
  DEFAULT_HEARTBEAT_INTERVAL_MS,
  type GatewayRequestId,
  type HelloHandshakeResult,
  jsonRpcErrorReason,
  JsonRpcRequestChannel,
  type JsonRpcRequestChannelOptions,
  type JsonRpcTransport,
  type ServerRequestHandler,
  wireFrameText
} from './json-rpc-channel.js'
import type { UserDeviceDescriptor } from './user-device.js'
import { BROWSER_NATIVE_DIAL } from './websocket-url.js'

export type { GatewayEvent, GatewayEventName } from './gateway-events.js'
export type ConnectionState = 'idle' | 'connecting' | 'open' | 'closed' | 'error'

export interface SocketCloseInfo {
  code: number
  reason: string
}

export type WebSocketLike = WebSocket

export interface GatewayClientOptions {
  /** Read a session's missing frames when one skips past its cursor on an open socket (`catchUpSession`). Off by default. */
  catchUpLiveGaps?: boolean
  closedErrorMessage?: string
  connectErrorMessage?: string
  connectTimeoutMs?: number
  createRequestId?: (nextId: number) => GatewayRequestId
  heartbeatDeadlineMs?: number
  heartbeatIntervalMs?: number
  /** A server→client request handler threw; the channel already answered `-32603`. */
  onRequestHandlerError?: JsonRpcRequestChannelOptions['onRequestHandlerError']
  /** No handler accepted a server→client request; the channel already answered `-32601`. */
  onUnhandledRequest?: JsonRpcRequestChannelOptions['onUnhandledRequest']
  /** An error frame no request owns (the backend's parse-error reply). */
  onUncorrelatedError?: JsonRpcRequestChannelOptions['onUncorrelatedError']
  /** Return true to intercept the default closed-state transition. */
  onSocketClose?: (event: SocketCloseInfo) => boolean | void
  /** Fetch `session.events.since` after a reconnect (default). Off for notification-only feeds whose peer never answers RPCs. */
  replay?: boolean
  replySurface?: JsonRpcRequestChannelOptions['replySurface']
  requestIdPrefix?: string
  requestTimeoutMs?: number
  /**
   * In-flight-work signal for the channel's stall probe (see
   * `JsonRpcRequestChannelOptions.workingSessionCount`). Every gateway client
   * gets the probe — the 45 s blind interval is shared by desktop and web —
   * and clients without a session store (web, defaults to 0) answer the
   * policy's question "is a turn running?" with "no", so a probe failure
   * drops on the first failure. The Desktop passes `$workingSessionIds`.
   */
  workingSessionCount?: () => number
  /**
   * Ask the dialed gateway something on a new connection (`FreshAnswer`; `dialedUrl` carries no credential).
   * With it, silence closes this client's socket only when the gateway answers there and not here.
   */
  freshAnswer?: (step: 'reachable' | 'session', signal: AbortSignal, dialedUrl: string) => Promise<boolean>
  /** The gateway behind the open socket stopped answering anyone (true) / that check ended (false). */
  onSilence?: (silent: boolean) => void
  socketFactory?: (url: string) => WebSocketLike
  notConnectedErrorMessage?: string
}

const ANY = '*'
const DEFAULT_REQUEST_TIMEOUT_MS = 120_000
// `approval.respond` rides the SAME deadline the backend grants the user to
// answer: approval/context.py reads `approvals.timeout` (default 300s —
// gateway push notifications may not be seen for minutes). A shorter client
// timeout races that window: answer at t=130s and the frontend has already
// rejected its own RPC while the backend happily applies the decision — the
// desktop shows "request timed out" and freezes on a card that is actually
// resolved (#60654). Match the backend default so the client only gives up
// when the backend itself fails the approval closed.
export const APPROVAL_RESPOND_TIMEOUT_MS = 300_000

const isGatewayReady = (event: GatewayEvent): event is GatewayEvent<'gateway.ready'> => event.type === 'gateway.ready'
// Replay fetch after reconnect: bounded so a wedged backend can't hold the
// guard open; generous enough for a 512-frame ring to drain.
const REPLAY_REQUEST_TIMEOUT_MS = 10_000
/** Reads one live catch-up spends on a hole before asking for a snapshot instead. */
const LIVE_CATCH_UP_READS = 2
/** Missed events the reconnect's first answer carries: about 5 ms at 100 Mbit/s, 50 ms at 10. */
const REPLAY_PAGE_BYTES = 64 * 1024
/** Each further page, once the chat on screen has its first. */
const REPLAY_NEXT_PAGE_BYTES = 256 * 1024
// A reconnect after sleep/wake must not hang forever in 'connecting' (which
// keeps the composer disabled and stuck on "Starting Hermes..."). If the open
// handshake doesn't land in this window, fail to 'error' so callers can retry.
const DEFAULT_CONNECT_TIMEOUT_MS = 15_000

/** True for a `ws://` / `wss://` URL string — the only thing `JsonRpcGatewayClient.connect()` will dial. */
export function isGatewayWebSocketUrl(value: unknown): value is string {
  if (typeof value !== 'string') {
    return false
  }

  try {
    const protocol = new URL(value).protocol

    return protocol === 'ws:' || protocol === 'wss:'
  } catch {
    return false
  }
}

/**
 * Typed fan-out of gateway `event` notifications: per-type handlers plus a
 * `*` wildcard. Shared by the WebSocket client below and the Ink TUI's stdio
 * client so both dispatch the same way.
 */
export class GatewayEventHub {
  private readonly handlers = new Map<string, Set<(event: GatewayEvent) => void>>()

  on<K extends GatewayEventName>(type: K, handler: (event: GatewayEvent<K>) => void): () => void {
    let set = this.handlers.get(type)

    if (!set) {
      set = new Set()
      this.handlers.set(type, set)
    }

    set.add(handler as (event: GatewayEvent) => void)

    return () => set?.delete(handler as (event: GatewayEvent) => void)
  }

  onAny(handler: (event: GatewayEvent) => void): () => void {
    // ANY is a client-side wildcard, not a wire name; it never reaches the typed map.
    return this.on(ANY as GatewayEventName, handler as (event: GatewayEvent<GatewayEventName>) => void)
  }

  dispatch(event: GatewayEvent): void {
    for (const handler of this.handlers.get(event.type) ?? []) {
      handler(event)
    }

    for (const handler of this.handlers.get(ANY) ?? []) {
      handler(event)
    }
  }
}

/**
 * Bring a `JsonRpcRequestChannel` to a raw text sink — a WebSocket here, a
 * child's stdin in the TUI. Kept separate from the socket so the channel never
 * holds a reference to a specific socket generation.
 */
const socketTransport = (socket: WebSocketLike): JsonRpcTransport => ({
  send: text => {
    // A closing socket's `send` drops the frame without a word; say so, so the channel can tell.
    if (socket.readyState !== WebSocket.OPEN) {
      throw new GatewayTransportError('not_connected', 'socket is not open')
    }

    socket.send(text)
  }
})

interface SessionReplay {
  events: GatewayEvent[]
  /** Installed by a live catch-up, which releases it itself; the reconnect code leaves it alone. */
  live?: boolean
  promise: Promise<boolean>
  resolve: (valid: boolean) => void
  /**
   * A same-epoch `snapshot_required` stopped this window but the cursor still gates the frames
   * parked behind it. Retire it after the flush, if nothing newer moved it on.
   */
  retireAfterFlush?: boolean
}

/**
 * One session's replay window, as either replay transport answers it: the ``session.events.since``
 * result, or one ``client.hello`` ``per_session_replay`` entry (which adds ``session_id`` and the
 * per-session ``error`` its owner reports when that window could not be answered at all).
 */
interface ReplayFrame {
  epoch?: string
  error?: string | null
  events?: GatewayEvent[]
  latest_seq?: number
  replay_epoch?: unknown
  /** The size limit left newer events out: read on from the last seq. */
  more?: boolean | null
  session_id?: string
  snapshot_required?: unknown
  truncated?: boolean
}

/**
 * Most reconnect cursors one client keeps (least recently advanced retire first). Owners keep
 * replay rings for at most 64 sessions (`tui_gateway/event_replay.py::_REPLAY_SESSIONS_MAX`), so a
 * cursor idle behind this many busier sessions is almost never still servable. Retiring it says
 * so the way the owner would: a `session.replay_gap`, after which a pane still showing that
 * session re-snapshots (exactly what `snapshot_required` asks for); nothing is silently lost.
 */
export const REPLAY_CURSOR_MAX = 256

/**
 * The backend a dial URL names, without its per-dial credentials or nonces: a Webapp or Desktop
 * dial carries a fresh one-use `ticket` (or a `token`) and native Desktop dials also mint a fresh
 * `native_dial` UUID per connection. Normalizing non-browser `native_dial` values keeps browser vs
 * native dials distinct while letting native reconnects match the same backend.
 */
const backendKey = (url: string): string => {
  try {
    const parsed = new URL(url)
    parsed.searchParams.delete('ticket')
    parsed.searchParams.delete('token')

    const nativeDial = parsed.searchParams.get('native_dial')

    if (nativeDial !== null && nativeDial !== BROWSER_NATIVE_DIAL) {
      parsed.searchParams.set('native_dial', 'native')
    }

    return parsed.toString()
  } catch {
    return url
  }
}

/** Replay refusal reasons that prove the canonical owner no longer has the session:
 *  its runtime is gone (`not_found`), or the local receipt it restores from is
 *  absent (`receipt_missing`, a purged session — terminal, unlike the retryable
 *  `storage_unavailable`). A cursor retired for one of these is never re-asked. */
const REPLAY_GONE_REASONS: Record<string, true> = { not_found: true, receipt_missing: true }

/** The canonical owner's typed refusal for a session it no longer has. */
const replaySessionGone = (error: unknown): boolean => {
  const reason = jsonRpcErrorReason(error)

  return typeof reason === 'string' && REPLAY_GONE_REASONS[reason] === true
}

export class JsonRpcGatewayClient {
  private socket: WebSocketLike | null = null
  private cancelConnect: ((reason: GatewayTransportError) => void) | null = null
  private state: ConnectionState = 'idle'
  private lastClose: SocketCloseInfo | null = null
  private readonly channel: JsonRpcRequestChannel
  private readonly events = new GatewayEventHub()
  /** Last observed event seq per session_id — drives lossless reconnect replay. */
  private lastSeenSeq = new Map<string, number>()
  /** Where a later attach snapshot already brought a session past its cursor: those frames are not missing. */
  private snapshotSeq = new Map<string, { epoch: string; seq: number }>()
  /** Invalidates an interrupted replay so its async cleanup cannot own a replacement socket. */
  private replayGeneration = 0
  /**
   * While a replay fetch is in flight, live seq'd frames for the sessions
   * being replayed are parked here instead of dispatching immediately.
   * Without this hold, a live frame racing the replay response is dispatched
   * twice (once live, once when the replay returns the same seq) or, worse,
   * advances the watermark so the gap events the replay carries get skipped.
   */
  private replayHold: Map<string, SessionReplay> | null = null
  /**
   * Server process identity for the replay contract (from gateway.ready /
   * session.events.since). Seq counters are in-process on the backend, so a
   * restart resets them while we still hold high watermarks — without this
   * check events_since(sid, 97) returns [] + truncated=false forever and we
   * silently believe nothing was missed.
   */
  private replayEpoch: string | null = null
  /** Canonical authorities number events per session; a session's own epoch outranks the process one. */
  private replayEpochBySession = new Map<string, string>()
  /** The backend (dial URL without its credential) being dialed; what ``helloBackendUrl`` is compared against. */
  private dialedUrl: string | null = null
  /**
   * The URL whose ``gateway.ready`` advertised ``resumed_handshake`` — the backend serves the folded
   * handshake. Remembered so the NEXT reconnect can arm its replay for the fold (one request carrying
   * every watermark) instead of racing it with one ``session.events.since`` per session. Null until a
   * ready frame proves it, so every other backend keeps the open-time fan-out unchanged.
   */
  private helloBackendUrl: string | null = null
  /**
   * Replay generation whose per-session requests wait for the ready frame because this reconnect was
   * armed for the fold (``client.hello``) — the fold's answer fills the same hold, and a backend that
   * answers it with an error (or whose ready does not advertise it after all) gets the fan-out instead.
   */
  private deferredReplay: number | null = null
  /** Bounds the wait for the ready frame on a generation armed for the fold. */
  private deferredReplayTimer: ReturnType<typeof setTimeout> | null = null
  private readonly stateHandlers = new Set<(state: ConnectionState) => void>()
  private readonly capabilityHandlers = new Set<() => void>()
  private readonly options: Required<
    Omit<
      GatewayClientOptions,
      'freshAnswer' | 'onRequestHandlerError' | 'onSilence' | 'onUncorrelatedError' | 'onUnhandledRequest' | 'socketFactory'
    >
  > &
    Pick<GatewayClientOptions, 'onRequestHandlerError' | 'onUncorrelatedError' | 'onUnhandledRequest' | 'socketFactory'>
  /** What `probeGatewayLiveness` reads off this client (`LivenessTarget`). */
  readonly freshAnswer?: FreshAnswer
  readonly onSilence?: (silent: boolean) => void

  /**
   * This client is the Desktop app on the backend's own machine, read at each socket open
   * (`JsonRpcRequestChannelOptions.desktopLocal`). Only the Desktop's client knows; others are not.
   */
  protected isDesktopLocal(): boolean {
    return false
  }

  /**
   * This client is about to close its own live socket (never a peer close), once per socket, while
   * the generation is still bound. The server only sees an unexplained close code (1005), so an
   * app override records *reason* where its support logs live; a no-op by default.
   */
  protected onClientClose(_reason: string): void {}

  /** A diagnostic hook never aborts the close it reports. */
  private reportClientClose(reason: string): void {
    try {
      this.onClientClose(reason)
    } catch {
      // ignore
    }
  }

  /** Synchronously known client identity included in `client.hello.capabilities`; none by default. */
  protected clientIdentitySync(): CanonicalClientIdentity | null {
    const identity = this.clientIdentity()

    if (identity && typeof (identity as PromiseLike<unknown>).then === 'function') {
      void Promise.resolve(identity).catch(() => undefined)

      return null
    }

    return identity as CanonicalClientIdentity | null
  }

  /** Which client this is, announced once per connection on its first `gateway.ready` (`JsonRpcRequestChannelOptions.clientIdentity`); none by default. */
  protected clientIdentity(): CanonicalClientIdentity | null | Promise<CanonicalClientIdentity | null> {
    return null
  }

  /**
   * The user's own computer this client offers a backend on another machine
   * (`JsonRpcRequestChannelOptions.userDevice`); none by default. Only the Desktop's client offers one.
   */
  protected userDevice(): UserDeviceDescriptor | null | Promise<UserDeviceDescriptor | null> {
    return null
  }

  constructor(options: GatewayClientOptions = {}) {
    this.options = {
      catchUpLiveGaps: options.catchUpLiveGaps ?? false,
      closedErrorMessage: options.closedErrorMessage ?? 'WebSocket closed',
      connectErrorMessage: options.connectErrorMessage ?? 'WebSocket connection failed',
      connectTimeoutMs: options.connectTimeoutMs ?? DEFAULT_CONNECT_TIMEOUT_MS,
      createRequestId: options.createRequestId ?? ((nextId: number) => `${options.requestIdPrefix ?? 'r'}${nextId}`),
      heartbeatDeadlineMs: options.heartbeatDeadlineMs ?? DEFAULT_HEARTBEAT_DEADLINE_MS,
      heartbeatIntervalMs: options.heartbeatIntervalMs ?? DEFAULT_HEARTBEAT_INTERVAL_MS,
      notConnectedErrorMessage: options.notConnectedErrorMessage ?? 'gateway not connected',
      onSocketClose: options.onSocketClose ?? (() => false),
      replay: options.replay ?? true,
      replySurface: options.replySurface ?? null,
      requestIdPrefix: options.requestIdPrefix ?? 'r',
      onRequestHandlerError: options.onRequestHandlerError,
      onUncorrelatedError: options.onUncorrelatedError,
      onUnhandledRequest: options.onUnhandledRequest,
      requestTimeoutMs: options.requestTimeoutMs ?? DEFAULT_REQUEST_TIMEOUT_MS,
      workingSessionCount: options.workingSessionCount ?? (() => 0),
      socketFactory: options.socketFactory
    }
    this.onSilence = options.onSilence

    if (options.freshAnswer) {
      const ask = options.freshAnswer
      this.freshAnswer = (step, signal) => ask(step, signal, this.dialedUrl ?? '')
    }

    this.channel = new JsonRpcRequestChannel({
      clientIdentity: () => this.clientIdentity(),
      replySurface: this.options.replySurface,
      createRequestId: this.options.createRequestId,
      desktopLocal: () => this.isDesktopLocal(),
      heartbeatDeadlineMs: this.options.heartbeatDeadlineMs,
      heartbeatIntervalMs: this.options.heartbeatIntervalMs,
      // Desktop/web and the TUI alike count any inbound frame as liveness
      // (#115251): streamed deltas are life; only a silent drop trips the
      // deadline.
      heartbeatLiveness: 'any-inbound',
      helloHandshake: {
        params: () => this.helloParams(),
        onResult: result => this.applyHelloFold(result),
        onUnsupported: () => this.fanOutDeferredReplay(),
        timeoutMs: REPLAY_REQUEST_TIMEOUT_MS
      },
      onCapabilitiesChange: () => {
        for (const handler of this.capabilityHandlers) {
          handler()
        }
      },
      onEvent: event => this.handleEvent(event),
      onHeartbeatFailure: error => this.invalidate(error.message, `heartbeat: ${error.message}`),
      onRequestHandlerError: this.options.onRequestHandlerError,
      onUncorrelatedError: this.options.onUncorrelatedError,
      onUnhandledRequest: this.options.onUnhandledRequest,
      ...(this.freshAnswer && { probeLiveness: () => probeGatewayLiveness(this) }),
      requestTimeoutMs: this.options.requestTimeoutMs,
      userDevice: () => this.userDevice(),
      workingSessionCount: this.options.workingSessionCount
    })
  }

  get connectionState(): ConnectionState {
    return this.state
  }

  /** Code and reason of the most recent socket close event on this client, cleared on each connect(). */
  get lastSocketClose(): SocketCloseInfo | null {
    return this.lastClose
  }

  /**
   * Ms this client has seen no inbound frame (0 before the first attach).
   * Read at the close edge it is how long the transport was already gone
   * while the user watched.
   */
  get silenceMs(): number {
    return this.channel.silenceMs
  }

  /** The connected canonical owner admits `clarify_batch` on `prompt.submit` (`client.capabilities`). */
  protected get backendClarifyBatch(): boolean {
    return this.channel.clarifyBatch
  }

  /** The connected backend keeps `client.activity` reports (`client.capabilities`); send none otherwise. */
  get clientActivity(): boolean {
    return this.channel.clientActivity
  }

  /** The connected backend keeps a connection-level presence record (`client_activity_connection`). */
  get clientActivityConnection(): boolean {
    return this.channel.clientActivityConnection
  }

  /** The connected backend supports cursor-paged `projects.tree` / `projects.project_sessions` (`client.capabilities`). */
  get projectSessionsPaging(): boolean {
    return this.channel.projectSessionsPaging
  }

  /** Resolves once the connected backend's `client.capabilities` handshake has settled. */
  waitForCapabilities(): Promise<void> {
    return this.channel.waitForCapabilities()
  }

  /** Re-send the user device declaration (the setting changed); a no-op off a `device_bridge` backend. */
  redeclareDevice(): void {
    this.channel.redeclareDevice()
  }

  async connect(wsUrl: string): Promise<void> {
    // Refuse garbage; WebSocket coerces non-strings into
    // `ws://<origin>/[object%20Object]` (#68250 stale-emit boot loop).
    const invalidUrl = () => {
      const got = typeof wsUrl === 'string' ? JSON.stringify(wsUrl) : `type "${typeof wsUrl}"`

      return new Error(`gateway connect() requires a ws:// or wss:// URL string, got ${got}`)
    }

    if (!isGatewayWebSocketUrl(wsUrl)) {
      throw invalidUrl()
    }

    if ((this.socket && this.socket.readyState === WebSocket.OPEN) || this.state === 'connecting') {
      return
    }

    const dialed = backendKey(wsUrl)

    if (this.dialedUrl !== dialed) {
      // A different backend: what the previous one advertised says nothing about this one.
      this.helloBackendUrl = null
    }

    this.dialedUrl = dialed
    this.lastClose = null
    this.setState('connecting')

    let socket: WebSocketLike

    try {
      socket = this.options.socketFactory?.(wsUrl) ?? new WebSocket(wsUrl)
    } catch (error) {
      this.setState('error')
      throw error
    }

    const transport = socketTransport(socket)
    this.socket = socket
    this.channel.stopHeartbeat()

    socket.addEventListener('message', message => {
      if (this.socket !== socket) {
        return
      }

      const text = wireFrameText(message.data)

      if (text !== null) {
        this.channel.handleFrame(text)
      }
    })

    socket.addEventListener('close', event => {
      if (this.socket !== socket) {
        return
      }

      const closeInfo: SocketCloseInfo = {
        code: event.code,
        reason: typeof event.reason === 'string' ? event.reason : ''
      }
      this.lastClose = closeInfo

      if (this.options.onSocketClose(closeInfo)) {
        return
      }

      this.dropSocket(new GatewayTransportError('disconnected', this.closeErrorMessage(closeInfo)))
    })

    await new Promise<void>((resolve, reject) => {
      let settled = false
      let timer: ReturnType<typeof setTimeout> | undefined

      const cleanup = () => {
        if (timer !== undefined) {
          clearTimeout(timer)
        }

        socket.removeEventListener('open', onOpen)
        socket.removeEventListener('error', onError)
        socket.removeEventListener('close', onClose)
        if (this.cancelConnect === cancel) {
          this.cancelConnect = null
        }
      }

      const cancel = (reason: GatewayTransportError) => {
        settled = true
        cleanup()
        reject(reason)
      }

      const onOpen = () => {
        if (settled || this.socket !== socket) {
          return
        }

        settled = true
        cleanup()
        this.channel.attach(transport)
        // Install session barriers before open listeners can start history
        // reads. Replay stays fire-and-forget; connect latency is unchanged.
        this.startReplay()
        this.setState('open')
        resolve()
      }

      // Every rejection below names its failure class. The boot overlay renders this message verbatim, and
      // a bare connectErrorMessage collapses "server refused the token", "TLS/DNS/refused before open" and
      // "nothing answered" into one sentence nobody can act on (#41566).
      const onError = () => {
        if (settled || this.socket !== socket) {
          return
        }

        settled = true
        cleanup()
        this.setState('error')
        // A browser/renderer 'error' event carries no detail; the class is the message.
        reject(this.connectFailure('WebSocket error before open'))
      }

      // A server that closes during the handshake (auth gate, 4401/4403)
      // may never fire `error`; without this the caller waits out the
      // connect timeout for a verdict the socket already delivered. The
      // permanent close listener above normally already dropped the socket
      // and moved the generation to 'closed'; the branch below only runs
      // when `onSocketClose` intercepted that transition and left the
      // half-open socket bound.
      const onClose = (event: CloseEvent) => {
        if (settled) {
          return
        }

        settled = true
        cleanup()

        if (this.socket === socket) {
          this.socket = null
          this.setState('error')
        }

        reject(
          this.connectFailure(
            `WebSocket closed during handshake: code ${event.code}${event.reason ? ` ${event.reason}` : ''}`
          )
        )
      }

      this.cancelConnect = cancel
      socket.addEventListener('open', onOpen, { once: true })
      socket.addEventListener('error', onError, { once: true })
      socket.addEventListener('close', onClose, { once: true })

      if (this.options.connectTimeoutMs > 0) {
        timer = setTimeout(() => {
          if (settled) {
            return
          }

          settled = true
          cleanup()

          // Drop the half-open socket so the next connect() starts clean
          // instead of short-circuiting on a zombie 'connecting' state.
          if (this.socket === socket) {
            this.reportClientClose(`handshake timeout: no open within ${this.options.connectTimeoutMs} ms`)

            try {
              socket.close()
            } catch {
              // ignore
            }

            this.socket = null
            this.setState('error')
          }

          reject(this.connectFailure(`no WebSocket open within ${this.options.connectTimeoutMs} ms`))
        }, this.options.connectTimeoutMs)
      }
    })
  }

  private connectFailure(detail: string): Error {
    return new GatewayTransportError('unreachable', `${this.options.connectErrorMessage} (${detail})`)
  }

  private closeErrorMessage(close: SocketCloseInfo): string {
    if (!isRelayGatewayCloseCode(close.code)) {
      return this.options.closedErrorMessage
    }

    const detail = close.reason ? `code ${close.code}: ${close.reason}` : `code ${close.code}`

    return `${this.options.closedErrorMessage} (${detail})`
  }

  /** *reason* names why this client closes its own socket (`onClientClose`). */
  close(reason = 'close'): void {
    this.invalidate(this.options.closedErrorMessage, reason)
  }

  /**
   * Invalidate the current socket generation after an ambiguous transport
   * outcome. The outer connection owner decides whether/when to reconnect.
   * *reason* (default: *message*) is reported once to `onClientClose`.
   */
  invalidate(message = this.options.closedErrorMessage, reason = message): void {
    const socket = this.socket

    if (!socket) {
      return
    }

    // A socket the peer already refused or closed (a 403 handshake fires `error` with the socket
    // CLOSED) is only dropped here: this client did not close it.
    if (socket.readyState === WebSocket.CONNECTING || socket.readyState === WebSocket.OPEN) {
      this.reportClientClose(reason)
    }

    // Drop the generation BEFORE closing: a synchronous `close` event from
    // the socket must hit the identity guard and not run the default
    // closed-path a second time on top of whatever the owner redialed.
    // A local close need not deliver a socket event. Keep peer closes on
    // the handshake listener so their close code and reason reach the caller.
    const error = new GatewayTransportError('disconnected', message)
    this.cancelConnect?.(error)
    this.dropSocket(error)

    try {
      socket.close()
    } catch {
      // The generation was already invalidated; the reconnect owner can redial.
    }
  }

  on<K extends GatewayEventName>(type: K, handler: (event: GatewayEvent<K>) => void): () => void {
    return this.events.on(type, handler)
  }

  onAny(handler: (event: GatewayEvent) => void): () => void {
    return this.events.onAny(handler)
  }

  onEvent(handler: (event: GatewayEvent) => void): () => void {
    return this.onAny(handler)
  }

  /**
   * Server→client requests (clarify, approval, sudo, …). Live frames and
   * `open_requests` re-delivered after a reconnect both arrive here; the
   * latter carry `replayed: true`.
   */
  onRequest(handler: ServerRequestHandler): () => void {
    return this.channel.onRequest(handler)
  }

  /** Notify when `clientActivity` or `clientActivityConnection` flips to `true` after a handshake answer. */
  onCapabilitiesChange(handler: () => void): () => void {
    this.capabilityHandlers.add(handler)

    return () => this.capabilityHandlers.delete(handler)
  }

  onState(handler: (state: ConnectionState) => void): () => void {
    this.stateHandlers.add(handler)
    handler(this.state)

    return () => this.stateHandlers.delete(handler)
  }

  request<T>(
    method: string,
    params: Record<string, unknown> = {},
    timeoutMs = this.options.requestTimeoutMs,
    signal?: AbortSignal
  ): Promise<T> {
    const notConnected = () => new GatewayTransportError('not_connected', this.options.notConnectedErrorMessage)

    if (!this.socket || this.socket.readyState !== WebSocket.OPEN) {
      return Promise.reject(notConnected())
    }

    return this.channel.request<T>(method, params, timeoutMs, signal, notConnected)
  }

  /**
   * The app is restoring a chat from an attach snapshot that reaches *seq*: events up to there are not
   * missing. Only for a caller that shows the snapshot; the cursor itself never skips events
   * (`seedReplayCursor`).
   */
  noteSnapshotShown(sid: string, epoch: string, seq: number): void {
    if (this.lastSeenSeq.has(sid)) {
      this.snapshotSeq.set(sid, { epoch, seq })
    }
  }

  private handleEvent(event: GatewayEvent): void {
    if (isGatewayReady(event)) {
      // This backend serves the folded handshake: remember it so the NEXT reconnect arms its replay
      // for the fold. The channel already opened this generation with `client.hello` (it reads the
      // ready frame first) or, when the flag is absent, with the capabilities probe — in which case
      // the windows the fold would have carried go out one session at a time.
      if (event.payload?.resumed_handshake === true) {
        this.helloBackendUrl = this.dialedUrl
        this.clearDeferredReplayTimer()
      } else {
        this.fanOutDeferredReplay()
      }

      if (event.payload?.heartbeat === true) {
        this.channel.startHeartbeat()
      }

      const epoch = event.payload?.replay_epoch

      if (typeof epoch === 'string' && epoch) {
        this.adoptReplayEpoch(epoch)
      }
    }

    const sid = event.session_id
    const seqValue = event.seq

    if (this.replayHold && sid && typeof seqValue === 'number' && this.replayHold.has(sid)) {
      // Replay in flight for this session: park the frame; flushReplayHold
      // dispatches it after the replayed gap, gated on seq.
      this.replayHold.get(sid)?.events.push(event)

      return
    }

    if (sid && typeof seqValue === 'number' && this.opensLiveGap(sid, seqValue, event.replay_epoch)) {
      void this.readLiveGap(sid, [event])

      return
    }

    // Parked frames adopt their epoch when flushed, after the replayed gap.
    if (sid) { this.adoptSessionReplayEpoch(sid, event.replay_epoch) }
    this.recordSeq(event)
    this.dispatchEvent(event)
  }

  /** The seq the next live frame should follow, in a canonical session's own numbering. */
  private liveCursor(sid: string): number | undefined {
    const cursor = this.lastSeenSeq.get(sid)
    const snapshot = this.snapshotSeq.get(sid)

    if (cursor === undefined || !snapshot) {
      return cursor
    }

    if (snapshot.seq > cursor && snapshot.epoch === this.replayEpochBySession.get(sid)) {
      return snapshot.seq
    }

    this.snapshotSeq.delete(sid)

    return cursor
  }

  /** True when a live frame skips past the cursor in the same numbering: the frames between were lost. */
  private opensLiveGap(sid: string, seq: number, epoch: unknown): boolean {
    if (!this.options.catchUpLiveGaps || !epoch || epoch !== this.replayEpochBySession.get(sid)) {
      return false
    }

    const cursor = this.liveCursor(sid)

    return cursor !== undefined && seq > cursor + 1
  }

  /**
   * Ask one session's owner, on the open socket, for whatever it numbered past this client's cursor.
   * A lost last frame leaves no hole to notice, so the Desktop calls this for a turn that went quiet;
   * an answer with nothing newer changes nothing. Never resends anything.
   */
  async catchUpSession(sid: string): Promise<void> {
    const known = this.liveCursor(sid) !== undefined && this.replayEpochBySession.has(sid)

    if (known && !this.replayHold?.has(sid)) {
      await this.readLiveGap(sid, [])
    }
  }

  /**
   * Read one session's missing frames and apply them in order. Only that session's live frames wait
   * behind the read. Frames that park meanwhile can show a hole the answer did not cover; one still
   * open after the last read is named as a `session.replay_gap`, never silently skipped.
   */
  private async readLiveGap(sid: string, parked: GatewayEvent[]): Promise<void> {
    const generation = this.replayGeneration
    let resolve!: (valid: boolean) => void

    const promise = new Promise<boolean>(settle => {
      resolve = settle
    })

    this.replayHold ??= new Map()
    this.replayHold.set(sid, { events: parked, live: true, promise, resolve })

    this.channel.liveReads.add(sid)

    for (let read = 0; read < LIVE_CATCH_UP_READS && (read === 0 || this.heldHole(sid)); read += 1) {
      await this.fetchSessionReplay(sid, this.liveCursor(sid) ?? 0, generation, false, true)

      if (this.replayGeneration !== generation) {
        return
      }
    }

    this.channel.liveReads.delete(sid)

    try {
      if (this.heldHole(sid)) {
        const epoch = this.replayEpochBySession.get(sid)

        this.dispatchEvent({
          type: 'session.replay_gap',
          session_id: sid,
          replay_epoch: epoch,
          payload: { replay_epoch: epoch }
        })
      }
    } finally {
      this.finishSessionReplay(sid, generation, false)
    }
  }

  /** True when *sid*'s parked frames still skip a number (a `snapshot_required` answer already said so). */
  private heldHole(sid: string): boolean {
    const replay = this.replayHold?.get(sid)
    const epoch = this.replayEpochBySession.get(sid)
    let cursor = this.liveCursor(sid)

    if (!replay || replay.retireAfterFlush || cursor === undefined) {
      return false
    }

    for (const event of replay.events) {
      if (event.replay_epoch !== epoch || (event.seq ?? 0) > cursor + 1) {
        return event.replay_epoch === epoch
      }

      cursor = Math.max(cursor, event.seq ?? 0)
    }

    return false
  }

  /**
   * Track each session's last observed event seq. Events without a seq
   * (legacy backend, session-less globals) leave the map untouched.
   */
  private recordSeq(event: GatewayEvent): void {
    const sid = event.session_id
    const seq = event.seq

    if (!sid || typeof seq !== 'number' || !Number.isFinite(seq)) {
      return
    }

    const prev = this.lastSeenSeq.get(sid) ?? 0

    if (seq > prev) {
      this.advanceCursor(sid, seq)
    }
  }

  /** An idle attachment may never see a live frame before disconnect. Its snapshot is
   * a starting point (including zero), never permission to skip or rewind observed events. */
  protected seedReplayCursor(sid: string, epoch: string, seq: unknown): void {
    if (!this.options.replay || !epoch || this.lastSeenSeq.has(sid) || this.replayHold?.has(sid)) { return }
    if (typeof seq !== 'number' || !Number.isSafeInteger(seq) || seq < 0) { return }

    this.adoptSessionReplayEpoch(sid, epoch)
    this.advanceCursor(sid, seq)
  }

  /** Move a session's cursor to `seq` as its most recent; retire the least recently advanced. */
  private advanceCursor(sid: string, seq: number): void {
    this.lastSeenSeq.delete(sid)
    this.lastSeenSeq.set(sid, seq)

    for (const oldest of this.lastSeenSeq.keys()) {
      if (this.lastSeenSeq.size <= REPLAY_CURSOR_MAX) { break }

      // A replay in flight still owns its cursor; it is retired by a later advance.
      if (this.replayHold?.has(oldest)) { continue }

      const latest = this.lastSeenSeq.get(oldest)
      const epoch = this.replayEpochBySession.get(oldest)
      this.lastSeenSeq.delete(oldest)
      this.replayEpochBySession.delete(oldest)
      this.dispatchEvent({ type: 'session.replay_gap', session_id: oldest, payload: { replay_epoch: epoch, latest_seq: latest } })
    }
  }

  /** Test/telemetry hook: current last-seen seq map snapshot. */
  getSeqWatermarks(): Record<string, number> {
    return Object.fromEntries(this.lastSeenSeq)
  }

  /**
   * Wait for this session's reconnect replay AND parked live frames to dispatch.
   * True includes bounded timeout/unsupported-method fallback and an epoch
   * change on the still-open socket (backend restart: nothing will replay, so
   * REST is authoritative); false means the socket was lost and a pending
   * history read must be abandoned (the next open re-reads).
   * Unobserved sessions and replay-disabled feeds have no barrier.
   */
  sessionReplayBarrier(sessionId: string): Promise<boolean> | undefined {
    const pending = this.replayHold?.get(sessionId)?.promise

    if (pending) {
      return pending
    }

    // A history response can beat the replacement connection itself. Don't
    // publish ahead of a replay that will only be installed on the next open.
    if (this.options.replay && this.lastSeenSeq.has(sessionId) && this.socket?.readyState !== WebSocket.OPEN) {
      return Promise.resolve(false)
    }

    return undefined
  }

  /**
   * After a reconnect, ask the gateway to replay every event newer than our per-session watermarks.
   * Replayed frames go through the SAME dispatchEvent path as live frames, gated on seq to avoid
   * dispatching duplicates. Best-effort: failures are swallowed (the next reconnect retries).
   *
   * Every reconnect with watermarks arms the same per-session hold (live frames for those sessions
   * park behind it, and each session's barrier resolves when its window lands). What differs is how
   * the windows are ASKED for: a backend whose earlier ready frame advertised `resumed_handshake`
   * gets the fold — the client's first frame carries the watermarks and the ONE answer carries every
   * window — so the per-session requests wait for that ready frame instead of racing it. Any other
   * backend (an older one, a transport with no session authority, a harness that sends no ready at
   * all) keeps the fire-and-forget fan-out from socket open.
   */
  private startReplay(): void {
    const generation = this.armReplayHold()

    if (generation === null) {
      return
    }

    if (this.helloBackendUrl !== null && this.helloBackendUrl === this.dialedUrl) {
      this.deferredReplay = generation
      // A ready frame that never comes must not hold the barriers past the per-session bound.
      this.deferredReplayTimer = setTimeout(() => {
        this.deferredReplayTimer = null
        this.fanOutDeferredReplay()
      }, REPLAY_REQUEST_TIMEOUT_MS)

      return
    }

    this.fetchHeldSessions(generation)
  }

  /**
   * Arm the per-session hold. Returns the replay generation the hold belongs to, or null when there
   * is nothing to replay (replay off, no watermarks to resume from, or a hold already installed).
   */
  private armReplayHold(): number | null {
    if (!this.options.replay || this.replayHold || this.lastSeenSeq.size === 0) {
      return null
    }

    const generation = ++this.replayGeneration
    // Park live frames for the sessions we're about to replay so a frame racing the answer can't
    // dispatch ahead of (or duplicate) the gap events. Sessions without watermarks are unaffected.
    const hold = new Map<string, SessionReplay>()

    for (const [sid] of this.lastSeenSeq) {
      let resolve!: (valid: boolean) => void

      const promise = new Promise<boolean>(settle => {
        resolve = settle
      })

      hold.set(sid, { events: [], promise, resolve })
    }

    this.replayHold = hold

    return generation
  }

  /** Sessions held for the reconnect; a live catch-up (`readLiveGap`) releases its own. */
  private reconnectHolds(): string[] {
    return [...(this.replayHold ?? [])].filter(([, replay]) => !replay.live).map(([sid]) => sid)
  }

  /** Fan out one `session.events.since` per held session: the reconnect replay without the fold. */
  private fetchHeldSessions(generation: number): void {
    // A hung background session must not hold a ready session's transcript.
    for (const sid of this.reconnectHolds()) {
      void this.fetchSessionReplay(sid, this.lastSeenSeq.get(sid) ?? 0, generation)
    }
  }

  private clearDeferredReplayTimer(): void {
    if (this.deferredReplayTimer !== null) {
      clearTimeout(this.deferredReplayTimer)
      this.deferredReplayTimer = null
    }
  }

  /**
   * A reconnect was armed for the fold but it will not happen — the backend answered `client.hello`
   * with an error, its ready frame did not advertise the fold after all, or no ready came in time.
   * Ask the SAME socket one session at a time; never redial.
   */
  private fanOutDeferredReplay(): void {
    const generation = this.deferredReplay

    this.deferredReplay = null
    this.clearDeferredReplayTimer()

    if (generation !== null && this.replayGeneration === generation) {
      this.fetchHeldSessions(generation)
    }
  }

  /**
   * Optional profile routing hook for subclasses that multiplex sibling profiles onto one socket.
   * Return `undefined` for the launch profile, a non-empty profile name to route this watermark
   * to that sibling, or `null` when the cursor's owner cannot be resolved (omit it from the fold
   * rather than sending it to the launch profile).
   */
  protected resolveHelloReplayProfile(_sessionId: string, _epoch: string | undefined): string | null | undefined {
    return undefined
  }

  /** The session whose missed events a reconnect should bring first; none by default. */
  protected replayFirst(): string | undefined {
    return undefined
  }

  /**
   * The folded handshake's params: this client's capabilities and, when this generation's replay
   * waits for the fold, the held sessions' watermarks and the per-session epochs it holds — the
   * qualifier the per-session `session.events.since` sends as `replay_epoch`. A generation whose
   * replay already fanned out at open (or has none) sends no watermarks, so nothing is replayed twice.
   */
  private helloParams(): Record<string, unknown> {
    const held = this.deferredReplay !== null && this.deferredReplay === this.replayGeneration ? this.replayHold : null
    const watermarks: Record<string, number> = {}
    const epochs: Record<string, string> = {}
    const sessionProfiles: Record<string, string> = {}

    // The budget is spent in this order: the chat the user looks at first, then the most recently busy.
    const first = this.replayFirst()
    const order = (held ? this.reconnectHolds() : []).reverse().sort((a, b) => Number(b === first) - Number(a === first))

    for (const sid of order) {
      const epoch = this.replayEpochBySession.get(sid)
      const profile = this.resolveHelloReplayProfile(sid, epoch)

      if (profile === null) {
        continue
      }

      watermarks[sid] = this.lastSeenSeq.get(sid) ?? 0

      if (epoch) {
        epochs[sid] = epoch
      }

      if (typeof profile === 'string' && profile.length > 0) {
        sessionProfiles[sid] = profile
      }
    }

    const client = this.clientIdentitySync()

    return {
      capabilities: { server_requests: true, ...(client ? { client } : {}) },
      watermarks,
      ...(this.channel.replayPaging && order.length > 0 ? { replay_budget_bytes: REPLAY_PAGE_BYTES } : {}),
      ...(this.replayEpoch ? { replay_epoch: this.replayEpoch } : {}),
      ...(Object.keys(epochs).length > 0 ? { session_epochs: epochs } : {}),
      ...(Object.keys(sessionProfiles).length > 0 ? { session_profiles: sessionProfiles } : {})
    }
  }

  /**
   * Apply the folded answer: every session's window through the SAME path the per-session replay
   * uses (epoch rules, truncated skip, seq-gated dispatch), then release whatever is still parked.
   * A held session the answer carries no window for still releases its barrier, so a reader never
   * waits on a window that will not come.
   */
  private applyHelloFold(result: HelloHandshakeResult): void {
    const generation = this.deferredReplay

    this.deferredReplay = null
    this.clearDeferredReplayTimer()

    if (generation === null || this.replayGeneration !== generation) {
      return
    }

    const windows = Array.isArray(result.per_session_replay) ? (result.per_session_replay as unknown[]) : []
    // Windows the size limit cut: their hold stays until the last page, the first one asked for first.
    const paged = new Set<string>()
    let firstError: unknown
    let hasError = false

    try {
      for (const entry of windows) {
        if (this.replayGeneration !== generation) {
          return
        }

        const window = (entry ?? {}) as ReplayFrame
        const sid = typeof window.session_id === 'string' ? window.session_id : ''

        if (sid && this.replayHold?.has(sid)) {
          try {
            this.applyReplayWindow(sid, window, generation)

            if (window.more === true && window.snapshot_required !== true) {
              paged.add(sid)
            }
          } catch (error) {
            if (!hasError) {
              firstError = error
              hasError = true
            }
          }
        }
      }
    } finally {
      const flushError = this.finishHelloHolds(paged, generation)

      if (flushError !== undefined && !hasError) {
        firstError = flushError
        hasError = true
      }
    }

    if (hasError) {
      throw firstError
    }
  }

  /** Kick off follow-up pages for cut windows and release holds for every other held session. */
  private finishHelloHolds(paged: ReadonlySet<string>, generation: number): unknown {
    let firstError: unknown
    let hasError = false

    for (const sid of paged) {
      void this.fetchSessionReplay(sid, this.lastSeenSeq.get(sid) ?? 0, generation, true)
    }

    for (const sid of this.reconnectHolds()) {
      if (this.replayGeneration !== generation) {
        break
      }

      if (paged.has(sid)) {
        continue
      }

      try {
        this.flushHeldAndRetire(sid, generation, this.replayHold?.get(sid)?.retireAfterFlush === true)
      } catch (error) {
        if (!hasError) {
          firstError = error
          hasError = true
        }
      }
    }

    return hasError ? firstError : undefined
  }

  /**
   * Apply one session's replay window — the epoch rules, the truncated skip and the seq-gated
   * dispatch every replay path shares. `error` is the owner's per-session refusal when the window
   * could not be answered at all; nothing else in the window is trustworthy then.
   */
  private applyReplayWindow(sid: string, window: ReplayFrame | undefined, generation: number): void {
    if (window?.error) {
      // A gone-session reason is an answer, not a lost request: the session is gone (deleted,
      // pruned), nothing will ever replay under that cursor, and keeping it re-asks on every
      // reconnect for the client's whole lifetime. Any other refusal, `storage_unavailable`
      // included, keeps the cursor — the next reconnect re-asks.
      if (typeof window.error === 'string' && REPLAY_GONE_REASONS[window.error] === true) {
        this.lastSeenSeq.delete(sid)
        this.replayEpochBySession.delete(sid)
      }

      return
    }

    if (this.applyReplayEpochs(sid, window)) {
      return
    }

    if (window?.truncated === true) {
      // The ring evicted events between our watermark and its oldest
      // retained seq: the tail has a hole (missing message prefix, tool
      // state, or terminal event), so never paint it as the gap. Skip the
      // whole window up to the server's head; the barrier then resolves
      // true, which lets the waiting history reads (the reconnect backstop,
      // #94779) resync from the authoritative transcript. Parked live
      // frames newer than that head still dispatch when the hold flushes.
      this.skipTruncatedWindow(sid, window)

      return
    }

    if (!Array.isArray(window?.events)) {
      return
    }

    for (const event of window.events) {
      // Event handlers can synchronously invalidate and replace the socket.
      if (this.replayGeneration !== generation) {
        return
      }

      if (event?.type) {
        this.dispatchIfNewer({ ...event, replayed: true })
      }
    }
  }

  /**
   * *partial*: a first page is already applied, so what follows must arrive or be named as a gap.
   * *keepHold*: the caller releases the session's parked frames itself (`readLiveGap`).
   */
  private async fetchSessionReplay(
    sid: string,
    lastSeen: number,
    replayGeneration: number,
    partial = false,
    keepHold = false
  ): Promise<void> {
    if (this.replayGeneration !== replayGeneration) {
      return
    }

    let retireCursor = false

    try {
      // Only a canonical session's own epoch qualifies the watermark on the wire. The legacy
      // process epoch (gateway.ready) is compared with the answer's `epoch` in applyReplayEpochs.
      // An older legacy `session.events.since` refuses any other key, so sending the process
      // epoch here makes the reconnect replay fail and drops pending approval and clarify requests.
      const sessionEpochBefore = this.replayEpochBySession.get(sid)

      // `open_requests` on the answer are re-delivered by the channel itself.
      let since = lastSeen
      let result: ReplayFrame | undefined

      for (;;) {
        result = await this.request<ReplayFrame>(
          'session.events.since',
          {
            session_id: sid,
            last_seen: since,
            ...(sessionEpochBefore ? { replay_epoch: sessionEpochBefore } : {}),
            ...(partial && this.channel.replayPaging ? { max_bytes: REPLAY_NEXT_PAGE_BYTES } : {})
          },
          REPLAY_REQUEST_TIMEOUT_MS
        )

        if (this.replayGeneration !== replayGeneration || result?.more !== true) { break }

        this.applyReplayWindow(sid, result, replayGeneration)

        // A same-epoch `snapshot_required` page kept the cursor for its flush; there is no later
        // page to read under a window the authority just rejected.
        if (this.replayHold?.get(sid)?.retireAfterFlush) {
          result = undefined
          break
        }

        const reached = this.lastSeenSeq.get(sid) ?? 0

        // A backend that cannot move the cursor on has nothing more to give.
        if (reached <= since) { throw new Error('replay page did not advance') }

        since = reached
      }

      // The socket that owned this replay was dropped while its requests were
      // settling. Its results and cleanup must not consume the replacement
      // socket's replay window.
      if (this.replayGeneration !== replayGeneration) {
        return
      }

      this.applyReplayWindow(sid, result, replayGeneration)
    } catch (error) {
      // Replay is an optimization over lossy-reconnect; never surface errors. But the owner's
      // `not_found` is an answer, not a lost request: the session is gone (deleted, pruned),
      // nothing will ever replay under that cursor, and keeping it re-asked on every reconnect
      // while each session ever observed stayed in both maps for the client's lifetime.
      if (partial && this.replayGeneration === replayGeneration) {
        // Once a partial first page landed, any failure (including not_found) leaves a gap.
        // Emit top-level replay_epoch so normalizeCanonicalEvent routes recovery to the owning
        // profile before reattachment, and keep the cursor until flushReplayHold deduplicates.
        const epoch = this.replayEpochBySession.get(sid)
        retireCursor = true
        this.dispatchEvent({
          type: 'session.replay_gap',
          session_id: sid,
          ...(epoch ? { replay_epoch: epoch } : {}),
          payload: { replay_epoch: epoch }
        })
      } else if (this.replayGeneration === replayGeneration && replaySessionGone(error)) {
        retireCursor = true
      }
    } finally {
      if (!keepHold) {
        this.finishSessionReplay(sid, replayGeneration, retireCursor)
      }
    }
  }

  /**
   * Flush *sid*'s held frames, then retire its cursor only when `retireCursor` asked and neither
   * the seq nor the epoch moved while flushing. A parked frame newer than the window just dropped
   * legitimately moves the cursor on and keeps it.
   */
  private flushHeldAndRetire(sid: string, replayGeneration: number, retireCursor: boolean): void {
    const seqBefore = this.lastSeenSeq.get(sid)
    const epochBefore = this.replayEpochBySession.get(sid)

    try {
      this.flushReplayHold(sid, replayGeneration)
    } finally {
      const unchanged = this.lastSeenSeq.get(sid) === seqBefore && this.replayEpochBySession.get(sid) === epochBefore

      if (retireCursor && this.replayGeneration === replayGeneration && unchanged) {
        this.lastSeenSeq.delete(sid)
        this.replayEpochBySession.delete(sid)
      }
    }
  }

  /** Flush held frames for *sid*, retiring the cursor the window asked for if nothing moved it. */
  private finishSessionReplay(sid: string, replayGeneration: number, retireCursor: boolean): void {
    if (this.replayGeneration !== replayGeneration) {
      return
    }

    this.flushHeldAndRetire(sid, replayGeneration, retireCursor || this.replayHold?.get(sid)?.retireAfterFlush === true)
  }

  /** Adopt the replay answer's epoch identity; true when the window must not be dispatched. */
  private applyReplayEpochs(
    sid: string,
    result: { epoch?: string; latest_seq?: number; replay_epoch?: unknown; snapshot_required?: unknown } | undefined
  ): boolean {
    const epoch = result?.epoch
    const sessionEpoch = result?.replay_epoch

    if (result?.snapshot_required === true) {
      // The canonical authority could not replay our window (epoch changed,
      // ring truncated, cursor ahead). Keeping the watermark would make the
      // next reconnect believe nothing was missed; drop it and tell the
      // consumer to re-resume for a snapshot. A legacy backend reports a
      // bare `truncated` instead; that skips the window below (#100122).
      // The session's epoch goes with its cursor: it only ever qualifies that cursor, and the
      // re-resumed session's next live frame re-establishes both. Keeping it leaked one entry per
      // session ever observed on this client.
      // Route the gap by the cursor's owner even if the server now reports a new epoch.
      const ownerEpoch = this.replayEpochBySession.get(sid)
      const replay = this.replayHold?.get(sid)

      if (replay && typeof sessionEpoch === 'string' && sessionEpoch && sessionEpoch === ownerEpoch) {
        // Same numbering: the cursor still describes the events already delivered, and the live
        // frames parked behind this window overlap it. Retiring it now would let dispatchIfNewer
        // send those overlaps a second time, so leave it in place and let the hold's flush retire
        // it (finishSessionReplay) unless a newer parked frame legitimately moved it on.
        replay.retireAfterFlush = true
      } else {
        this.replayEpochBySession.delete(sid)
        this.lastSeenSeq.delete(sid)
      }

      this.dispatchEvent({
        type: 'session.replay_gap',
        session_id: sid,
        ...(ownerEpoch ? { replay_epoch: ownerEpoch } : {}),
        payload: { replay_epoch: sessionEpoch, latest_seq: result.latest_seq }
      })

      return true
    }

    if (typeof sessionEpoch === 'string' && sessionEpoch) {
      // Canonical responses also include `epoch`, but it is session-local,
      // not the legacy process identity. Never reset unrelated cursors.
      if (this.adoptSessionReplayEpoch(sid, sessionEpoch)) { return true }
    } else if (typeof epoch === 'string' && epoch && this.replayEpoch && epoch !== this.replayEpoch) {
      // The old cursor no longer describes this process's numbering.
      this.adoptReplayEpoch(epoch)

      return true
    } else if (typeof epoch === 'string' && epoch && !this.replayEpoch) {
      this.replayEpoch = epoch
    }

    return false
  }

  /** Advance the watermark past a truncated replay window without dispatching any of it. */
  private skipTruncatedWindow(sid: string, result: { events?: GatewayEvent[]; latest_seq?: number }): void {
    const seqs = (Array.isArray(result.events) ? result.events : []).map(event => event?.seq)

    const head = Math.max(
      this.lastSeenSeq.get(sid) ?? 0,
      ...[result.latest_seq, ...seqs].filter((seq): seq is number => typeof seq === 'number' && Number.isFinite(seq))
    )

    this.advanceCursor(sid, head)
  }

  /**
   * Dispatch an event only when its seq advances the session watermark.
   * Seq-less events always dispatch (no ordering contract to violate).
   */
  private dispatchIfNewer(event: GatewayEvent): void {
    const sid = event.session_id
    const seq = event.seq

    // Parked frames reach here only after the replay window has been applied.
    if (sid) { this.adoptSessionReplayEpoch(sid, event.replay_epoch) }

    if (sid && typeof seq === 'number' && Number.isFinite(seq)) {
      const prev = this.liveCursor(sid) ?? 0

      if (seq <= prev) {
        return
      }

      this.advanceCursor(sid, seq)
    }

    this.dispatchEvent(event)
  }

  /**
   * Record the server's replay epoch; on change (backend restart) the old
   * seq watermarks describe a numbering that no longer exists — clear them
   * so the next reconnect doesn't silently believe it missed nothing.
   */
  private adoptReplayEpoch(epoch: string): void {
    if (this.replayEpoch === epoch) {
      return
    }

    const changed = this.replayEpoch !== null
    this.replayEpoch = epoch

    if (changed) {
      // Sessions numbered by their own authority epoch keep their cursors.
      for (const sid of this.lastSeenSeq.keys()) {
        if (!this.replayEpochBySession.has(sid)) { this.lastSeenSeq.delete(sid) }
      }

      // Revoke requests/cursors from the old numbering, but retain live
      // frames already received on this still-open socket. The socket is
      // still ours and no replay can cover the old numbering, so waiting
      // history reads proceed: REST is the only recovery left (#94779).
      // Their continuations run after the parked frames below dispatch.
      const hold = this.cancelReplay(true)
      const generation = this.replayGeneration

      for (const replay of hold?.values() ?? []) {
        for (const event of replay.events) {
          if (this.replayGeneration !== generation) {
            return
          }

          this.dispatchIfNewer({ ...event, replayed: true })
        }
      }
    }
  }

  /** Release frames parked during a replay fetch, seq-gated against dupes. */
  private flushReplayHold(sid: string, generation: number): void {
    const replay = this.replayHold?.get(sid)

    if (!replay) {
      return
    }

    // Keep the barrier visible through dispatch, including synchronous live
    // frames emitted by a handler. Remove consumed frames before callbacks
    // can revoke this epoch and flush the remainder. Always release the hold
    // in finally so a throwing listener cannot leave later frames parked.
    try {
      while (this.replayGeneration === generation && replay.events.length) {
        this.dispatchIfNewer({ ...replay.events.shift()!, replayed: true })
      }
    } finally {
      if (this.replayGeneration === generation) {
        this.replayHold?.delete(sid)

        if (this.replayHold?.size === 0) {
          this.replayHold = null
        }

        replay.resolve(true)
      }
    }
  }

  /** Returns true when an established session numbering has changed. */
  private adoptSessionReplayEpoch(sid: string, epoch: unknown): boolean {
    if (typeof epoch !== 'string' || !epoch) { return false }
    const previous = this.replayEpochBySession.get(sid)
    const changed = previous !== undefined && previous !== epoch

    if (changed) { this.lastSeenSeq.delete(sid) }
    this.replayEpochBySession.set(sid, epoch)

    return changed
  }

  private cancelReplay(readsMayProceed: boolean): Map<string, SessionReplay> | null {
    const hold = this.replayHold
    this.replayGeneration += 1
    this.replayHold = null
    // A fold still waiting for its answer belongs to the revoked generation.
    this.deferredReplay = null
    this.clearDeferredReplayTimer()

    for (const replay of hold?.values() ?? []) {
      replay.resolve(readsMayProceed)
    }

    return hold
  }

  /** Forget the current socket generation, fail its calls, and go 'closed'. */
  private dropSocket(error: Error): void {
    // A replay belongs to the socket that started it. Detaching that socket
    // rejects its requests asynchronously, so clear its ownership now; the
    // next open can immediately schedule a replay of its own.
    this.cancelReplay(false)
    this.socket = null
    this.channel.detach(error)
    this.setState('closed')
  }

  private dispatchEvent(event: GatewayEvent): void {
    // Tag the frame with the process epoch this socket adopted so a consumer
    // holding several sockets to one backend can recognise the same event
    // arriving on each of them; the epoch is per process, not per socket.
    this.events.dispatch(this.replayEpoch ? { ...event, replayEpoch: this.replayEpoch } : event)
  }

  private setState(state: ConnectionState): void {
    if (this.state === state) {
      return
    }

    this.state = state

    for (const handler of this.stateHandlers) {
      handler(state)
    }
  }
}
