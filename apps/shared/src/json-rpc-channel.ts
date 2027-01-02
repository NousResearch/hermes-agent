import type {
  CanonicalClientIdentity,
  ClientCapabilitiesResult
} from './gateway-contract.generated.js'
import type { GatewayEvent } from './gateway-events.js'
import { GatewayTransportError, requestTimedOutText } from './gateway-failure.js'
import {
  decideLivenessForceClose,
  LIVENESS_PROBE_TIMEOUT_MS,
  LIVENESS_REPROBE_DELAY_MS,
  probeGatewayLiveness
} from './gateway-liveness-policy.js'
import { DEVICE_NOT_THIS, type UserDeviceDescriptor } from './user-device.js'

export type GatewayRequestId = number | string

export interface JsonRpcErrorPayload {
  code?: number
  data?: unknown
  message?: string
}

export interface JsonRpcFrame {
  error?: JsonRpcErrorPayload
  id?: GatewayRequestId | null
  method?: string
  params?: GatewayEvent | ServerRequestParams
  result?: unknown
}

/**
 * Params of a server→client request (`tui_gateway/server_requests.py`): the
 * backend asking the renderer a question. `session_id` names the session
 * blocked on the answer; the rest is method-specific.
 */
export interface ServerRequestParams extends Record<string, unknown> {
  session_id?: string
}

/** One inbound server→client request, as handed to a `ServerRequestHandler`. */
export interface ServerRequest<M extends string = string, P extends ServerRequestParams = ServerRequestParams> {
  id: string
  method: M
  params: P
  /**
   * Route the answer back to the backend that asked. Idempotent: the first
   * `respond` (or `fail`) wins; a request re-delivered after a reconnect
   * (`open_requests`) reuses the id, so a stale card answering twice is a
   * no-op on the wire. Returns `false` when nothing was sent (no socket is
   * bound, or the send threw): the request stays unanswered, so the caller
   * keeps its card up and a later `respond` on a reattached socket still
   * answers. Like `ServerRequestHandler`, only an explicit `false` means no.
   */
  respond: (result: Record<string, unknown>) => boolean | void
  /** Answer with a JSON-RPC error (the backend treats it as unanswered). `false` as for `respond`. */
  fail: (code: number, message: string) => boolean | void
  /**
   * "No window here shows this session" for a window-owned bridge. Sent only
   * to a backend that counts it as one client declining rather than as the
   * answer (`client.capabilities` → `declines_not_shown`); an older backend
   * settles on the first error, so there this stays silent for the owner.
   */
  decline?: (message: string) => void
  /**
   * Renderer-side tag set by the owner when a request arrives through a
   * replay (`open_requests`) rather than live; handlers that already show the
   * card can skip re-notifying.
   */
  replayed?: boolean
}

/** Handles one inbound server→client request; return `false` to decline (next handler tries). */
export type ServerRequestHandler = (request: ServerRequest) => boolean | void

const isServerRequestFrame = (frame: JsonRpcFrame): frame is JsonRpcFrame & { id: string; method: string } =>
  typeof frame.id === 'string' && typeof frame.method === 'string' && frame.method !== 'event'

/** JSON-RPC error with optional structured `data` from the gateway. */
export class JsonRpcGatewayError extends Error {
  readonly code?: number
  readonly data?: unknown

  constructor(message: string, options?: { code?: number; data?: unknown }) {
    super(message)
    this.name = 'JsonRpcGatewayError'
    this.code = options?.code
    this.data = options?.data
  }
}

/** The `reason` a gateway refusal carries in its structured error data, if any. */
export function jsonRpcErrorReason(error: unknown): unknown {
  return error instanceof JsonRpcGatewayError ? (error.data as { reason?: unknown } | undefined)?.reason : undefined
}

/** Refusals `session.steer` / `session.redirect` answer before the text reaches any agent
 *  (gateway/session_busy_controls.py::correct): the turn the client believed busy is gone or cannot
 *  take a correction, so the words are safe to admit as the next prompt — never retried as a control. */
const UNDELIVERED_CORRECTION_REASONS = new Set(['execution_not_ready', 'stale_generation', 'unsupported_control'])

export function isUndeliveredCorrectionRefusal(error: unknown): boolean {
  const reason = error instanceof JsonRpcGatewayError ? (error.data as { reason?: unknown } | undefined)?.reason : null

  return typeof reason === 'string' && UNDELIVERED_CORRECTION_REASONS.has(reason)
}

/** JSON-RPC "method not found" (tui_gateway/server.py::dispatch `_err(rid, -32601, …)`). */
export const JSON_RPC_METHOD_NOT_FOUND = -32601

/** JSON-RPC "internal error" — used when a server→client request handler throws. */
export const JSON_RPC_INTERNAL_ERROR = -32603

/** A window-owned request's session is not shown by any window of this client (tui_gateway/server_requests.py::NOT_SHOWN_CODE). */
export const JSON_RPC_SESSION_NOT_SHOWN = 4404

/** The window took a plugin request and gave it up: unanswered, and no other window may run it (gateway/session_plugin_rpc.py::ABANDONED_CODE). */
export const JSON_RPC_REQUEST_ABANDONED = 4409

/** Map a raw `error` member of a response frame to the typed error every surface inspects. */
export function jsonRpcErrorFromFrame(raw: unknown, fallbackMessage = 'Hermes RPC failed'): JsonRpcGatewayError {
  const err = (raw && typeof raw === 'object' ? raw : {}) as JsonRpcErrorPayload

  return new JsonRpcGatewayError(typeof err.message === 'string' && err.message ? err.message : fallbackMessage, {
    code: typeof err.code === 'number' ? err.code : undefined,
    data: err.data
  })
}

/**
 * Anything that can carry one serialized JSON-RPC frame to the gateway. The
 * channel never learns whether that is a WebSocket, a child's stdin, or a
 * test spy; the owner feeds inbound text back through `handleFrame`.
 */
export interface JsonRpcTransport {
  send(text: string): void
}

export interface JsonRpcRequestChannelOptions {
  createRequestId?: (nextId: number) => GatewayRequestId
  heartbeatDeadlineMs?: number
  heartbeatIntervalMs?: number
  /** Called when the heartbeat deadline passes or a heartbeat send throws; the owner drops the transport. */
  onHeartbeatFailure?: (error: Error) => void
  /** Decoded `event` notification. */
  onEvent?: (event: GatewayEvent) => void
  /**
   * Inbound server→client request nobody handled: the owner logs it. The
   * channel has already answered `-32601` so the backend does not wait out
   * its deadline against a client with no handler.
   */
  onUnhandledRequest?: (request: { id: string; method: string; params: ServerRequestParams }) => void
  /**
   * A server→client request handler threw: the owner logs it. The channel has
   * already answered `-32603` so the backend does not wait out its deadline
   * against a crashed client (clarify blocks 3600s).
   */
  onRequestHandlerError?: (error: Error, request: { id: string; method: string; params: ServerRequestParams }) => void
  /** Called when `clientActivity` or `clientActivityConnection` flips to `true` after a handshake answer. */
  onCapabilitiesChange?: () => void
  /** An error frame with no request id (the backend's `-32700` parse-error reply): the owner logs it. */
  onUncorrelatedError?: (error: JsonRpcGatewayError) => void
  requestIdPrefix?: string
  requestTimeoutMs?: number
  /**
   * What resets the heartbeat deadline. `'response'` (default): only a
   * `gateway.ping` pong or a response to one of our requests — a backend
   * whose request loop is wedged but still streams deltas is dead for the
   * caller and must be dropped (the Ink TUI's original contract).
   * `'any-inbound'`: every frame, notifications included (the desktop/web
   * WebSocket client's original contract).
   */
  heartbeatLiveness?: HeartbeatLiveness
  /**
   * Enables the STALL PROBE and supplies its in-flight-work signal: how many
   * sessions currently report working (mid-turn) — same meaning as in
   * `decideLivenessForceClose`. When at least one request is outstanding and a
   * full heartbeat interval of TOTAL silence has passed with a ping
   * unanswered, the channel probes `gateway.ping` (the socket reader answers
   * it, never the serial control lane) instead of letting the user wait out
   * the 45 s deadline; a probe failure defers (one bounded re-probe) while
   * this reports work and drops the transport otherwise, `-32601` counts as
   * alive. Every `JsonRpcGatewayClient` supplies it (default 0: a failed
   * probe on a client with no session store has no innocent explanation, so
   * the first failure drops — the policy's idle-socket arm). Absent, the
   * stall probe stays off: a channel owner that holds its own contract (the
   * Ink TUI over stdio) keeps exactly today's behaviour.
   */
  workingSessionCount?: () => number
  /**
   * The owner's own liveness probe: it rejects only once this SOCKET is proven dead, and stays pending
   * while the gateway answers nobody (`probeGatewayLiveness`). With it the heartbeat deadline is no
   * longer a verdict of its own: silence that long starts this probe instead of dropping the transport.
   */
  probeLiveness?: () => Promise<unknown>
  /** `setTimeout`/`setInterval` handles are `unref`'d when the runtime supports it (Node) so a pending call cannot pin the process. */
  unrefTimers?: boolean
  /**
   * Read at each attach: this client is the Desktop app connected to a backend on its own machine.
   * The backend offers the welcome trial and first-run onboarding only to that client.
   */
  desktopLocal?: () => boolean
  /**
   * Read once per connection generation, after `server_requests`: which client this is (`{name, version?, kind?}`).
   * A self-declared label for attribution only. A host that names none (the default) sends nothing.
   */
  clientIdentity?: () => CanonicalClientIdentity | null | Promise<CanonicalClientIdentity | null>
  /** How this client renders a reply. Independent of the connection's attribution label. */
  replySurface?: 'desktop' | 'tui' | null
  /**
   * Read after each generation's capabilities answer, and again on `redeclareDevice()`: the user's
   * own computer this client lets a backend on ANOTHER machine act on (`client.capabilities`
   * `device`), or null to stop declaring. Sent only to a backend
   * that answered `device_bridge`; null is sent only to withdraw a device this generation declared. A host that names none (the default) sends nothing.
   */
  userDevice?: () => UserDeviceDescriptor | null | Promise<UserDeviceDescriptor | null>
  /**
   * The folded post-upgrade handshake (``client.hello``): when ``gateway.ready`` advertises
   * ``resumed_handshake``, the channel sends `params()` as its first request and hands the answer to
   * `onResult` instead of the separate ``client.capabilities`` probe the legacy sequence opens with.
   * `onUnsupported` runs when the fold could not be answered — a backend that does not know the
   * method answers ``-32601`` — and the owner keeps the SAME socket: the legacy sequence follows
   * there, never a redial. Absent, or not advertised, the channel behaves exactly as before.
   */
  helloHandshake?: {
    params: () => Record<string, unknown>
    onResult: (result: HelloHandshakeResult) => void
    onUnsupported: () => void
    /** Bound on the hello request (default `requestTimeoutMs`); a timeout falls back like `-32601`. */
    timeoutMs?: number
  }
}

/**
 * The ``client.hello`` answer, as far as the transport-agnostic channel cares: it adopts the
 * capabilities result (the same shape ``client.capabilities`` answers with) and hands the rest to
 * the owner, which owns the replay contract and narrows these fields itself.
 */
export interface HelloHandshakeResult {
  capabilities_result?: Partial<ClientCapabilitiesResult> | null
  open_requests?: unknown
  per_session_replay?: unknown
  skin_etag?: unknown
}

export type HeartbeatLiveness = 'any-inbound' | 'response'

interface PendingCall {
  method: string
  reject: (error: Error) => void
  resolve: (value: unknown) => void
  timer?: ReturnType<typeof setTimeout>
}

const DEFAULT_REQUEST_TIMEOUT_MS = 120_000
// Keepalive + dead-connection detection. A silent drop (macOS sleep, proxy
// idle timeout, VPN reconnect) kills the TCP socket without a `close` event,
// so the client hangs forever (issue #32997). Browser/undici WebSocket does
// not expose an acknowledged ping/pong API, so this uses a small JSON-RPC
// heartbeat that the TUI gateway explicitly answers.
export const DEFAULT_HEARTBEAT_INTERVAL_MS = 15_000
export const DEFAULT_HEARTBEAT_DEADLINE_MS = 45_000
const MAX_OUTSTANDING_PINGS = 8
/** How long after connecting `waitForCapabilities` still waits for the ready frame; a backend that never sends one has
 *  nothing to report. */
const READY_FRAME_WAIT_MS = 5_000
// A tick that lands this many intervals late ran behind a local stall (frozen
// renderer, intensive throttling, OS suspend): the gap says nothing about the
// peer, so the deadline is not judged on it alone.
const LATE_TICK_INTERVALS = 1.5
// A free gateway answers a ping well within this.
const STUCK_ANSWER_MS = 250

// Hoisted decoder: attach mode can drive high-frequency binary frames (tool
// deltas, reasoning streams) and a fresh TextDecoder per message is avoidable
// GC pressure; UTF-8 is stateless and frames arrive whole.
const wireDecoder = new TextDecoder()

/** Decode a socket `message.data` (string / ArrayBuffer / view) to text; `null` for anything else. */
export function wireFrameText(raw: unknown): string | null {
  if (typeof raw === 'string') {
    return raw
  }

  if (raw instanceof ArrayBuffer || ArrayBuffer.isView(raw)) {
    return wireDecoder.decode(raw as ArrayBuffer)
  }

  return null
}

const unrefTimer = (timer: unknown) => {
  ;(timer as { unref?: () => void } | undefined)?.unref?.()
}

/**
 * The transport-agnostic half of a JSON-RPC gateway connection: request ids,
 * the pending map with per-call timeouts and AbortSignal, response → typed
 * error mapping, event-notification decoding, and the `gateway.ping`
 * heartbeat. Owners (`JsonRpcGatewayClient` over WebSocket, the Ink TUI over
 * stdio / an attached socket) supply a `JsonRpcTransport` per connection
 * generation and call `handleFrame` for every inbound text frame.
 */
export class JsonRpcRequestChannel {
  private nextId = 0
  private readonly pending = new Map<GatewayRequestId, PendingCall>()
  private transport: JsonRpcTransport | null = null
  private heartbeatTimer: ReturnType<typeof setInterval> | null = null
  private heartbeatSequence = 0
  private readonly outstandingPings = new Set<string>()
  private lastLivenessAt = 0
  /** Stall probe: id of the probe request currently in flight, or null when idle (never two at once). */
  private activeStallProbe: number | null = null
  /** Stall probe: monotonic id sequence for active probe requests. */
  private stallProbeSeq = 0
  /** Stall probe: silence-episode token bumped whenever inbound liveness or heartbeat teardown ends an episode. */
  private stallProbeEpisode = 0
  /** Stall probe: the CURRENT silence episode already started a probe cycle. */
  private stallProbeEpisodeProbed = false
  /** Stall probe: consecutive unanswered failures within the current episode. */
  private stallProbeFailures = 0
  /** Stall probe: bounded deferred re-probe armed after a failure while work is in flight. */
  private stallProbeTimer: ReturnType<typeof setTimeout> | null = null
  /** The bound generation's backend counts `decline` as one client abstaining (see `ServerRequest.decline`). */
  private backendCountsDeclines = false
  private backendReplySurface = false
  private backendHudOrigin = false
  private backendAutomaticTurns = false
  /** The bound generation's canonical owner admits `clarify_batch` on `prompt.submit` (`client.capabilities`). */
  private backendClarifyBatch = false
  /** The generation the client label was announced on: once per connection, not per `gateway.ready`. */
  private announcedTo: JsonRpcTransport | null = null
  /** The bound generation's backend keeps `client.activity` reports (`client.capabilities`). */
  private backendClientActivity = false
  /** The bound generation's backend keeps a connection-level presence record (`client_activity_connection`). */
  private backendClientActivityConnection = false
  /** The bound generation's backend supports cursor-paged project trees/sessions (`client.capabilities`). */
  private backendProjectSessionsPaging = false
  /** The bound generation's backend accepts a user device declaration (`client.capabilities` `device_bridge`). */
  private backendDeviceBridge = false
  /** ...and reads its per-agent `off_profiles` (`device_bridge_profiles`); an older one refuses the key. */
  private backendDeviceProfiles = false
  private backendDeviceConnections = false
  private backendDeviceHardware = false
  /** The bound generation's backend withholds a refused turn control's generation from older builds (`client.capabilities` `control_refusal_generation`). */
  private backendControlRefusalGeneration = false
  /** The generation this build declared that it keeps a control refusal's generation out of its cache. */
  private controlRefusalDeclaredTo: JsonRpcTransport | null = null
  /** The generation a device is declared on (null: none, or withdrawn). */
  private deviceDeclaredTo: JsonRpcTransport | null = null
  /** Declarations go out in order, so a quick Off → On never lands as On → Off. */
  private deviceDeclarations: Promise<void> = Promise.resolve()
  /** Settles once the bound generation's `client.capabilities` handshake completes (never rejects). */
  private capabilitiesReady: Promise<void> | null = null
  /** `waitForCapabilities` callers still waiting for a ready frame; a replacement connection's counts too. */
  private readonly readyWaiters = new Set<() => void>()
  private attachedAt = 0
  private backendReplayPaging = false
  private readonly answeredRequests = new Set<string>()
  /** Requests handed out on this transport. */
  private readonly deliveredRequests = new Set<string>()
  /** Sessions being read on a connection that never dropped: what was handed out on it is still on screen. */
  readonly liveReads = new Set<string>()
  private readonly requestHandlers: ServerRequestHandler[] = []
  private readonly options: Required<
    Omit<
      JsonRpcRequestChannelOptions,
      | 'helloHandshake'
      | 'onCapabilitiesChange'
      | 'onEvent'
      | 'onHeartbeatFailure'
      | 'onRequestHandlerError'
      | 'onUncorrelatedError'
      | 'onUnhandledRequest'
      | 'probeLiveness'
      | 'userDevice'
      | 'workingSessionCount'
    >
  > &
    Pick<
      JsonRpcRequestChannelOptions,
      | 'helloHandshake'
      | 'onCapabilitiesChange'
      | 'onEvent'
      | 'onHeartbeatFailure'
      | 'onRequestHandlerError'
      | 'onUncorrelatedError'
      | 'onUnhandledRequest'
      | 'probeLiveness'
      | 'userDevice'
      | 'workingSessionCount'
    >

  constructor(options: JsonRpcRequestChannelOptions = {}) {
    this.options = {
      clientIdentity: options.clientIdentity ?? (() => null),
      replySurface: options.replySurface ?? null,
      createRequestId: options.createRequestId ?? ((nextId: number) => `${options.requestIdPrefix ?? 'r'}${nextId}`),
      desktopLocal: options.desktopLocal ?? (() => false),
      heartbeatDeadlineMs: options.heartbeatDeadlineMs ?? DEFAULT_HEARTBEAT_DEADLINE_MS,
      heartbeatIntervalMs: options.heartbeatIntervalMs ?? DEFAULT_HEARTBEAT_INTERVAL_MS,
      heartbeatLiveness: options.heartbeatLiveness ?? 'response',
      helloHandshake: options.helloHandshake,
      onCapabilitiesChange: options.onCapabilitiesChange,
      onEvent: options.onEvent,
      onHeartbeatFailure: options.onHeartbeatFailure,
      onRequestHandlerError: options.onRequestHandlerError,
      onUncorrelatedError: options.onUncorrelatedError,
      onUnhandledRequest: options.onUnhandledRequest,
      probeLiveness: options.probeLiveness,
      requestIdPrefix: options.requestIdPrefix ?? 'r',
      requestTimeoutMs: options.requestTimeoutMs ?? DEFAULT_REQUEST_TIMEOUT_MS,
      unrefTimers: options.unrefTimers ?? false,
      userDevice: options.userDevice,
      workingSessionCount: options.workingSessionCount
    }
  }

  get defaultRequestTimeoutMs(): number {
    return this.options.requestTimeoutMs
  }

  /** Whether the bound generation's canonical owner admits `clarify_batch` on `prompt.submit`. */
  get clarifyBatch(): boolean {
    return this.backendClarifyBatch
  }

  /** Whether the bound generation's backend keeps `client.activity` reports; a client sends none otherwise. */
  get clientActivity(): boolean {
    return this.backendClientActivity
  }

  /** Whether the bound generation's backend reads `sessions: []` with `can_alert: true` as presence at
   *  this computer; an older one reads it as a withdrawal, so a client sends it only when this is true. */
  get clientActivityConnection(): boolean {
    return this.backendClientActivityConnection
  }

  /** Whether the bound generation's backend supports cursor-paged `projects.tree` / `projects.project_sessions`. */
  get projectSessionsPaging(): boolean {
    return this.backendProjectSessionsPaging
  }

  /** Resolves once the bound generation's `client.capabilities` answer (or refusal) has settled. */
  waitForCapabilities(): Promise<void> {
    const readyWaitLeft = this.attachedAt + READY_FRAME_WAIT_MS - Date.now()

    if (this.capabilitiesReady || !this.transport || readyWaitLeft <= 0) {
      return this.capabilitiesReady ?? Promise.resolve()
    }

    // The question goes out with the ready frame, so a caller this early has to wait for that first.
    return new Promise(resolve => {
      const settle = () => {
        clearTimeout(timer)
        this.readyWaiters.delete(settle)
        resolve(this.capabilitiesReady ?? undefined)
      }

      const timer = setTimeout(() => {
        this.readyWaiters.delete(settle)
        // A replacement connection has its own time left.
        resolve(this.waitForCapabilities())
      }, readyWaitLeft)
      this.readyWaiters.add(settle)
    })
  }

  private settleReadyWaiters(): void {
    for (const settle of [...this.readyWaiters]) {
      settle()
    }
  }

  get connected(): boolean {
    return this.transport !== null
  }

  /**
   * Ms since the last frame received on the bound generation (0 before the
   * first attach). Read at a socket's close edge it is the blind interval:
   * how long the client saw nothing while the transport was already gone.
   */
  get silenceMs(): number {
    return this.lastLivenessAt === 0 ? 0 : Math.max(0, Date.now() - this.lastLivenessAt)
  }

  /** Bind a new connection generation. Any previous generation's heartbeat stops; its pending calls are the owner's to reject. */
  attach(transport: JsonRpcTransport): void {
    this.stopHeartbeat()
    this.transport = transport
    this.attachedAt = Date.now()
    this.lastLivenessAt = this.attachedAt
    this.backendCountsDeclines = false
    this.backendReplySurface = false
    this.backendHudOrigin = false
    this.backendAutomaticTurns = false
    this.backendClarifyBatch = false
    this.backendClientActivity = false
    this.backendClientActivityConnection = false
    this.backendProjectSessionsPaging = false
    this.backendDeviceBridge = false
    this.backendDeviceProfiles = false
    this.backendDeviceConnections = false
    this.backendReplayPaging = false
    this.answeredRequests.clear()
    this.deliveredRequests.clear()
    this.liveReads.clear()
    this.capabilitiesReady = null

    // First on the socket, before the owner's own requests: the backend reads frames in order, and its
    // answer to the boot's first onboarding.state already depends on this. A call of its own, so a
    // backend older than the field refuses just this one (4000) and keeps server_requests.
    if (this.options.desktopLocal()) {
      this.request('client.capabilities', { desktop_local: true }).catch(() => undefined)
    }
  }

  /** Drop the transport and fail every in-flight call with `error`. */
  detach(error: Error): void {
    this.stopHeartbeat()
    this.transport = null
    // Nothing is known about the next backend until its own `client.capabilities` answer.
    this.backendClientActivity = false
    this.backendClientActivityConnection = false
    this.backendProjectSessionsPaging = false
    this.backendDeviceBridge = false
    this.backendDeviceProfiles = false
    this.backendDeviceConnections = false
    this.announcedTo = null
    this.backendReplayPaging = false
    this.answeredRequests.clear()
    this.deliveredRequests.clear()
    this.liveReads.clear()
    this.capabilitiesReady = null
    this.settleReadyWaiters()
    this.rejectAllPending(error)
  }

  /** The bound backend takes a size limit on a reconnect replay (`gateway.ready.replay_paging`). */
  get replayPaging(): boolean {
    return this.backendReplayPaging
  }

  /** True while `transport` is the bound generation (owners gate stale socket callbacks on this). */
  owns(transport: JsonRpcTransport): boolean {
    return this.transport === transport
  }

  private submissionParams(method: string, params: Record<string, unknown>): Record<string, unknown> {
    // Older gateways reject unknown surface values. Never replace an explicit HUD or voice turn.
    if (method !== 'prompt.submit' && method !== 'prompt.replace_queued') {
      return params
    }
    // An older gateway refuses the unknown key; without it the live-voice turn runs as before.
    if ('hud_origin' in params && !this.backendHudOrigin) {
      const { hud_origin: _unsupported, ...rest } = params
      params = rest
    }

    // The same for a prompt the app sent by itself (a bot's group turn): there it counts as typed, as before.
    if ('automatic' in params && !this.backendAutomaticTurns) {
      const { automatic: _unsupported, ...rest } = params
      params = rest
    }

    if (!this.backendReplySurface || !this.options.replySurface || params.surface != null) {
      return params
    }

    return { ...params, surface: this.options.replySurface }
  }

  request<T>(
    method: string,
    params: Record<string, unknown> = {},
    timeoutMs = this.options.requestTimeoutMs,
    signal?: AbortSignal,
    notConnectedError: () => Error = () => new GatewayTransportError('not_connected', 'gateway not connected')
  ): Promise<T> {
    const transport = this.transport

    if (!transport) {
      return Promise.reject(notConnectedError())
    }

    if (signal?.aborted) {
      return Promise.reject(new DOMException('Aborted', 'AbortError'))
    }

    const id = this.options.createRequestId(++this.nextId)

    return new Promise<T>((resolve, reject) => {
      let onAbort: (() => void) | undefined

      const detachAbort = () => {
        if (onAbort && signal) {
          signal.removeEventListener('abort', onAbort)
        }
      }

      const pending: PendingCall = {
        method,
        resolve: value => {
          detachAbort()
          resolve(value as T)
        },
        reject: error => {
          detachAbort()
          reject(error)
        }
      }

      if (timeoutMs > 0) {
        this.armDeadline(id, pending, timeoutMs, () => {
          detachAbort()
          // Include the configured timeout so a caller (or a user looking
          // at an error toast) can tell whether the default window fired
          // or a per-call override — e.g. /compress opts into 120s.
          const seconds = Math.round(timeoutMs / 1000)
          reject(new GatewayTransportError('no_reply', requestTimedOutText(seconds, method)))
        })
      }

      // Abort drops the pending call immediately (no dangling resolver/timer);
      // server-side cancellation is a separate cooperative RPC where it matters.
      if (signal) {
        onAbort = () => {
          this.clearPending(id)
          detachAbort()
          reject(new DOMException('Aborted', 'AbortError'))
        }

        signal.addEventListener('abort', onAbort, { once: true })
      }

      this.pending.set(id, pending)

      try {
        transport.send(JSON.stringify({ jsonrpc: '2.0', id, method, params: this.submissionParams(method, params) }))
      } catch (error) {
        this.clearPending(id)
        detachAbort()
        reject(error instanceof Error ? error : new Error(String(error)))
      }
    })
  }

  /**
   * Run *expire* once the call went unanswered for *timeoutMs*. For an owner with `probeLiveness`, time in
   * which the gateway answered nobody does not count: the call is waiting there and is answered when the
   * gateway goes on, so giving up on it only loses that answer. A caller that chose a deadline well under
   * the ordinary budget has its own fallback and keeps it exactly.
   */
  private armDeadline(id: GatewayRequestId, call: PendingCall, timeoutMs: number, expire: () => void): void {
    const probe = timeoutMs * 2 > this.options.requestTimeoutMs ? this.options.probeLiveness : undefined

    const fire = async () => {
      const startedAt = Date.now()
      const silentSince = this.lastLivenessAt

      if (probe && startedAt - silentSince >= LIVENESS_PROBE_TIMEOUT_MS) {
        const alive = await probe().then(() => true, () => false)

        if (this.pending.get(id) !== call) {
          return
        }

        // Longer than a heartbeat allows, and the probe had to wait: the gateway was stuck and is back,
        // and only now gets to work on this call.
        const stuck =
          Date.now() - silentSince >= this.options.heartbeatIntervalMs * LATE_TICK_INTERVALS &&
          Date.now() - startedAt >= STUCK_ANSWER_MS

        if (alive && stuck) {
          arm()

          return
        }
      }

      if (this.pending.delete(id)) {
        expire()
      }
    }

    const arm = () => {
      call.timer = setTimeout(() => void fire(), timeoutMs)

      if (this.options.unrefTimers) {
        unrefTimer(call.timer)
      }
    }

    arm()
  }

  /**
   * Register a handler for server→client requests (clarify, approval, sudo,
   * …). Handlers are tried in registration order until one accepts (returns
   * anything but `false`); an unhandled request is answered `-32601` so the
   * backend never waits out its deadline against a client that cannot answer.
   */
  onRequest(handler: ServerRequestHandler): () => void {
    this.requestHandlers.push(handler)

    return () => {
      const index = this.requestHandlers.indexOf(handler)

      if (index >= 0) {
        this.requestHandlers.splice(index, 1)
      }
    }
  }

  /**
   * Deliver a server request to the handlers. Live frames arrive through
   * `handleFrame`; owners call this directly for `open_requests` returned by a
   * reconnect replay (`replayed: true`) so an unanswered question survives a
   * dropped socket.
   */
  deliverRequest(id: string, method: string, params: ServerRequestParams, replayed = false): boolean {
    if (this.answeredRequests.has(id)) {
      return true
    }

    this.deliveredRequests.add(id)

    let settled = false

    // Settles only once a frame reached a transport. With none bound (or a send that throws) the
    // generation is gone and the backend still waits: report it so the caller keeps the card up.
    const send = (frame: Record<string, unknown>, markAnswered: boolean): boolean => {
      if (settled) {
        return true
      }

      const transport = this.transport

      if (!transport) {
        return false
      }

      try {
        transport.send(JSON.stringify({ jsonrpc: '2.0', id, ...frame }))
      } catch {
        return false
      }

      settled = true

      if (markAnswered) {
        this.answeredRequests.add(id)
      }

      return true
    }

    const request: ServerRequest = {
      id,
      method,
      params,
      replayed,
      respond: result => send({ result }, true),
      fail: (code, message) => send({ error: { code, message } }, true),
      decline: message => {
        if (this.backendCountsDeclines) {
          void send({ error: { code: JSON_RPC_SESSION_NOT_SHOWN, message } }, false)
        }
      }
    }

    // Only a generation this window offered the computer to may act on it: any backend that learned
    // the device id (another connection, a resumed replay on a new socket) is turned away here.
    if (method.startsWith('device.') && (!this.transport || this.deviceDeclaredTo !== this.transport)) {
      request.fail(DEVICE_NOT_THIS, 'This computer was not offered on this connection.')

      return true
    }

    for (const handler of this.requestHandlers) {
      let accepted: boolean | void

      try {
        accepted = handler(request)
      } catch (error) {
        // A crashing handler must not leave the backend waiting out its full
        // deadline (clarify blocks 3600s): answer -32603 and stop. The `send`
        // guard makes this a no-op if the handler already responded.
        request.fail(JSON_RPC_INTERNAL_ERROR, `server request handler crashed: ${method}`)
        this.options.onRequestHandlerError?.(error instanceof Error ? error : new Error(String(error)), {
          id,
          method,
          params
        })

        return false
      }

      if (accepted !== false) {
        return true
      }
    }

    request.fail(JSON_RPC_METHOD_NOT_FOUND, `no handler for server request: ${method}`)
    this.options.onUnhandledRequest?.({ id, method, params })

    return false
  }

  private deliverOpenRequests(result: unknown, authoritative = false): void {
    const open = (result as { open_requests?: unknown } | null)?.open_requests

    if (!Array.isArray(open)) {
      return
    }

    for (const entry of open as Array<{ id?: unknown; method?: unknown; params?: unknown }>) {
      if (typeof entry?.id === 'string' && typeof entry.method === 'string') {
        if (authoritative) {
          // A socket write is not acceptance: when attach still lists a request open, allow re-delivery.
          this.answeredRequests.delete(entry.id)
        }

        const params = entry.params && typeof entry.params === 'object' ? (entry.params as ServerRequestParams) : {}

        if (!authoritative && this.deliveredRequests.has(entry.id) && this.liveReads.has(String(params.session_id))) {
          continue
        }

        this.deliverRequest(entry.id, entry.method, params, true)
      }
    }
  }

  /** End the current silence episode: cancel any armed re-probe and invalidate any in-flight probe's episode. */
  private endStallProbeEpisode(): void {
    if (this.stallProbeTimer !== null) {
      clearTimeout(this.stallProbeTimer)
      this.stallProbeTimer = null
    }

    this.stallProbeEpisode += 1
    this.stallProbeEpisodeProbed = false
    this.stallProbeFailures = 0
  }

  /** Record inbound liveness and cancel any armed deferred stall re-probe. */
  private recordLiveness(): void {
    this.lastLivenessAt = Date.now()
    this.endStallProbeEpisode()
  }

  /** Settle the ping or pending call this response answers; an unknown id is ignored. */
  private settleResponse(id: GatewayRequestId, frame: JsonRpcFrame): void {
    if (typeof id === 'string' && this.outstandingPings.delete(id)) {
      this.recordLiveness()

      return
    }

    const call = this.pending.get(id)

    if (!call) { return }
    this.recordLiveness()
    this.clearPending(id)

    if (frame.error) {
      call.reject(jsonRpcErrorFromFrame(frame.error))

      return
    }

    // Reconnect contract: `session.resume` / `session.activate` /
    // `session.events.since` answer with `open_requests` — the server→
    // client requests still waiting on this session. They cannot ride
    // the event replay ring (they are not events), so they are re-
    // delivered here, before the caller sees the result, over the very
    // socket that owns them.
    this.deliverOpenRequests(frame.result, call.method === 'session.resume' || call.method === 'session.activate')
    call.resolve(frame.result)
  }

  /**
   * Route one inbound frame: a response settles its pending call, an error
   * frame with no request id reaches `onUncorrelatedError`, an `event`
   * notification reaches `onEvent`, a server→client request reaches the
   * `onRequest` handlers. Returns the decoded frame so the owner can act
   * on it too (mirror it, record seq, …) or `null` when the text was not
   * JSON or not a JSON object (`null`, a scalar).
   */
  handleFrame(text: string): JsonRpcFrame | null {
    let frame: JsonRpcFrame

    try {
      frame = JSON.parse(text) as JsonRpcFrame
    } catch {
      return null
    }

    if (!frame || typeof frame !== 'object') {
      return null
    }

    if (this.options.heartbeatLiveness === 'any-inbound') {
      this.recordLiveness()
    }

    if (isServerRequestFrame(frame)) {
      const params = frame.params && typeof frame.params === 'object' ? (frame.params as ServerRequestParams) : {}
      this.deliverRequest(frame.id, frame.method, params)

      return frame
    }

    if (frame.id !== undefined && frame.id !== null) {
      this.settleResponse(frame.id, frame)

      return frame
    }

    if (frame.error) {
      this.options.onUncorrelatedError?.(jsonRpcErrorFromFrame(frame.error))

      return frame
    }

    if (frame.method === 'event' && frame.params && typeof (frame.params as GatewayEvent).type === 'string') {
      if ((frame.params as GatewayEvent).type === 'gateway.ready') {
        this.handshake(frame.params as GatewayEvent<'gateway.ready'>)
        this.settleReadyWaiters()
      }

      this.options.onEvent?.(frame.params as GatewayEvent)
    }

    return frame
  }

  /**
   * Open the connection with ONE request: the folded handshake when the backend advertised it,
   * otherwise the `client.capabilities` probe every client has sent since server→client requests
   * existed. The ready frame is the only thing that can decide — it arrives before the client's first
   * frame — and it is advisory, not a promise: a backend that answers the fold with an error (`-32601`
   * from one that does not know it) gets the legacy sequence on the SAME socket through
   * `onUnsupported`. Either way the client label follows in a call of its own.
   */
  private handshake(ready: GatewayEvent<'gateway.ready'>): void {
    this.backendReplySurface = ready.payload?.reply_surface === true
    this.backendHudOrigin = ready.payload?.hud_origin === true
    this.backendAutomaticTurns = ready.payload?.automatic_turns === true
    this.backendReplayPaging = (ready.payload as { replay_paging?: boolean | null } | undefined)?.replay_paging === true
    const transport = this.transport
    const hello = this.options.helloHandshake

    if (!hello || ready.payload?.resumed_handshake !== true) {
      this.capabilitiesReady = this.probeCapabilities(transport)
      this.announceClient(transport)

      return
    }

    this.capabilitiesReady = this.request<HelloHandshakeResult | null>('client.hello', hello.params(), hello.timeoutMs)
      .then(
        result => {
          if (this.transport === transport) {
            this.adoptCapabilities(result?.capabilities_result)
            hello.onResult(result ?? {})
          }
        },
        () => {
          if (this.transport !== transport) {
            return
          }

          // Never a redial: the reconnect owner would charge the whole dial again for a round trip
          // the open socket absorbs. The capabilities probe and the per-session replay follow here.
          hello.onUnsupported()

          return this.probeCapabilities(transport)
        }
      )
      .catch(() => undefined)
    this.announceClient(transport)
  }

  /**
   * Tell the backend, once per connection generation, that this client answers
   * server→client requests (a handler result or `-32601`). Without it a
   * backend treats a WebSocket client as a build that predates server requests
   * and fails every clarify/approval/… for it immediately instead of stalling
   * the agent for the full deadline. An older backend answers `-32601` here;
   * that is ignored.
   */
  private probeCapabilities(transport: JsonRpcTransport | null): Promise<void> {
    return this.request<Partial<ClientCapabilitiesResult> | null>('client.capabilities', { server_requests: true })
      .then(result => {
        if (this.transport === transport) {
          this.adoptCapabilities(result)
        }
      })
      .catch(() => undefined)
  }

  /** Record what the bound generation's backend may send / keeps (either handshake path's answer). */
  private adoptCapabilities(result?: Partial<ClientCapabilitiesResult> | null): void {
    const hadClientActivity = this.backendClientActivity
    const hadClientActivityConnection = this.backendClientActivityConnection
    this.backendCountsDeclines = result?.declines_not_shown === true
    this.backendClarifyBatch = result?.canonical_clarify_batch === true
    this.backendClientActivity = result?.client_activity === true
    this.backendClientActivityConnection = result?.client_activity_connection === true
    this.backendProjectSessionsPaging = result?.project_sessions_paging === true
    this.backendDeviceBridge = result?.device_bridge === true
    this.backendDeviceProfiles = result?.device_bridge_profiles === true
    this.backendDeviceConnections = result?.device_bridge_connections === true
    this.backendDeviceHardware = result?.device_bridge_hardware === true
    this.backendControlRefusalGeneration = result?.control_refusal_generation === true

    if (this.backendDeviceBridge) {
      this.redeclareDevice()
    }

    this.declareControlRefusalGeneration()

    if (
      (!hadClientActivity && this.backendClientActivity) ||
      (!hadClientActivityConnection && this.backendClientActivityConnection)
    ) {
      this.options.onCapabilitiesChange?.()
    }
  }

  /**
   * Tell the owner this build keeps a refused turn control's `execution_generation` out of its cached
   * generation, so a Stop/steer refusal may carry the fence it lost to. A Desktop older than that
   * extra fence adopts it from any refusal and never declares this, so it is answered without it.
   * Sent once per connection in a call of its own, so an older owner refusing the key costs only this.
   */
  private declareControlRefusalGeneration(): void {
    const transport = this.transport

    if (!this.backendControlRefusalGeneration || !transport || this.controlRefusalDeclaredTo === transport) {
      return
    }

    this.controlRefusalDeclaredTo = transport
    void this.request('client.capabilities', { control_refusal_generation: true }).catch(() => undefined)
  }

  /** (Re)send the bound generation's user device declaration — on its capabilities answer and on a setting change. */
  redeclareDevice(): void {
    const transport = this.transport

    this.deviceDeclarations = this.deviceDeclarations.then(() => this.declareDevice(transport))
  }

  private async declareDevice(transport: JsonRpcTransport | null): Promise<void> {
    const read = this.options.userDevice

    if (!read || !transport || this.transport !== transport || !this.backendDeviceBridge) {
      return
    }

    const device = this.deviceForBackend(await Promise.resolve(read()).catch(() => null))

    // Nothing to withdraw on a generation that never declared.
    if (this.transport !== transport || (!device && this.deviceDeclaredTo !== transport)) {
      return
    }

    this.deviceDeclaredTo = device ? transport : null
    await this.request('client.capabilities', { device }).catch(() => undefined)
  }

  /** An older backend refuses the keys it does not advertise (`hardware`, `off_profiles`, `connection_id`): it gets the
   *  computer without them (the app still refuses those agents). */
  private deviceForBackend(declared: UserDeviceDescriptor | null): UserDeviceDescriptor | null {
    let device = declared

    if (device && 'hardware' in device && !this.backendDeviceHardware) {
      const { hardware: _unread, ...rest } = device

      device = rest
    }

    if (!device || !('off_profiles' in device)) {
      return device
    }

    const { connection_id, off_profiles, ...rest } = device

    return {
      ...rest,
      ...(this.backendDeviceProfiles ? { off_profiles } : {}),
      ...(this.backendDeviceConnections ? { connection_id } : {})
    }
  }

  /**
   * Which client this is, once per connection generation, after the handshake request and in a call of
   * its own: an older backend refuses just this one, which is ignored. The host may still be reading
   * its version, so it can follow other requests.
   */
  private announceClient(transport: JsonRpcTransport | null): void {
    if (!transport || this.announcedTo === transport) {
      return
    }

    this.announcedTo = transport
    void Promise.resolve(this.options.clientIdentity())
      .then(client => (client && this.transport === transport ? this.request('client.capabilities', { client }) : undefined))
      .catch(() => {
        if (this.announcedTo === transport) {
          this.announcedTo = null
        }
      })
  }

  /**
   * Begin the `gateway.ping` keepalive on the bound transport. Only call when
   * `gateway.ready.heartbeat` advertised support — an older backend would
   * answer with -32601 and never count as alive. What counts as liveness is
   * `heartbeatLiveness`; a full deadline without it drops the transport.
   */
  startHeartbeat(): void {
    this.stopHeartbeat()
    this.lastLivenessAt = Date.now()

    const transport = this.transport

    if (!transport || this.options.heartbeatIntervalMs <= 0 || this.options.heartbeatDeadlineMs <= 0) {
      return
    }

    // Silence is judged against the last ping we actually sent. A hidden
    // Chromium window spaces these ticks 60 s apart (intensive wake-up
    // throttling), so the previous ping's pong is ~60 s old at every tick;
    // a deadline on its age alone dropped every idle hidden socket.
    let lastPingAt = 0
    let lastTickAt = Date.now()
    let previousTickLate = false
    // One probe per silence episode: a one-off late tick (an on-time tick, then
    // a stall) cannot tell local suspension from a dead peer, so it re-probes
    // once instead of dropping a socket whose pong is still queued behind the
    // stall. Steady throttling makes every tick late; that is not a stall, and
    // its dead-socket detection stays two throttled ticks.
    let graceProbeSent = false

    this.heartbeatTimer = setInterval(() => {
      if (this.transport !== transport) {
        return
      }

      const now = Date.now()
      const late = now - lastTickAt >= this.options.heartbeatIntervalMs * LATE_TICK_INTERVALS
      const stalled = late && !previousTickLate

      lastTickAt = now
      previousTickLate = late

      const unanswered = lastPingAt > this.lastLivenessAt

      if (!unanswered) {
        graceProbeSent = false
        // Inbound is flowing again: the silence episode is over. A later
        // episode may probe afresh, and its failure streak starts clean.
        this.endStallProbeEpisode()
      }

      const silence = now - this.lastLivenessAt

      if (unanswered && silence >= this.options.heartbeatDeadlineMs && !this.options.probeLiveness) {
        if (!stalled || graceProbeSent) {
          this.failHeartbeat(new GatewayTransportError('disconnected', 'WebSocket heartbeat acknowledgement timed out'))

          return
        }

        graceProbeSent = true
      }

      // Stall probe: a request the user is waiting on, an unanswered ping, and
      // a full interval of TOTAL silence. The 45 s deadline was the only bound
      // on an outage that begins while the user waits (#165247 — the ~51 s
      // blind interval before the reconnect episode even starts), and the
      // hidden-window grace above deliberately delays the deadline for local
      // stalls. Probe the socket reader directly instead: one probe per silence
      // episode (not per request, not per issue), judged by the existing
      // force-close policy so a busy-but-alive backend keeps #95327's
      // deferral. Opt-in: owners without `workingSessionCount` (Ink TUI) skip it.
      if (
        this.options.workingSessionCount !== undefined &&
        unanswered &&
        this.activeStallProbe === null &&
        !this.stallProbeEpisodeProbed &&
        silence >= this.options.heartbeatIntervalMs &&
        // An idle socket has nobody waiting: a probing owner starts one interval before the deadline,
        // so its verdict comes no later than the deadline did.
        (this.pending.size > 0 ||
          (this.options.probeLiveness && silence >= this.options.heartbeatDeadlineMs - this.options.heartbeatIntervalMs))
      ) {
        this.runStallProbe()
      }

      const id = `heartbeat-${++this.heartbeatSequence}`
      this.outstandingPings.add(id)

      // In 'any-inbound' mode a backend that streams but never pongs keeps
      // the transport alive indefinitely; forget stale ping ids so the set
      // cannot grow with it.
      if (this.outstandingPings.size > MAX_OUTSTANDING_PINGS) {
        this.outstandingPings.delete(this.outstandingPings.values().next().value as string)
      }

      lastPingAt = now

      try {
        transport.send(JSON.stringify({ jsonrpc: '2.0', id, method: 'gateway.ping', params: {} }))
      } catch (error) {
        this.failHeartbeat(error instanceof Error ? error : new Error(String(error)))
      }
    }, this.options.heartbeatIntervalMs)

    if (this.options.unrefTimers) {
      unrefTimer(this.heartbeatTimer)
    }
  }

  stopHeartbeat(): void {
    this.outstandingPings.clear()

    if (this.heartbeatTimer !== null) {
      clearInterval(this.heartbeatTimer)
      this.heartbeatTimer = null
    }

    // A generation (or a failed transport) never carries stall-probe state
    // into the next: no re-probe outlives the socket it was probing.
    this.endStallProbeEpisode()
    this.activeStallProbe = null
  }

  /**
   * One liveness probe for the current silence episode. Success (or a
   * `-32601` from a backend older than the ping) proves the transport and
   * resets the streak; a failure is judged by `decideLivenessForceClose` —
   * deferred work gets exactly one bounded re-probe, everything else drops
   * the transport through the same `onHeartbeatFailure` exit the heartbeat
   * deadline uses, so the reconnect owner's ladder, close attribution, and
   * replay contract are unchanged.
   */
  private runStallProbe(): void {
    const transport = this.transport

    if (!transport) {
      return
    }

    const episode = this.stallProbeEpisode
    const probeId = ++this.stallProbeSeq
    this.activeStallProbe = probeId
    this.stallProbeEpisodeProbed = true

    ;(this.options.probeLiveness?.() ?? probeGatewayLiveness(this)).then(
      () => {
        if (this.transport !== transport || this.activeStallProbe !== probeId) {
          return
        }

        this.activeStallProbe = null

        if (episode !== this.stallProbeEpisode) {
          return
        }

        this.stallProbeFailures = 0
        this.stallProbeEpisodeProbed = false
      },
      (error: unknown) => {
        if (this.transport !== transport || this.activeStallProbe !== probeId) {
          return
        }

        this.activeStallProbe = null

        if (episode !== this.stallProbeEpisode) {
          return
        }

        if (error instanceof JsonRpcGatewayError && error.code === -32601) {
          // Older backend: every probe site counts it alive. The heartbeat
          // deadline stays the only drop rule, as before this probe existed.
          this.stallProbeFailures = 0
          this.stallProbeEpisodeProbed = false

          return
        }

        this.stallProbeFailures += 1

        const decision = decideLivenessForceClose({
          consecutiveFailures: this.stallProbeFailures,
          workingSessionCount: this.options.workingSessionCount?.() ?? 0
        })

        if (!decision.close) {
          const timer = setTimeout(() => {
            this.stallProbeTimer = null

            if (this.transport === transport && this.activeStallProbe === null && episode === this.stallProbeEpisode) {
              this.runStallProbe()
            }
          }, LIVENESS_REPROBE_DELAY_MS)

          if (this.options.unrefTimers) {
            unrefTimer(timer)
          }

          this.stallProbeTimer = timer

          return
        }

        this.failHeartbeat(
          new GatewayTransportError(
            'disconnected',
            error instanceof Error
              ? `WebSocket stalled: liveness probe failed (${error.message})`
              : 'WebSocket stalled: liveness probe failed'
          )
        )
      }
    )
  }

  private failHeartbeat(error: Error): void {
    this.stopHeartbeat()
    this.options.onHeartbeatFailure?.(error)
  }

  private clearPending(id: GatewayRequestId): void {
    const call = this.pending.get(id)

    if (call?.timer) {
      clearTimeout(call.timer)
    }

    this.pending.delete(id)
  }

  private rejectAllPending(error: Error): void {
    for (const [id, call] of this.pending) {
      if (call.timer) {
        clearTimeout(call.timer)
      }

      this.pending.delete(id)
      call.reject(error)
    }
  }
}
