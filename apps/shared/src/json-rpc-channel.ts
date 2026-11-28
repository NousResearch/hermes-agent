import type { ClientCapabilitiesResult } from './gateway-contract.generated.js'
import type { GatewayEvent } from './gateway-events.js'
import {
  decideLivenessForceClose,
  LIVENESS_REPROBE_DELAY_MS,
  probeGatewayLiveness
} from './gateway-liveness-policy.js'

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
   * no-op on the wire.
   */
  respond: (result: Record<string, unknown>) => void
  /** Answer with a JSON-RPC error (the backend treats it as unanswered). */
  fail: (code: number, message: string) => void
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
  /** `setTimeout`/`setInterval` handles are `unref`'d when the runtime supports it (Node) so a pending call cannot pin the process. */
  unrefTimers?: boolean
  /**
   * Read at each attach: this client is the Desktop app connected to a backend on its own machine.
   * The backend offers the welcome trial and first-run onboarding only to that client.
   */
  desktopLocal?: () => boolean
  /**
   * Observation only (C1 reconnect telemetry): fired once per attach when the first response
   * frame arrives — the first application round trip on a fresh socket. Never changes dispatch.
   */
  onFirstResponse?: () => void
  /**
   * The folded post-upgrade handshake (``client.hello``): when ``gateway.ready`` advertises
   * ``resumed_handshake``, the channel sends `params()` as its first request and hands the answer to
   * `onResult` instead of the separate ``client.capabilities`` call the legacy sequence opens with.
   * `onUnsupported` runs when the fold could not be answered — a backend that does not know the
   * method answers ``-32601`` — and the owner keeps the SAME socket: the legacy sequence follows
   * there, never a redial. Absent, or not advertised, the channel behaves exactly as before.
   */
  helloHandshake?: {
    params: () => Record<string, unknown>
    onResult: (result: HelloHandshakeResult) => void
    onUnsupported: () => void
  }
  /**
   * Ordering gate for ``open_requests`` (#C6): the pending call still resolves exactly as before —
   * the caller, the replay barriers and ``whenApplicationUsable`` never wait on this — but the
   * requests an answer re-delivers (``session.resume`` / ``session.events.since`` /
   * ``client.hello``) are presented only once it settles. A reconnecting client uses it to get its
   * `session.resume` for the sessions behind those requests onto the wire first, so a card the
   * user answers has a runtime to land on instead of a stale/reaped one.
   *
   * Delivery is never lost: a rejection, or a gate that never settles, still delivers (bounding it
   * is the owner's job). Absent, delivery stays synchronous and byte-identical to before.
   */
  beforeOpenRequests?: () => Promise<unknown> | void
}

/**
 * The ``client.hello`` answer, as far as the transport-agnostic channel cares: it reads the
 * capabilities result (the same shape ``client.capabilities`` answers with) and hands the rest to
 * the owner, which owns the replay contract and narrows these fields itself.
 */
export interface HelloHandshakeResult {
  capabilities_result?: Partial<ClientCapabilitiesResult> | null
  per_session_replay?: unknown
  open_requests?: unknown
  skin_etag?: unknown
}

export type HeartbeatLiveness = 'any-inbound' | 'response'

interface PendingCall {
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
// A tick that lands this many intervals late ran behind a local stall (frozen
// renderer, intensive throttling, OS suspend): the gap says nothing about the
// peer, so the deadline is not judged on it alone.
const LATE_TICK_INTERVALS = 1.5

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
  /** Stall probe: a probe request is currently in flight (never two at once). */
  private stallProbeInFlight = false
  /** Stall probe: the CURRENT silence episode already started a probe cycle. */
  private stallProbeEpisodeProbed = false
  /** Stall probe: consecutive unanswered failures within the current episode. */
  private stallProbeFailures = 0
  /** Stall probe: bounded deferred re-probe armed after a failure while work is in flight. */
  private stallProbeTimer: ReturnType<typeof setTimeout> | null = null
  /** C1 phase observation: has the CURRENT attach seen its first response frame yet. */
  private firstResponseSeen = false
  /** The bound generation's backend counts `decline` as one client abstaining (see `ServerRequest.decline`). */
  private backendCountsDeclines = false
  /** The bound generation's canonical owner admits `clarify_batch` on `prompt.submit` (`client.capabilities`). */
  private backendClarifyBatch = false
  private readonly requestHandlers: ServerRequestHandler[] = []
  private readonly options: Required<
    Omit<JsonRpcRequestChannelOptions, 'onEvent' | 'onHeartbeatFailure' | 'onRequestHandlerError' | 'onUncorrelatedError' | 'onUnhandledRequest' | 'helloHandshake' | 'beforeOpenRequests' | 'workingSessionCount'>
  > &
    Pick<JsonRpcRequestChannelOptions, 'onEvent' | 'onHeartbeatFailure' | 'onRequestHandlerError' | 'onUncorrelatedError' | 'onUnhandledRequest' | 'helloHandshake' | 'beforeOpenRequests' | 'workingSessionCount'>

  constructor(options: JsonRpcRequestChannelOptions = {}) {
    this.options = {
      beforeOpenRequests: options.beforeOpenRequests,
      createRequestId: options.createRequestId ?? ((nextId: number) => `${options.requestIdPrefix ?? 'r'}${nextId}`),
      desktopLocal: options.desktopLocal ?? (() => false),
      heartbeatDeadlineMs: options.heartbeatDeadlineMs ?? DEFAULT_HEARTBEAT_DEADLINE_MS,
      heartbeatIntervalMs: options.heartbeatIntervalMs ?? DEFAULT_HEARTBEAT_INTERVAL_MS,
      heartbeatLiveness: options.heartbeatLiveness ?? 'response',
      helloHandshake: options.helloHandshake,
      onEvent: options.onEvent,
      onFirstResponse: options.onFirstResponse ?? (() => undefined),
      onHeartbeatFailure: options.onHeartbeatFailure,
      onRequestHandlerError: options.onRequestHandlerError,
      onUncorrelatedError: options.onUncorrelatedError,
      onUnhandledRequest: options.onUnhandledRequest,
      requestIdPrefix: options.requestIdPrefix ?? 'r',
      requestTimeoutMs: options.requestTimeoutMs ?? DEFAULT_REQUEST_TIMEOUT_MS,
      unrefTimers: options.unrefTimers ?? false,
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

  get connected(): boolean {
    return this.transport !== null
  }

  /**
   * Ms since the last frame received on the bound generation (0 before the
   * first attach). At a socket's close edge this IS the blind interval the
   * reconnect-episode `blind_ms` reports — how long the client saw nothing
   * while the transport was already gone.
   */
  get silenceMs(): number {
    return this.lastLivenessAt === 0 ? 0 : Math.max(0, Date.now() - this.lastLivenessAt)
  }

  /** Bind a new connection generation. Any previous generation's heartbeat stops; its pending calls are the owner's to reject. */
  attach(transport: JsonRpcTransport): void {
    this.stopHeartbeat()
    this.transport = transport
    this.lastLivenessAt = Date.now()
    this.firstResponseSeen = false
    this.backendCountsDeclines = false
    this.backendClarifyBatch = false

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
    this.rejectAllPending(error)
  }

  /** True while `transport` is the bound generation (owners gate stale socket callbacks on this). */
  owns(transport: JsonRpcTransport): boolean {
    return this.transport === transport
  }

  request<T>(
    method: string,
    params: Record<string, unknown> = {},
    timeoutMs = this.options.requestTimeoutMs,
    signal?: AbortSignal,
    notConnectedError: () => Error = () => new Error('gateway not connected')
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
        pending.timer = setTimeout(() => {
          if (this.pending.delete(id)) {
            detachAbort()
            // Include the configured timeout so a caller (or a user looking
            // at an error toast) can tell whether the default window fired
            // or a per-call override — e.g. /compress opts into 120s.
            const seconds = Math.round(timeoutMs / 1000)
            reject(new Error(`request timed out after ${seconds}s: ${method}`))
          }
        }, timeoutMs)

        if (this.options.unrefTimers) {
          unrefTimer(pending.timer)
        }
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
        transport.send(JSON.stringify({ jsonrpc: '2.0', id, method, params }))
      } catch (error) {
        this.clearPending(id)
        detachAbort()
        reject(error instanceof Error ? error : new Error(String(error)))
      }
    })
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
    let settled = false

    const send = (frame: Record<string, unknown>) => {
      if (settled) {
        return
      }

      settled = true

      try {
        this.transport?.send(JSON.stringify({ jsonrpc: '2.0', id, ...frame }))
      } catch {
        // The generation is gone; the backend withdraws the request itself (timeout / reconnect replay).
      }
    }

    const request: ServerRequest = {
      id,
      method,
      params,
      replayed,
      respond: result => send({ result }),
      fail: (code, message) => send({ error: { code, message } }),
      decline: message => {
        if (this.backendCountsDeclines) {
          send({ error: { code: JSON_RPC_SESSION_NOT_SHOWN, message } })
        }
      }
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

  /**
   * Present an answer's `open_requests` — behind the ordering gate when one is installed (#C6), and
   * synchronously (byte-identical to before, no extra microtask hop) when it is not.
   *
   * `settleResponse` never waits on this: the pending call resolves on the frame, which is what
   * `onFirstResponse` / the replay barriers / `whenApplicationUsable` are really gated on. Only the
   * arrival of the re-delivered requests is ordered.
   */
  private releaseOpenRequests(result: unknown): void {
    const gate = this.options.beforeOpenRequests

    if (!gate) {
      this.deliverOpenRequests(result)

      return
    }

    void Promise.resolve()
      .then(() => gate())
      .catch(() => undefined)
      .then(() => this.deliverOpenRequests(result))
  }

  private deliverOpenRequests(result: unknown): void {
    const open = (result as { open_requests?: unknown } | null)?.open_requests

    if (!Array.isArray(open)) {
      return
    }

    for (const entry of open as Array<{ id?: unknown; method?: unknown; params?: unknown }>) {
      if (typeof entry?.id === 'string' && typeof entry.method === 'string') {
        const params = entry.params && typeof entry.params === 'object' ? (entry.params as ServerRequestParams) : {}
        this.deliverRequest(entry.id, entry.method, params, true)
      }
    }
  }

  /** Settle the ping or pending call this response answers; an unknown id is ignored. */
  private settleResponse(id: GatewayRequestId, frame: JsonRpcFrame): void {
    if (typeof id === 'string' && this.outstandingPings.delete(id)) {
      this.lastLivenessAt = Date.now()

      return
    }

    const call = this.pending.get(id)

    if (!call) { return }
    this.lastLivenessAt = Date.now()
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
    // socket that owns them. `releaseOpenRequests` only orders that
    // presentation (never the resolution) behind a configured gate.
    this.releaseOpenRequests(frame.result)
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
      this.lastLivenessAt = Date.now()
    }

    if (isServerRequestFrame(frame)) {
      const params = frame.params && typeof frame.params === 'object' ? (frame.params as ServerRequestParams) : {}
      this.deliverRequest(frame.id, frame.method, params)

      return frame
    }

    if (frame.id !== undefined && frame.id !== null) {
      if (!this.firstResponseSeen) {
        this.firstResponseSeen = true
        this.options.onFirstResponse()
      }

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
      }

      this.options.onEvent?.(frame.params as GatewayEvent)
    }

    return frame
  }

  /**
   * Open the connection with ONE request: the folded handshake when the backend advertised it,
   * otherwise the `client.capabilities` probe every client has sent since server→client requests
   * existed. The ready frame is the only thing that can decide — it arrives before the client's first
   * frame — and it is advisory, not a promise: a backend that answers the fold with `-32601` gets the
   * legacy sequence on the SAME socket through `onUnsupported`.
   */
  private handshake(ready: GatewayEvent<'gateway.ready'>): void {
    const transport = this.transport
    const hello = this.options.helloHandshake
    const advertised = ready.payload?.resumed_handshake === true

    if (!hello || !advertised) {
      this.advertiseCapabilities()

      return
    }

    this.request<HelloHandshakeResult>('client.hello', hello.params())
      .then(result => {
        if (this.transport !== transport) {
          return
        }

        this.adoptCapabilities(result?.capabilities_result)
        hello.onResult(result)
      })
      .catch(() => {
        if (this.transport !== transport) {
          return
        }

        // -32601 (a backend that does not know the method) or any other failure: the client keeps the
        // socket and finishes the legacy sequence on it. Never a redial — the reconnect owner would
        // charge the whole dial again for a round trip the fallback can absorb.
        hello.onUnsupported()
        this.advertiseCapabilities()
      })
  }

  /**
   * Tell the backend, once per connection generation, that this client answers
   * server→client requests (a handler result or `-32601`). Without it a
   * backend treats a WebSocket client as a build that predates server requests
   * and fails every clarify/approval/… for it immediately instead of stalling
   * the agent for the full deadline. An older backend answers `-32601` here;
   * that is ignored.
   */
  private advertiseCapabilities(): void {
    const transport = this.transport

    this.request<Partial<ClientCapabilitiesResult> | null>('client.capabilities', { server_requests: true })
      .then(result => {
        if (this.transport === transport) {
          this.adoptCapabilities(result)
        }
      })
      .catch(() => undefined)
  }

  /** Record what the bound generation's backend may send / counts (either handshake path's answer). */
  private adoptCapabilities(result?: Partial<ClientCapabilitiesResult> | null): void {
    this.backendCountsDeclines = result?.declines_not_shown === true
    this.backendClarifyBatch = result?.canonical_clarify_batch === true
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
        this.stallProbeEpisodeProbed = false
        this.stallProbeFailures = 0
      }

      if (unanswered && now - this.lastLivenessAt >= this.options.heartbeatDeadlineMs) {
        if (!stalled || graceProbeSent) {
          this.failHeartbeat(new Error('WebSocket heartbeat acknowledgement timed out'))

          return
        }

        graceProbeSent = true
      }

      // Stall probe: a request the user is waiting on, an unanswered ping, and
      // a full interval of TOTAL silence. The 45 s deadline was the only bound
      // on an outage that begins while the user waits (#t_18ba3e61 — the ~51 s
      // blind interval before the reconnect episode even starts), and the
      // hidden-window grace above deliberately delays the deadline for local
      // stalls. Probe the socket reader directly instead: one probe per silence
      // episode (not per request, not per issue), judged by the existing
      // force-close policy so a busy-but-alive backend keeps #95327's
      // deferral. Opt-in: owners without `workingSessionCount` (Ink TUI) skip it.
      if (
        this.options.workingSessionCount !== undefined &&
        unanswered &&
        this.pending.size > 0 &&
        !this.stallProbeInFlight &&
        !this.stallProbeEpisodeProbed &&
        now - this.lastLivenessAt >= this.options.heartbeatIntervalMs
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
    if (this.stallProbeTimer !== null) {
      clearTimeout(this.stallProbeTimer)
      this.stallProbeTimer = null
    }

    this.stallProbeInFlight = false
    this.stallProbeEpisodeProbed = false
    this.stallProbeFailures = 0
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

    this.stallProbeInFlight = true
    this.stallProbeEpisodeProbed = true

    probeGatewayLiveness(this).then(
      () => {
        if (this.transport !== transport) {
          return
        }

        this.stallProbeInFlight = false
        this.stallProbeFailures = 0
        this.stallProbeEpisodeProbed = false
      },
      (error: unknown) => {
        if (this.transport !== transport) {
          return
        }

        this.stallProbeInFlight = false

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

            if (this.transport === transport) {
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
          error instanceof Error
            ? new Error(`WebSocket stalled: liveness probe failed (${error.message})`)
            : new Error('WebSocket stalled: liveness probe failed')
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
