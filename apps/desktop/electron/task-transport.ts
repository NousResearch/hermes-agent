/**
 * OPEN-VERSE v2.0.6 / v2.1.0 — the Task Router's wire.
 *
 * Three interchangeable transports behind one interface, so the router and the
 * Task view never learn which one is configured:
 *
 *   rest-polling       free tier today: one Worker/REST endpoint, no sockets,
 *                      no always-on process. Default.
 *   websocket          a persistent socket when we have a server to hold one.
 *   supabase-realtime  Supabase Realtime channels (websocket underneath) with
 *                      the Phoenix framing Supabase speaks.
 *
 * Swapping is a config change and nothing else: dispatch/subscribe signatures
 * are identical, so no UI, store or router code changes with it.
 *
 * Every transport is bounded — connect attempts are capped, timers are unref'd
 * so they cannot hold the process open, and `close()` is idempotent. A transport
 * that cannot reach its backend reports `accepted: false` with a reason; it
 * never resolves as if the task were running.
 */

import WebSocket from 'ws'

import type { TaskCapability } from './task-capabilities'

export type TaskRunState = 'queued' | 'dispatching' | 'running' | 'succeeded' | 'failed' | 'cancelled'

/** What the origin sends to a worker. Self-describing so any of the three
 *  transports can carry it verbatim and a worker that receives it out of order
 *  still knows what to do. */
export interface TaskDispatchMessage {
  taskId: string
  userId: string
  conversationId: string
  originDeviceId: string
  targetDeviceId: string
  required: TaskCapability[]
  payload: unknown
  createdAt: number
}

export type TaskTransportEvent =
  /** Worker side: work assigned to this device. */
  | { kind: 'assign'; message: TaskDispatchMessage; at: number }
  /** Origin side: the worker's progress, streamed back to the Task view. */
  | { kind: 'status'; taskId: string; state: TaskRunState; detail?: string; at: number }
  | { kind: 'output'; taskId: string; chunk: string; at: number }

export interface DispatchReceipt {
  accepted: boolean
  /** Present only when `accepted` is false — always an honest reason the UI
   *  can surface, never an empty failure. */
  reason?: string
}

export interface TaskTransport {
  readonly name: string
  connect(): Promise<void>
  dispatch(message: TaskDispatchMessage): Promise<DispatchReceipt>
  subscribe(listener: (event: TaskTransportEvent) => void): () => void
  /** Idempotent. Stops timers and sockets; never throws. */
  close(): void
}

type Listener = (event: TaskTransportEvent) => void

/** Shared subscribe/publish for all three; listeners never mutate the set while
 *  it is being iterated, and a throwing listener cannot break delivery to the
 *  others. */
abstract class BaseTransport implements TaskTransport {
  abstract readonly name: string
  protected readonly listeners = new Set<Listener>()
  protected readonly now: () => number
  private closed = false

  protected constructor(now: () => number) {
    this.now = now
  }

  subscribe(listener: Listener): () => void {
    this.listeners.add(listener)
    return () => {
      this.listeners.delete(listener)
    }
  }

  protected emit(event: TaskTransportEvent): void {
    for (const listener of [...this.listeners]) {
      try {
        listener(event)
      } catch {
        // A listener's bug must not stop the stream for everyone else.
      }
    }
  }

  get isClosed(): boolean {
    return this.closed
  }

  close(): void {
    if (this.closed) return
    this.closed = true
    this.listeners.clear()
    this.teardown()
  }

  protected abstract teardown(): void
  abstract connect(): Promise<void>
  abstract dispatch(message: TaskDispatchMessage): Promise<DispatchReceipt>
}

function headers(token: string | undefined): Record<string, string> {
  const out: Record<string, string> = { 'content-type': 'application/json' }
  if (token) out.authorization = `Bearer ${token}`
  return out
}

function toEvent(raw: unknown, now: number): TaskTransportEvent | null {
  if (!raw || typeof raw !== 'object') return null
  const row = raw as Record<string, unknown>
  const kind = String(row.kind || '')
  if (kind === 'assign' && row.message && typeof row.message === 'object') {
    return { kind: 'assign', message: row.message as TaskDispatchMessage, at: Number(row.at) || now }
  }
  if (kind === 'status' && row.taskId) {
    return {
      kind: 'status',
      taskId: String(row.taskId),
      state: String(row.state || 'queued') as TaskRunState,
      detail: row.detail === undefined ? undefined : String(row.detail),
      at: Number(row.at) || now
    }
  }
  if (kind === 'output' && row.taskId && typeof row.chunk === 'string') {
    return { kind: 'output', taskId: String(row.taskId), chunk: row.chunk, at: Number(row.at) || now }
  }
  return null
}

export interface RestPollingTransportOptions {
  base: string
  deviceId: string
  token?: string
  fetchImpl?: typeof fetch
  intervalMs?: number
  now?: () => number
}

/**
 * Free-tier default. Two calls: `POST /tasks` to assign, and a cursor-poll of
 * `GET /tasks/events` that carries both assignments addressed to this device
 * and status updates for tasks this device originated — one cursor, so an event
 * is never delivered twice and never skipped by a restart.
 */
export class RestPollingTransport extends BaseTransport {
  readonly name = 'rest-polling'
  private readonly base: string
  private readonly deviceId: string
  private readonly token: string | undefined
  private readonly fetchImpl: typeof fetch
  private readonly intervalMs: number
  private timer: ReturnType<typeof setInterval> | null = null
  private cursor = 0
  private inFlight = false

  constructor(options: RestPollingTransportOptions) {
    super(options.now ?? Date.now)
    this.base = options.base.replace(/\/+$/, '')
    this.deviceId = options.deviceId
    this.token = options.token
    this.fetchImpl = options.fetchImpl ?? fetch
    this.intervalMs = Math.max(1_000, options.intervalMs ?? 2_000)
  }

  async connect(): Promise<void> {
    if (this.timer || this.isClosed) return
    this.timer = setInterval(() => void this.poll(), this.intervalMs)
    // Never keep the process alive just to poll.
    this.timer.unref?.()
    await this.poll()
  }

  async dispatch(message: TaskDispatchMessage): Promise<DispatchReceipt> {
    try {
      const res = await this.fetchImpl(`${this.base}/tasks`, {
        method: 'POST',
        headers: headers(this.token),
        body: JSON.stringify(message)
      })
      if (!res.ok) return { accepted: false, reason: `Transport rejected the task (${res.status}).` }
      return { accepted: true }
    } catch (error) {
      return { accepted: false, reason: `Could not reach the sync backend: ${describe(error)}` }
    }
  }

  private async poll(): Promise<void> {
    if (this.inFlight || this.isClosed) return
    this.inFlight = true
    try {
      const query = new URLSearchParams({ device_id: this.deviceId, since: String(this.cursor) })
      const res = await this.fetchImpl(`${this.base}/tasks/events?${query.toString()}`, {
        headers: headers(this.token)
      })
      if (!res.ok) return
      const body: unknown = await res.json()
      const rows = Array.isArray(body) ? body : Array.isArray((body as any)?.events) ? (body as any).events : []
      for (const row of rows) {
        const cursor = Number((row as any)?.cursor)
        if (Number.isFinite(cursor)) this.cursor = Math.max(this.cursor, cursor)
        const event = toEvent(row, this.now())
        if (event) this.emit(event)
      }
    } catch {
      // Offline is a normal state for the offline-first mirror; the next tick
      // retries and nothing is lost because the cursor did not advance.
    } finally {
      this.inFlight = false
    }
  }

  protected teardown(): void {
    if (this.timer) clearInterval(this.timer)
    this.timer = null
  }
}

/** The slice of `ws` this module needs, so a test can supply a fake socket. */
export interface SocketLike {
  readyState: number
  send(data: string): void
  close(): void
  on(event: string, handler: (...args: any[]) => void): void
}

export interface WebSocketTransportOptions {
  url: string
  deviceId: string
  token?: string
  /** Capped: a socket that cannot connect must end in an honest failure, not an
   *  infinite silent retry loop. */
  maxAttempts?: number
  socketFactory?: (url: string, protocols?: string[]) => SocketLike
  now?: () => number
}

const OPEN = 1

export class WebSocketTransport extends BaseTransport {
  // Widened from the literal so SupabaseRealtimeTransport can restate it.
  readonly name: string = 'websocket'
  protected readonly url: string
  protected readonly deviceId: string
  protected readonly token: string | undefined
  protected readonly maxAttempts: number
  protected readonly socketFactory: (url: string, protocols?: string[]) => SocketLike
  private socket: SocketLike | null = null
  private attempts = 0
  private connectResolve: (() => void) | null = null
  private connectReject: ((error: Error) => void) | null = null

  constructor(options: WebSocketTransportOptions) {
    super(options.now ?? Date.now)
    this.url = options.url
    this.deviceId = options.deviceId
    this.token = options.token
    this.maxAttempts = Math.max(1, options.maxAttempts ?? 5)
    this.socketFactory =
      options.socketFactory ?? ((url, protocols) => new WebSocket(url, protocols) as unknown as SocketLike)
  }

  connect(): Promise<void> {
    if (this.socket && this.socket.readyState === OPEN) return Promise.resolve()
    return new Promise<void>((resolve, reject) => {
      this.connectResolve = resolve
      this.connectReject = reject
      this.open()
    })
  }

  private open(): void {
    if (this.isClosed) return
    if (this.attempts >= this.maxAttempts) {
      const fail = this.connectReject
      this.connectResolve = null
      this.connectReject = null
      fail?.(new Error(`Task transport could not connect after ${this.maxAttempts} attempts.`))
      return
    }
    this.attempts += 1
    let socket: SocketLike
    try {
      socket = this.socketFactory(this.buildUrl(), this.protocols())
    } catch (error) {
      const fail = this.connectReject
      this.connectResolve = null
      this.connectReject = null
      fail?.(error instanceof Error ? error : new Error(String(error)))
      return
    }
    this.socket = socket
    socket.on('open', () => {
      this.attempts = 0
      this.onOpen(socket)
      const done = this.connectResolve
      this.connectResolve = null
      this.connectReject = null
      done?.()
    })
    socket.on('message', (data: unknown) => this.onMessage(data))
    socket.on('close', () => {
      this.onClose()
      if (!this.isClosed && this.attempts < this.maxAttempts) this.open()
      else {
        const fail = this.connectReject
        this.connectResolve = null
        this.connectReject = null
        fail?.(new Error('Task transport closed before it connected.'))
      }
    })
    socket.on('error', () => {
      // `close` always follows; reconnect logic lives there so we retry once.
    })
  }

  protected buildUrl(): string {
    return this.url
  }

  protected protocols(): string[] | undefined {
    return undefined
  }

  protected onOpen(_socket: SocketLike): void {}

  protected onMessage(data: unknown): void {
    const text = typeof data === 'string' ? data : String(data)
    let parsed: unknown
    try {
      parsed = JSON.parse(text)
    } catch {
      return
    }
    const event = toEvent(parsed, this.now())
    if (event) this.emit(event)
  }

  protected onClose(): void {
    this.socket = null
  }

  protected send(frame: unknown): boolean {
    if (!this.socket || this.socket.readyState !== OPEN) return false
    this.socket.send(JSON.stringify(frame))
    return true
  }

  async dispatch(message: TaskDispatchMessage): Promise<DispatchReceipt> {
    if (this.send({ type: 'dispatch', message, at: this.now() })) return { accepted: true }
    return { accepted: false, reason: 'Not connected to the sync backend yet.' }
  }

  protected teardown(): void {
    const socket = this.socket
    this.socket = null
    try {
      socket?.close()
    } catch {
      // already gone
    }
  }
}

export interface SupabaseRealtimeTransportOptions extends Omit<WebSocketTransportOptions, 'url'> {
  /** Supabase project URL, e.g. `https://xyz.supabase.co`. */
  projectUrl: string
  anonKey: string
  /** Resolved lazily: at startup the signed-in user is not known yet, so a
   *  captured string would join the wrong channel before sign-in. */
  userId: string | (() => string)
  /** Supabase Realtime channel name; scoped per user so one account's tasks can
   *  never land in another's. */
  topic?: string
}

/**
 * Supabase Realtime speaks Phoenix-style frames over websocket. Only the four
 * messages this use case needs are implemented: join, heartbeat, broadcast out,
 * broadcast in — plus the ref bookkeeping that keeps replies addressable.
 */
export class SupabaseRealtimeTransport extends WebSocketTransport {
  readonly name = 'supabase-realtime'
  private readonly anonKey: string
  private readonly resolveUserId: () => string
  private readonly explicitTopic: string | undefined
  private heartbeat: ReturnType<typeof setInterval> | null = null
  private ref = 0

  constructor(options: SupabaseRealtimeTransportOptions) {
    super({ ...options, url: buildRealtimeUrl(options.projectUrl, options.anonKey) })
    this.anonKey = options.anonKey
    // Capture before the closure: narrowing a property does not survive into a
    // nested function, so reading `options.userId` inside the arrow would widen
    // back to the union.
    const userId = options.userId
    this.resolveUserId = typeof userId === 'function' ? userId : () => userId
    this.explicitTopic = options.topic
  }

  /** Computed per use so a channel is always scoped to the user who is signed
   *  in *now*, never the one present when the transport was constructed. */
  private get channelTopic(): string {
    return this.explicitTopic ?? `realtime:openverse_tasks:${this.resolveUserId()}`
  }

  protected protocols(): string[] | undefined {
    return undefined
  }

  protected onOpen(socket: SocketLike): void {
    this.send({
      topic: this.channelTopic,
      event: 'phx_join',
      payload: { config: { broadcast: { self: false } } },
      ref: String(++this.ref),
      join_ref: String(this.ref)
    })
    this.heartbeat = setInterval(() => {
      this.send({ topic: 'phx', event: 'heartbeat', payload: {}, ref: String(++this.ref) })
    }, 30_000)
    this.heartbeat.unref?.()
    void socket
  }

  protected onMessage(data: unknown): void {
    const text = typeof data === 'string' ? data : String(data)
    let frame: any
    try {
      frame = JSON.parse(text)
    } catch {
      return
    }
    if (frame?.event === 'phx_reply' && frame?.payload?.status === 'error') return
    // Supabase wraps our payload under `payload` on broadcast events.
    const event = toEvent(frame?.payload?.payload ?? frame?.payload, this.now())
    if (event) this.emit(event)
  }

  async dispatch(message: TaskDispatchMessage): Promise<DispatchReceipt> {
    const sent = this.send({
      topic: this.channelTopic,
      event: 'broadcast',
      payload: { type: 'dispatch', message, at: this.now() },
      ref: String(++this.ref),
      join_ref: String(this.ref)
    })
    return sent
      ? { accepted: true }
      : { accepted: false, reason: 'Not connected to Supabase Realtime yet.' }
  }

  protected teardown(): void {
    if (this.heartbeat) clearInterval(this.heartbeat)
    this.heartbeat = null
    super.teardown()
  }
}

function buildRealtimeUrl(projectUrl: string, anonKey: string): string {
  const base = projectUrl.replace(/\/+$/, '').replace(/^http/, 'ws')
  return `${base}/realtime/v1/websocket?apikey=${encodeURIComponent(anonKey)}&vsn=1.0.0`
}

export type TaskTransportKind = 'rest-polling' | 'websocket' | 'supabase-realtime' | 'none'

export interface TaskTransportConfig {
  kind: TaskTransportKind
  /** `rest-polling` / `websocket`: the endpoint. Supabase uses `projectUrl`. */
  url?: string
  projectUrl?: string
  anonKey?: string
  /** A getter, not a value: the signed-in user is unknown at construction. */
  userId?: string | (() => string)
  token?: string
}

/**
 * Transport selection is configuration, never code: set
 * `OPENVERSE_TASK_ROUTER_KIND` (+ the matching URL/key) to swap REST polling
 * for a websocket or Supabase Realtime. With nothing set we fall back to
 * `none`, which dispatches honestly instead of faking a send — and since an
 * unconfigured sync backend has no workers either, the task lands in tier 3
 * with the spec's message.
 */
export function taskTransportConfigFromEnv(
  env: NodeJS.ProcessEnv = process.env,
  userId?: string | (() => string)
): TaskTransportConfig {
  const url = env.OPENVERSE_TASK_ROUTER_URL
  const projectUrl = env.OPENVERSE_SUPABASE_URL
  const anonKey = env.OPENVERSE_SUPABASE_ANON_KEY
  const requested = (env.OPENVERSE_TASK_ROUTER_KIND || (url ? 'rest-polling' : 'none')) as TaskTransportKind
  // A transport missing what it needs degrades to `none` rather than throwing
  // at startup: an unusable wire must not take the app down, and `none` still
  // reports honestly at dispatch time.
  const satisfiable =
    requested === 'rest-polling' || requested === 'websocket'
      ? Boolean(url)
      : requested === 'supabase-realtime'
        ? Boolean(projectUrl && anonKey && userId)
        : true
  return {
    kind: satisfiable ? requested : 'none',
    url,
    projectUrl,
    anonKey,
    userId,
    token: env.OPENVERSE_TASK_ROUTER_TOKEN
  }
}

/**
 * Table-driven factory: adding a transport is one row here, never a branch in
 * the router. `default` is rest-polling because it is the only one that runs on
 * free-tier infrastructure with no always-on server.
 */
export function createTaskTransport(
  config: TaskTransportConfig,
  deps: { deviceId: string; fetchImpl?: typeof fetch; socketFactory?: WebSocketTransportOptions['socketFactory'] }
): TaskTransport {
  switch (config.kind) {
    case 'websocket':
      if (!config.url) throw new Error('websocket transport requires a url')
      return new WebSocketTransport({ url: config.url, deviceId: deps.deviceId, token: config.token, socketFactory: deps.socketFactory })
    case 'supabase-realtime':
      if (!config.projectUrl || !config.anonKey || !config.userId) {
        throw new Error('supabase-realtime transport requires projectUrl, anonKey and userId')
      }
      return new SupabaseRealtimeTransport({
        projectUrl: config.projectUrl,
        anonKey: config.anonKey,
        userId: config.userId,
        deviceId: deps.deviceId,
        token: config.token,
        socketFactory: deps.socketFactory
      })
    case 'none':
      return new UnconfiguredTransport()
    case 'rest-polling':
    default:
      if (!config.url) throw new Error('rest-polling transport requires a url')
      return new RestPollingTransport({ base: config.url, deviceId: deps.deviceId, token: config.token, fetchImpl: deps.fetchImpl })
  }
}

function describe(error: unknown): string {
  if (error instanceof Error) return error.message
  return String(error)
}

/**
 * No sync backend configured. Never throws, never pretends: `dispatch` comes
 * back `accepted: false` with the reason, so a task can only reach tier 2 if a
 * real transport is wired. With no backend the registry also has no workers,
 * which lands the task in tier 3 with the spec's message instead.
 */
export class UnconfiguredTransport implements TaskTransport {
  readonly name = 'none'

  async connect(): Promise<void> {}

  async dispatch(): Promise<DispatchReceipt> {
    return { accepted: false, reason: 'No sync backend is configured for cross-device tasks.' }
  }

  subscribe(): () => void {
    return () => undefined
  }

  close(): void {}
}
