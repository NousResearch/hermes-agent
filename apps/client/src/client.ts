/** The supported client: attach to a profile's gateway, start or resume threads, run turns with
 *  streaming, cancellation and an approval callback, and carry open turns across a dropped
 *  connection. The transport is `@hermes/shared/gateway-client`, the one the Ink TUI uses. */
import { randomUUID } from 'node:crypto'

import { GatewayClient } from '@hermes/shared/gateway-client'
import { JsonRpcGatewayError } from '@hermes/shared/json-rpc-channel'

import { type Grant, hermesAttach } from './attach.js'
import { incompatibility } from './compatibility.js'
import { AttachError, IncompatibleGatewayError, ProfileMismatchError } from './errors.js'

/** An approval answer: one of the request's `choices` (`once`, `session`, `always`, `deny`). */
export type ApprovalChoice = 'always' | 'deny' | 'once' | 'session' | (string & {})

/** A command or action the agent needs permission for. */
export interface ApprovalRequest {
  threadId: string
  promptId: string
  command?: string
  description?: string
  choices: string[]
}

export type ConnectionEvent =
  | { state: 'connected'; reconnects: number }
  | { state: 'reconnecting'; attempt: number; delayMs: number }

export interface HermesClientOptions {
  /** Profile name (`hermes -p <profile>`); omitted: the CLI's active profile. */
  profile?: string
  /** The `hermes` executable (default: `hermes` on PATH). */
  hermesCommand?: string
  /** Environment for the `hermes` child (default: this process's). */
  env?: Record<string, string | undefined>
  /** Your client's name on each session, for attribution only (never a grant). */
  client?: { name: string; version?: string }
  /** The session policy label (default `'tool'`, the third-party integration policy). */
  source?: 'cli' | 'tool' | 'tui'
  /** Asked for every approval a turn needs. Unset, or a throw: the request is denied. */
  onApproval?: (request: ApprovalRequest) => ApprovalChoice | Promise<ApprovalChoice>
  /** Connection changes after the first connect (drops and recoveries). */
  onConnection?: (event: ConnectionEvent) => void
  /** How long `connect` waits for a ready gateway (default 60 s). */
  connectTimeoutMs?: number
  /** Advanced: where each connection comes from instead of `hermes gateway attach` (called per dial). */
  attach?: (start: boolean, recover: boolean) => Promise<Grant>
}

export interface RunOptions {
  /** Aborting cancels the turn (`prompt.cancel`); the result then reports the gateway's outcome. */
  signal?: AbortSignal
  /** Streamed reply text as it arrives. */
  onText?: (delta: string) => void
}

export interface TurnResult {
  /** The turn's final reply (empty when it was cancelled before replying). */
  text: string
  /** The gateway's outcome for the turn, e.g. `completed`, `cancelled`, `failed`. */
  outcome: string
  admissionId: string
}

interface Turn { result: Promise<TurnResult>; settle: (result: TurnResult) => void; fail: (error: Error) => void; onText?: (delta: string) => void; streamed: string }

interface Receipt { admission_id: string; status: string; outcome?: string | null; result?: { final_response?: string } | null }

interface WireEvent { type: string; session_id?: string; admission_id?: string; payload?: Record<string, unknown> }

const MAX_SUBMIT_ATTEMPTS = 3

export class HermesClient {
  private readonly gw: GatewayClient
  private readonly threads = new Map<string, Thread>()
  private readonly asked = new Set<string>()
  private fatal: Error | undefined
  private readyWaiters: { resolve: () => void; reject: (error: Error) => void }[] = []
  private isReady = false
  private everReady = false
  private reconnectCount = 0

  private constructor(private readonly options: HermesClientOptions) {
    this.gw = new GatewayClient({
      client: options.client,
      compatibility: incompatibility,
      connect: options.attach ?? hermesAttach({ command: options.hermesCommand, env: options.env, profile: options.profile }),
      source: options.source ?? 'tool',
      terminalConnectFailure: (error: Error) => {
        if (error instanceof IncompatibleGatewayError || error instanceof ProfileMismatchError) {
          this.stop(error)

          return error.message
        }

        return undefined
      }
    })
    this.gw.on('event', (event: WireEvent) => this.onEvent(event))
  }

  /** Attach to the profile's gateway (starting it when none runs) and wait until it is ready. Rejects with
   *  `IncompatibleGatewayError` for a gateway this version cannot use, `ProfileMismatchError`, or `AttachError`. */
  static async connect(options: HermesClientOptions = {}): Promise<HermesClient> {
    const client = new HermesClient(options)
    const timeout = options.connectTimeoutMs ?? 60_000
    let timer: ReturnType<typeof setTimeout> | undefined

    client.gw.start()
    client.gw.drain()

    try {
      await Promise.race([client.ready(), new Promise<never>((_, reject) => {
        timer = setTimeout(() => reject(new AttachError(`No ready Hermes gateway after ${timeout} ms: ${client.gw.getLogTail(3)}`)), timeout)
      })])
    } catch (error) {
      client.close()

      throw error
    } finally {
      clearTimeout(timer)
    }

    return client
  }

  /** `runtime.describe` capabilities of the gateway this client is attached to. */
  get capabilities(): readonly string[] {
    return this.gw.capabilities
  }

  /** How many times a dropped connection was recovered. */
  get reconnects(): number {
    return this.reconnectCount
  }

  /** A new conversation in the attached profile; `cwd` is where its tools run. */
  async startThread(options: { cwd?: string } = {}): Promise<Thread> {
    const created = await this.request<{ session_id: string }>('session.create', options.cwd ? { cwd: options.cwd } : {})

    return this.track(created.session_id)
  }

  /** An existing conversation of the attached profile, by its id. */
  async resumeThread(id: string): Promise<Thread> {
    const resumed = await this.request<{ session_id?: string }>('session.resume', { session_id: id, omit_messages: true })

    return this.track(resumed.session_id ?? id)
  }

  /** Detach. Running turns keep running in the gateway; their promises here reject. */
  close() {
    this.stop(new Error('The Hermes client was closed.'))
    this.gw.kill('closed')
  }

  /** @internal */
  request<T>(method: string, params: Record<string, unknown>): Promise<T> {
    if (this.fatal) { return Promise.reject(this.fatal) }

    return this.gw.request<T>(method, params)
  }

  /** @internal Resolves when the gateway is ready (now, or after the reconnect in progress). */
  ready(): Promise<void> {
    if (this.fatal) { return Promise.reject(this.fatal) }

    if (this.isReady) { return Promise.resolve() }

    return new Promise((resolve, reject) => this.readyWaiters.push({ reject, resolve }))
  }

  private track(id: string): Thread {
    const thread = this.threads.get(id) ?? new Thread(this, id)

    this.threads.set(id, thread)

    return thread
  }

  private stop(error: Error) {
    this.fatal ??= error

    for (const waiter of this.readyWaiters.splice(0)) { waiter.reject(this.fatal) }

    for (const thread of this.threads.values()) { thread.failAll(this.fatal) }
  }

  private onEvent(event: WireEvent) {
    const handler = CONNECTION_EVENTS[event.type]

    if (handler) { return handler(this, event) }

    if (event.session_id) { this.threads.get(event.session_id)?.onEvent(event) }
  }

  /** @internal Every gateway.ready after the first is a recovered connection. */
  onReady() {
    const reconnected = this.everReady

    this.everReady = this.isReady = true

    for (const waiter of this.readyWaiters.splice(0)) { waiter.resolve() }

    if (reconnected) {
      this.reconnectCount += 1
      this.options.onConnection?.({ reconnects: this.reconnectCount, state: 'connected' })

      for (const thread of this.threads.values()) { void thread.recover() }
    }
  }

  /** @internal */
  onDropped(event: WireEvent) {
    this.isReady = false
    const payload = event.payload as { attempt?: number; delay_ms?: number } | undefined

    if (this.everReady) {
      this.options.onConnection?.({ attempt: payload?.attempt ?? 0, delayMs: payload?.delay_ms ?? 0, state: 'reconnecting' })
    }
  }

  /** @internal */
  onIncompatible(event: WireEvent) {
    this.stop(new IncompatibleGatewayError(String((event.payload as { reason?: string } | undefined)?.reason)))
  }

  /** @internal Approvals are asked once per prompt id, also when a reconnect replays them. */
  async approve(thread: Thread, payload: Record<string, unknown>) {
    const promptId = String(payload.prompt_id ?? '')

    if (!promptId || this.asked.has(promptId)) { return }
    this.asked.add(promptId)
    const choices = Array.isArray(payload.choices) ? payload.choices.map(String) : ['once', 'deny']
    let choice: ApprovalChoice = 'deny'

    try {
      choice = this.options.onApproval
        ? await this.options.onApproval({ choices, command: payload.command as string | undefined,
          description: payload.description as string | undefined, promptId, threadId: thread.id })
        : 'deny'
    } catch {
      choice = 'deny'
    }

    await this.request('approval.respond', { choice, execution_generation: payload.execution_generation,
      prompt_id: promptId, session_id: thread.id })
  }
}

const CONNECTION_EVENTS: Record<string, (client: HermesClient, event: WireEvent) => void> = {
  'gateway.incompatible': (client, event) => client.onIncompatible(event),
  'gateway.ready': client => client.onReady(),
  'gateway.reconnecting': (client, event) => client.onDropped(event)
}

/** One conversation. `run` sends a prompt and resolves with the turn's final reply. */
export class Thread {
  private readonly turns = new Map<string, Turn>()

  /** @internal */
  constructor(private readonly client: HermesClient, readonly id: string) {}

  /** Send `text` as the next prompt. Prompts queue in order; each resolves when its turn ends. */
  async run(text: string, options: RunOptions = {}): Promise<TurnResult> {
    const receipt = await this.submit(text)
    const turn = this.turn(receipt.admission_id, options.onText)
    const onAbort = () => void this.cancel(receipt.admission_id)

    if (options.signal?.aborted) { onAbort() } else { options.signal?.addEventListener('abort', onAbort, { once: true }) }

    if (receipt.status === 'terminal') { void this.check(receipt.admission_id) }

    try {
      return await turn.result
    } finally {
      options.signal?.removeEventListener('abort', onAbort)
    }
  }

  /** Same `input_id` on every attempt: the gateway admits a prompt once, so a submit retried across a
   *  reconnect never runs twice. A gateway refusal is final. */
  private async submit(text: string): Promise<Receipt> {
    const inputId = randomUUID()

    for (let attempt = 1; ; attempt++) {
      await this.client.ready()

      try {
        return await this.client.request<Receipt>('prompt.submit', { input_id: inputId, session_id: this.id, text })
      } catch (error) {
        if (error instanceof JsonRpcGatewayError || attempt >= MAX_SUBMIT_ATTEMPTS) { throw error }
      }
    }
  }

  private turn(admissionId: string, onText?: (delta: string) => void): Turn {
    let settle!: (result: TurnResult) => void
    let fail!: (error: Error) => void
    const result = new Promise<TurnResult>((resolve, reject) => { settle = resolve; fail = reject })
    const turn: Turn = { fail, onText, result, settle, streamed: '' }

    this.turns.set(admissionId, turn)

    return turn
  }

  private async cancel(admissionId: string) {
    try {
      const receipt = await this.client.request<Receipt>('prompt.cancel', { admission_id: admissionId, session_id: this.id })

      if (receipt.status === 'terminal') { await this.check(admissionId) }
    } catch {
      // Settled before the cancel landed, or the connection dropped: recovery reads the receipt.
    }
  }

  /** Read the turn's receipt; a terminal one settles it with the saved reply. */
  private async check(admissionId: string) {
    const turn = this.turns.get(admissionId)

    if (!turn) { return }
    const receipt = await this.client.request<Receipt>('prompt.receipt',
      { admission_id: admissionId, include_result: true, session_id: this.id })

    if (receipt.status !== 'terminal' || !this.turns.delete(admissionId)) { return }
    turn.settle({ admissionId, outcome: receipt.outcome ?? 'completed', text: receipt.result?.final_response ?? turn.streamed })
  }

  /** @internal After a reconnect: subscribe to the conversation again, re-ask open approvals, and settle
   *  turns that ended while the connection was down. */
  async recover() {
    if (!this.turns.size) { return }

    try {
      await this.client.request('session.resume', { omit_messages: true, session_id: this.id })
      await Promise.all([...this.turns.keys()].map(id => this.check(id)))
    } catch {
      // The connection dropped again: the next ready runs this again.
    }
  }

  /** @internal */
  onEvent(event: WireEvent) {
    const payload = event.payload ?? {}
    const admission = event.admission_id ?? (payload.admission_id as string | undefined)

    if (event.type === 'approval.request') { return void this.client.approve(this, payload).catch(() => undefined) }

    if (event.type === 'message.delta' && admission) {
      const turn = this.turns.get(admission)
      const delta = typeof payload.text === 'string' ? payload.text : ''

      if (turn && delta) { turn.streamed += delta; turn.onText?.(delta) }

      return
    }

    if (event.type === 'message.complete' || event.type === 'session.replay_gap') {
      for (const id of admission && this.turns.has(admission) ? [admission] : [...this.turns.keys()]) {
        void this.check(id).catch(() => undefined)
      }
    }
  }

  /** @internal */
  failAll(error: Error) {
    for (const turn of this.turns.values()) { turn.fail(error) }
    this.turns.clear()
  }
}

export { AttachError, IncompatibleGatewayError, ProfileMismatchError }
