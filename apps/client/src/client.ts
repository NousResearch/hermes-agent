/** The supported client: attach to a profile's gateway, start or resume threads, run turns with
 *  streaming, cancellation and an approval callback, and carry threads across a dropped connection.
 *  The transport is `@hermes/shared/gateway-client`, the one the Ink TUI uses; requests and events are
 *  typed by the gateway's generated contract, and only the public shapes below are this package's own. */
import { randomUUID } from 'node:crypto'

import { GatewayClient } from '@hermes/shared/gateway-client'
import type { AnyGatewayEvent, CanonicalApprovalPrompt, CanonicalRpcMethod, CanonicalRpcMethods } from '@hermes/shared/gateway-types'
import { JsonRpcGatewayError } from '@hermes/shared/json-rpc-channel'

import { type Grant, hermesAttach } from './attach.js'
import { incompatibility } from './compatibility.js'
import { AttachError, IncompatibleGatewayError, LostTurnError, ProfileMismatchError } from './errors.js'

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
  /** Asked once for every approval a turn needs, also one opened while the connection was down.
   *  Unset, or a throw: the request is denied. */
  onApproval?: (request: ApprovalRequest) => ApprovalChoice | Promise<ApprovalChoice>
  /** Connection changes after the first connect (drops and recoveries). */
  onConnection?: (event: ConnectionEvent) => void
  /** How long `connect` waits for a ready gateway (default 60 s). */
  connectTimeoutMs?: number
  /** Advanced: where each connection comes from instead of `hermes gateway attach` (called per dial). */
  attach?: (start: boolean, recover: boolean) => Promise<Grant>
}

export interface RunOptions {
  /** Aborting cancels the turn (`prompt.cancel`, resent after a drop); the result reports the gateway's outcome. */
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

type Rpc<M extends CanonicalRpcMethod> = CanonicalRpcMethods[M]
type Snapshot = Rpc<'session.resume'>['result']
type Receipt = Rpc<'prompt.receipt'>['result']

interface Turn { settle: (result: TurnResult) => void; fail: (error: Error) => void; onText?: (delta: string) => void; streamed: string }

/** Transport failures (a drop, a timeout) a request survives: each attempt first waits for a ready,
 *  resubscribed connection. A gateway refusal is never retried. */
const MAX_ATTEMPTS = 5

export class HermesClient {
  private readonly gw: GatewayClient
  private readonly threads = new Map<string, Thread>()
  private fatal: Error | undefined
  private readyWaiters: { resolve: () => void; reject: (error: Error) => void }[] = []
  private isReady = false
  private reconnectCount = 0
  /** Bumped on every `gateway.ready`: a thread is subscribed only on the connection it last resumed on. */
  private generation = 0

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
    this.gw.on('event', (event: AnyGatewayEvent) => this.onEvent(event))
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
    const generation = this.generation
    const created = await this.call('session.create', options.cwd ? { cwd: options.cwd } : {})

    return this.track(created.session_id).subscribed(created, generation)
  }

  /** An existing conversation of the attached profile, by its id. Approvals it is waiting on reach `onApproval`. */
  async resumeThread(id: string): Promise<Thread> {
    const generation = this.generation
    const resumed = await this.call('session.resume', { omit_messages: true, session_id: id })

    return this.track(resumed.session_id).subscribed(resumed, generation)
  }

  /** Detach. Running turns keep running in the gateway; their promises here reject. */
  close() {
    this.stop(new Error('The Hermes client was closed.'))
    this.gw.kill('closed')
  }

  /** @internal A typed request on the current connection. */
  call<M extends CanonicalRpcMethod>(method: M, params: Rpc<M>['params']): Promise<Rpc<M>['result']> {
    if (this.fatal) { return Promise.reject(this.fatal) }

    return this.gw.request<Rpc<M>['result']>(method, params as Record<string, unknown>)
  }

  /** @internal Run `action` until the gateway answers it: a transport failure waits for the next ready
   *  connection and tries again, up to `MAX_ATTEMPTS`; a refusal or a closed client is final. `open`
   *  false: the work no longer matters (the turn settled), give up quietly with `undefined`. */
  async persist<T>(action: () => Promise<T>, open: () => boolean = () => true): Promise<T | undefined> {
    for (let attempt = 1; ; attempt++) {
      await this.ready()

      if (!open()) { return undefined }

      try {
        return await action()
      } catch (error) {
        if (error instanceof JsonRpcGatewayError || this.fatal || attempt >= MAX_ATTEMPTS) { throw error }
      }
    }
  }

  /** @internal Resolves when the gateway is ready (now, or after the reconnect in progress). */
  ready(): Promise<void> {
    if (this.fatal) { return Promise.reject(this.fatal) }

    if (this.isReady) { return Promise.resolve() }

    return new Promise((resolve, reject) => this.readyWaiters.push({ reject, resolve }))
  }

  /** @internal */
  get connection(): number {
    return this.generation
  }

  /** @internal Replays the open prompts a resume returned (approvals asked while the socket was down)
   *  through the shared transport's path, so they arrive as ordinary `approval.request` events. */
  hydrate(snapshot: Snapshot) {
    this.gw.hydrateSharedPrompts(snapshot)
  }

  /** @internal */
  forget(thread: Thread) {
    if (this.threads.get(thread.id) === thread) { this.threads.delete(thread.id) }
  }

  private track(id: string): Thread {
    const thread = this.threads.get(id) ?? new Thread(this, id, this.options.onApproval)

    this.threads.set(id, thread)

    return thread
  }

  private stop(error: Error) {
    this.fatal ??= error

    for (const waiter of this.readyWaiters.splice(0)) { waiter.reject(this.fatal) }

    for (const thread of this.threads.values()) { thread.failAll(this.fatal) }
  }

  private onEvent(event: AnyGatewayEvent) {
    switch (event.type) {
      case 'gateway.ready': return this.onReady()
      case 'gateway.reconnecting': return this.onDropped(event.payload)
      case 'gateway.incompatible': return this.stop(new IncompatibleGatewayError(String(event.payload?.reason)))
      default: if (event.session_id) { this.threads.get(event.session_id)?.onEvent(event) }
    }
  }

  /** Every gateway.ready after the first is a recovered connection, on which no thread is subscribed yet. */
  private onReady() {
    const reconnected = this.generation > 0

    this.generation += 1
    this.isReady = true

    for (const waiter of this.readyWaiters.splice(0)) { waiter.resolve() }

    if (reconnected) {
      this.reconnectCount += 1
      this.options.onConnection?.({ reconnects: this.reconnectCount, state: 'connected' })

      for (const thread of this.threads.values()) { thread.recover() }
    }
  }

  private onDropped(payload: { attempt?: number; delay_ms?: number } | undefined) {
    this.isReady = false

    if (this.generation > 0) {
      this.options.onConnection?.({ attempt: payload?.attempt ?? 0, delayMs: payload?.delay_ms ?? 0, state: 'reconnecting' })
    }
  }
}

/** One conversation. `run` sends a prompt and resolves with the turn's final reply. */
export class Thread {
  private readonly turns = new Map<string, Turn>()
  /** Approvals of the open turns: the cached answer (the callback runs once per prompt) and whether
   *  it is being sent. Dropped when the last open turn settles. */
  private readonly approvals = new Map<string, { choice: Promise<ApprovalChoice>; sending: boolean }>()
  private submitting = 0
  private released = false
  private subscribedOn = -1
  private subscriptionId: string | undefined
  private resubscribing: Promise<void> | undefined

  /** @internal */
  constructor(private readonly client: HermesClient, readonly id: string,
    private readonly onApproval?: HermesClientOptions['onApproval']) {}

  /** Send `text` as the next prompt. Prompts queue in order; each resolves when its turn ends, and rejects
   *  with `LostTurnError` when a gateway restart lost it (see `discardLostTurn`). */
  async run(text: string, options: RunOptions = {}): Promise<TurnResult> {
    if (this.released) { throw new Error(`Thread ${this.id} was released.`) }
    this.submitting++
    let receipt

    try {
      receipt = await this.submit(text)
    } finally {
      this.submitting--
    }

    const admissionId = receipt.admission_id
    const result = new Promise<TurnResult>((settle, fail) =>
      this.turns.set(admissionId, { fail, onText: options.onText, settle, streamed: '' }))
    const onAbort = () => void this.cancel(admissionId)

    if (options.signal?.aborted) { onAbort() } else { options.signal?.addEventListener('abort', onAbort, { once: true }) }

    if (receipt.status !== 'queued' && receipt.status !== 'started') { this.check(admissionId) }

    try {
      return await result
    } finally {
      options.signal?.removeEventListener('abort', onAbort)
    }
  }

  /** Acknowledge a turn a gateway restart lost so the prompts queued behind it run. It is never re-run;
   *  send it again with `run` if it still matters. */
  async discardLostTurn(lost: Pick<LostTurnError, 'admissionId' | 'executionGeneration'>): Promise<void> {
    if (this.released) { throw new Error(`Thread ${this.id} was released.`) }
    if (lost.executionGeneration === null) { throw new Error(`Turn ${lost.admissionId} has no generation to acknowledge.`) }
    const generation = lost.executionGeneration

    await this.client.persist(async () => {
      await this.attach()

      return this.client.call('prompt.resolve_unknown',
        { admission_id: lost.admissionId, execution_generation: generation, session_id: this.id })
    })
  }

  /** Stop following this conversation: the client forgets it and the gateway drops this subscription.
   *  Refused while a turn is running (cancel or await it first). */
  release() {
    if (this.released) { return }
    const active = this.turns.size + this.submitting

    if (active) { throw new Error(`Thread ${this.id} still has ${active} running turn(s).`) }
    this.released = true
    this.client.forget(this)
    this.approvals.clear()
    const subscription = this.subscriptionId

    if (subscription && this.subscribedOn === this.client.connection) {
      void this.client.call('session.detach', { session_id: this.id, subscription_id: subscription }).catch(() => undefined)
    }
  }

  /** @internal The snapshot a create or resume on connection `generation` returned. */
  subscribed(snapshot: Snapshot, generation: number): this {
    if (generation === this.client.connection) {
      this.subscribedOn = generation
      this.subscriptionId = snapshot.subscription_id
    }
    this.client.hydrate(snapshot)

    return this
  }

  /** Same `input_id` on every attempt: the gateway admits a prompt once, so a submit retried across a
   *  reconnect never runs twice. Each attempt first resubscribes on the current connection. */
  private async submit(text: string) {
    const inputId = randomUUID()
    const receipt = await this.client.persist(async () => {
      await this.attach()

      return this.client.call('prompt.submit', { input_id: inputId, session_id: this.id, text })
    })

    if (!receipt || !('admission_id' in receipt)) { throw new Error('The gateway did not admit the prompt.') }

    return receipt
  }

  /** Subscribe on the current connection, once per connection (concurrent callers share the resume). */
  private async attach() {
    while (this.subscribedOn !== this.client.connection) {
      await this.client.ready()
      this.resubscribing ??= this.resubscribe().finally(() => { this.resubscribing = undefined })
      await this.resubscribing
    }
  }

  private async resubscribe() {
    const generation = this.client.connection
    const snapshot = await this.client.call('session.resume', { omit_messages: true, session_id: this.id })

    this.subscribed(snapshot, generation)

    for (const admissionId of this.turns.keys()) { this.check(admissionId) }
  }

  /** Resent until acknowledged (or the turn settles); a refusal means the turn already ended. */
  private async cancel(admissionId: string) {
    const open = () => this.turns.has(admissionId)

    try {
      const receipt = await this.client.persist(async () => {
        await this.attach()

        return this.client.call('prompt.cancel', { admission_id: admissionId, session_id: this.id })
      }, open)

      // Cancel returns status only. A completed turn can already have a saved reply.
      if (receipt && open()) { this.check(admissionId) }
    } catch {
      if (open()) { this.check(admissionId) }
    }
  }

  /** Read the turn's receipt and settle it when it ended; never rejects (a final failure fails the turn). */
  private check(admissionId: string) {
    const open = () => this.turns.has(admissionId)

    void this.client.persist(async () => {
      await this.attach()

      return this.client.call('prompt.receipt', { admission_id: admissionId, include_result: true, session_id: this.id })
    }, open).then(receipt => receipt && this.settle(receipt),
      (error: unknown) => this.finish(admissionId)?.fail(error instanceof Error ? error : new Error(String(error))))
  }

  private settle(receipt: Receipt) {
    if (receipt.status === 'unknown') {
      return void this.finish(receipt.admission_id)?.fail(new LostTurnError(receipt.admission_id, receipt.execution_generation))
    }

    if (receipt.status !== 'terminal') { return }
    const turn = this.finish(receipt.admission_id)
    const saved = (receipt.result as { final_response?: unknown } | null | undefined)?.final_response

    turn?.settle({ admissionId: receipt.admission_id, outcome: receipt.outcome ?? 'completed',
      text: typeof saved === 'string' ? saved : turn.streamed })
  }

  /** Remove a turn; with the last one gone, its approval records go too. */
  private finish(admissionId: string): Turn | undefined {
    const turn = this.turns.get(admissionId)

    this.turns.delete(admissionId)

    if (!this.turns.size) { this.approvals.clear() }

    return turn
  }

  /** Ask the callback once, then send the answer until the gateway acknowledges it. */
  private async approve(prompt: CanonicalApprovalPrompt) {
    const promptId = prompt.prompt_id
    let record = this.approvals.get(promptId)

    if (!promptId || record?.sending) { return }

    if (!record) {
      const request: ApprovalRequest = { choices: prompt.choices ?? ['once', 'deny'], command: prompt.command,
        description: prompt.description, promptId, threadId: this.id }

      record = { choice: Promise.resolve().then(() => this.onApproval?.(request) ?? 'deny').catch(() => 'deny'), sending: false }
      this.approvals.set(promptId, record)
    }
    const answer = record

    answer.sending = true

    try {
      const choice = await answer.choice

      await this.client.persist(async () => {
        await this.attach()

        return this.client.call('approval.respond',
          { choice, execution_generation: prompt.execution_generation, prompt_id: promptId, session_id: this.id })
      }, () => this.approvals.get(promptId) === answer)
    } finally {
      answer.sending = false
    }
  }

  /** @internal After a reconnect: threads with open work resubscribe now (which re-asks open approvals and
   *  settles turns that ended meanwhile); idle ones resubscribe on their next `run`. */
  recover() {
    if (!this.turns.size && !this.approvals.size) { return }

    void this.client.persist(() => this.attach()).catch(() => undefined)
  }

  /** @internal */
  onEvent(event: AnyGatewayEvent) {
    switch (event.type) {
      case 'approval.request':
        return void (event.payload && this.approve(event.payload).catch(() => undefined))
      case 'message.delta': {
        const turn = event.admission_id ? this.turns.get(event.admission_id) : undefined
        const delta = event.payload?.text ?? ''

        if (turn && delta) { turn.streamed += delta; turn.onText?.(delta) }

        return
      }
      case 'message.complete':
      case 'session.replay_gap':
        for (const id of event.admission_id && this.turns.has(event.admission_id) ? [event.admission_id] : [...this.turns.keys()]) {
          this.check(id)
        }
    }
  }

  /** @internal */
  failAll(error: Error) {
    for (const turn of this.turns.values()) { turn.fail(error) }
    this.turns.clear()
    this.approvals.clear()
  }
}

export { AttachError, IncompatibleGatewayError, LostTurnError, ProfileMismatchError }
