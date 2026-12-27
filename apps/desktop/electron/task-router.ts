/**
 * OPEN-VERSE v2.0.6 / v2.1.0 — the 3-tier capability-aware Task Router.
 *
 *   tier 1  this device covers every required capability -> run locally now
 *   tier 2  an eligible online worker covers them        -> dispatch, stream back
 *   tier 3  neither                                     -> structured status with
 *                                                          Queue Task / Cancel
 *
 * Tier 3 never hangs, never throws into the caller and never claims the task
 * ran: the registry read is bounded by a timeout, a missing capability filters
 * candidates *before* dispatch, and the decision carries an honest reason plus
 * a recovery affordance. That is the whole contract, and it is what the Task
 * view renders verbatim.
 *
 * State authority: main owns the decision, the queue and the transport. The
 * renderer receives decisions and progress and offers the two actions; it never
 * computes a route itself, so a stale renderer can never disagree with main.
 */

import fs from 'node:fs'
import path from 'node:path'
import { DatabaseSync } from 'node:sqlite'

import type { DevicePlatform, RegisteredDevice } from './account-sync'
import {
  classifyTask,
  deviceSupports,
  selectRouteCandidates,
  type CapabilityHost,
  type RouteCandidate,
  type TaskCapability
} from './task-capabilities'
import type { DispatchReceipt, TaskDispatchMessage, TaskRunState, TaskTransport } from './task-transport'

export type TaskRouteTier = 'local' | 'remote' | 'unavailable'

export type TaskRouteReason =
  | 'local-capable'
  | 'remote-capable'
  | 'no-capable-device'
  | 'not-signed-in'
  | 'registry-unreachable'

export type TaskRouteActionId = 'queue' | 'cancel' | 'retry'

export interface TaskRouteAction {
  id: TaskRouteActionId
  label: string
}

/** Verbatim from the routing spec — the Task view shows this string unchanged. */
export const NO_CAPABLE_DEVICE_MESSAGE =
  'No online computer found for this task. Queue it for when your desktop comes online?'

export const NO_CAPABLE_DEVICE_ACTIONS: readonly TaskRouteAction[] = [
  { id: 'queue', label: 'Queue Task' },
  { id: 'cancel', label: 'Cancel' }
]

const NOT_SIGNED_IN_MESSAGE = 'Sign in to OPEN-VERSE to run this task on another computer.'
const REGISTRY_UNREACHABLE_MESSAGE = "Couldn't reach your other computers just now."
const RETRY_ACTION: readonly TaskRouteAction[] = [
  { id: 'retry', label: 'Try again' },
  { id: 'cancel', label: 'Cancel' }
]

export interface TaskRouteDecision {
  tier: TaskRouteTier
  reason: TaskRouteReason
  required: TaskCapability[]
  /** Tier 2 only: the chosen worker, best candidate first already ordered. */
  target: RegisteredDevice | null
  /** Every eligible+capable worker, best first — for "Running on …" copy. */
  candidates: RouteCandidate[]
  /** Tier 3 only; null on tier 1 and tier 2. */
  message: string | null
  actions: readonly TaskRouteAction[]
}

export interface RouteTaskInput {
  taskId: string
  conversationId: string
  text: string
  payload?: unknown
  declared?: readonly TaskCapability[]
}

export interface TaskProgress {
  taskId: string
  /** The conversation this task belongs to, so the Task view can scope its card
   *  to the chat it was submitted from. Null for a transport event that names
   *  no conversation (a worker-side heartbeat, say). */
  conversationId: string | null
  tier: TaskRouteTier
  state: TaskRunState
  targetDeviceId: string | null
  detail: string | null
  updatedAt: number
}

export type TaskRouteEvent =
  | { kind: 'progress'; progress: TaskProgress }
  | { kind: 'output'; taskId: string; chunk: string; at: number }

export type TaskRouteEventListener = (event: TaskRouteEvent) => void

export interface TaskRouterOptions {
  /** `<OPENVERSE_HOME>`; the queue lives under `<home>/account-sync/`. */
  homeDir: string
  /** null when signed out — routing is account-scoped by Google `user_id`. */
  userId: () => string | null
  selfDeviceId: string
  platform: DevicePlatform
  /** This device's registry `capabilities` record. */
  capabilities: () => Record<string, unknown>
  /** Fresh registry read (backend first, mirror second). Must reject rather
   *  than resolve empty on failure, so "offline" never reads as "no devices". */
  registry: (userId: string) => Promise<RegisteredDevice[]>
  transport: TaskTransport
  /** Bounded so a dead backend cannot hold the submit button forever. */
  registryTimeoutMs?: number
  now?: () => number
  log?: (line: string) => void
}

interface QueuedTaskRow {
  task_id: string
  user_id: string
  conversation_id: string
  text: string
  payload: string | null
  required: string
  state: TaskRunState
  target_device_id: string | null
  detail: string | null
  created_at: number
  updated_at: number
}

function describe(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

/** Bounded await. A timeout rejects, so the caller can answer honestly instead
 *  of leaving the Task view spinning. */
function withTimeout<T>(promise: Promise<T>, ms: number, what: string): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error(`Timed out ${what} after ${ms}ms.`)), ms)
    timer.unref?.()
    promise.then(
      value => {
        clearTimeout(timer)
        resolve(value)
      },
      error => {
        clearTimeout(timer)
        reject(error)
      }
    )
  })
}

function decision(
  tier: TaskRouteTier,
  reason: TaskRouteReason,
  required: TaskCapability[],
  extra: Partial<Pick<TaskRouteDecision, 'target' | 'candidates' | 'message' | 'actions'>> = {}
): TaskRouteDecision {
  return {
    tier,
    reason,
    required,
    target: extra.target ?? null,
    candidates: extra.candidates ?? [],
    message: extra.message ?? null,
    actions: extra.actions ?? []
  }
}

/**
 * Owns the queue table. Kept apart from the conversation mirror on purpose: a
 * routing queue is disposable and rebuildable, conversation history is not, so
 * neither table's migrations can ever touch the other's file.
 */
class TaskQueue {
  private readonly db: DatabaseSync

  constructor(homeDir: string) {
    const dir = path.join(homeDir, 'account-sync')
    fs.mkdirSync(dir, { recursive: true })
    this.db = new DatabaseSync(path.join(dir, 'task-queue.sqlite'))
    this.db.exec(`
      CREATE TABLE IF NOT EXISTS task_queue (
        task_id TEXT PRIMARY KEY,
        user_id TEXT NOT NULL,
        conversation_id TEXT NOT NULL,
        text TEXT NOT NULL,
        payload TEXT,
        required TEXT NOT NULL,
        state TEXT NOT NULL,
        target_device_id TEXT,
        detail TEXT,
        created_at INTEGER NOT NULL,
        updated_at INTEGER NOT NULL
      );
      CREATE INDEX IF NOT EXISTS task_queue_user_state ON task_queue (user_id, state);
    `)
  }

  enqueue(row: QueuedTaskRow): void {
    this.db
      .prepare(
        `INSERT INTO task_queue
           (task_id, user_id, conversation_id, text, payload, required, state,
            target_device_id, detail, created_at, updated_at)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
         ON CONFLICT(task_id) DO UPDATE SET updated_at = excluded.updated_at`
      )
      .run(
        row.task_id,
        row.user_id,
        row.conversation_id,
        row.text,
        row.payload,
        row.required,
        row.state,
        row.target_device_id,
        row.detail,
        row.created_at,
        row.updated_at
      )
  }

  listQueued(userId: string): QueuedTaskRow[] {
    const rows = this.db
      .prepare(`SELECT * FROM task_queue WHERE user_id = ? AND state = 'queued' ORDER BY created_at`)
      .all(userId) as unknown as QueuedTaskRow[]
    return rows
  }

  update(taskId: string, patch: { state?: TaskRunState; targetDeviceId?: string | null; detail?: string | null }, updatedAt: number): void {
    const sets: string[] = ['updated_at = ?']
    const values: unknown[] = [updatedAt]
    if (patch.state !== undefined) {
      sets.push('state = ?')
      values.push(patch.state)
    }
    if (patch.targetDeviceId !== undefined) {
      sets.push('target_device_id = ?')
      values.push(patch.targetDeviceId)
    }
    if (patch.detail !== undefined) {
      sets.push('detail = ?')
      values.push(patch.detail)
    }
    values.push(taskId)
    this.db.prepare(`UPDATE task_queue SET ${sets.join(', ')} WHERE task_id = ?`).run(...(values as never[]))
  }

  remove(taskId: string): void {
    this.db.prepare('DELETE FROM task_queue WHERE task_id = ?').run(taskId)
  }

  countQueued(userId: string): number {
    const row = this.db
      .prepare(`SELECT COUNT(*) AS n FROM task_queue WHERE user_id = ? AND state = 'queued'`)
      .get(userId) as unknown as { n: number }
    return Number(row?.n ?? 0)
  }

  close(): void {
    try {
      this.db.close()
    } catch {
      // already closed
    }
  }
}

export class TaskRouter {
  private readonly options: TaskRouterOptions
  private readonly queue: TaskQueue
  private readonly listeners = new Set<TaskRouteEventListener>()
  private readonly progress = new Map<string, TaskProgress>()
  private readonly now: () => number
  private readonly log: (line: string) => void
  private closed = false

  constructor(options: TaskRouterOptions) {
    this.options = options
    this.now = options.now ?? Date.now
    this.log = options.log ?? (() => undefined)
    this.queue = new TaskQueue(options.homeDir)
    // Transport events advance honest state; they never invent one.
    options.transport.subscribe(event => {
      if (event.kind === 'status') {
        const known = this.progress.get(event.taskId)
        this.publishProgress({
          taskId: event.taskId,
          conversationId: known?.conversationId ?? null,
          tier: known?.tier ?? 'remote',
          state: event.state,
          targetDeviceId: known?.targetDeviceId ?? null,
          detail: event.detail ?? null,
          updatedAt: event.at
        })
      } else if (event.kind === 'output') {
        this.emit({ kind: 'output', taskId: event.taskId, chunk: event.chunk, at: event.at })
      } else {
        // Worker side: the task arrived. State stays `dispatching` until an
        // executor reports real progress — we do not claim to be running work
        // we have not started.
        this.publishProgress({
          taskId: event.message.taskId,
          conversationId: event.message.conversationId ?? null,
          tier: 'remote',
          state: 'dispatching',
          targetDeviceId: this.options.selfDeviceId,
          detail: 'Assigned to this computer.',
          updatedAt: event.at
        })
      }
    })
  }

  subscribe(listener: TaskRouteEventListener): () => void {
    this.listeners.add(listener)
    return () => {
      this.listeners.delete(listener)
    }
  }

  /** Last known progress per task, so a view that remounts repaints truth. */
  progressFor(taskId: string): TaskProgress | null {
    return this.progress.get(taskId) ?? null
  }

  private emit(event: TaskRouteEvent): void {
    for (const listener of [...this.listeners]) {
      try {
        listener(event)
      } catch {
        // one bad listener must not stop the stream
      }
    }
  }

  private publishProgress(progress: TaskProgress): void {
    this.progress.set(progress.taskId, progress)
    this.emit({ kind: 'progress', progress })
  }

  private host(): CapabilityHost {
    return { platform: this.options.platform, capabilities: this.options.capabilities() }
  }

  /**
   * Decide. Side-effect free apart from the bounded registry read, so the
   * renderer can call it for a pre-flight hint without dispatching anything.
   */
  async route(input: RouteTaskInput): Promise<TaskRouteDecision> {
    const required = classifyTask({ text: input.text, declared: input.declared })

    // Tier 1 first and unconditionally: a device that can do the work itself
    // never pays for a registry round trip.
    if (deviceSupports(this.host(), required)) {
      return decision('local', 'local-capable', required)
    }

    const userId = this.options.userId()
    if (!userId) {
      return decision('unavailable', 'not-signed-in', required, {
        message: NOT_SIGNED_IN_MESSAGE,
        actions: RETRY_ACTION
      })
    }

    let devices: RegisteredDevice[]
    try {
      devices = await withTimeout(
        this.options.registry(userId),
        this.options.registryTimeoutMs ?? 4_000,
        'checking your other computers'
      )
    } catch (error) {
      this.log(`task-router: registry read failed: ${describe(error)}`)
      return decision('unavailable', 'registry-unreachable', required, {
        message: REGISTRY_UNREACHABLE_MESSAGE,
        actions: RETRY_ACTION
      })
    }

    const candidates = selectRouteCandidates(devices, required, this.options.selfDeviceId)
    const target = candidates[0]?.device ?? null
    if (!target) {
      // Tier 3: honest reason, verbatim spec copy, both actions. No hang, no
      // crash, no claim that the task ran.
      return decision('unavailable', 'no-capable-device', required, {
        message: NO_CAPABLE_DEVICE_MESSAGE,
        actions: NO_CAPABLE_DEVICE_ACTIONS
      })
    }

    return decision('remote', 'remote-capable', required, { target, candidates })
  }

  /** Tier 2. Returns the transport's own receipt; an unaccepted dispatch is
   *  reported as-is so the view can fall back to the tier-3 affordance. */
  async dispatch(input: RouteTaskInput, routeDecision: TaskRouteDecision): Promise<DispatchReceipt> {
    if (routeDecision.tier !== 'remote' || !routeDecision.target) {
      return { accepted: false, reason: 'This task was not routed to another computer.' }
    }
    const message: TaskDispatchMessage = {
      taskId: input.taskId,
      userId: this.options.userId() ?? '',
      conversationId: input.conversationId,
      originDeviceId: this.options.selfDeviceId,
      targetDeviceId: routeDecision.target.device_id,
      required: routeDecision.required,
      payload: input.payload ?? { text: input.text },
      createdAt: this.now()
    }
    this.publishProgress({
      taskId: input.taskId,
      conversationId: input.conversationId,
      tier: 'remote',
      state: 'dispatching',
      targetDeviceId: routeDecision.target.device_id,
      detail: `Sending to ${routeDecision.target.device_name}.`,
      updatedAt: this.now()
    })
    const receipt = await this.options.transport.dispatch(message)
    if (!receipt.accepted) {
      this.publishProgress({
        taskId: input.taskId,
        conversationId: input.conversationId,
        tier: 'unavailable',
        state: 'failed',
        targetDeviceId: routeDecision.target.device_id,
        detail: receipt.reason ?? 'The task could not be sent.',
        updatedAt: this.now()
      })
    }
    return receipt
  }

  /** Tier 3, `Queue Task`. Persisted so it survives an app restart and is
   *  dispatched the moment a capable worker comes online. */
  queueTask(input: RouteTaskInput, routeDecision: TaskRouteDecision): TaskProgress {
    const userId = this.options.userId() ?? 'signed-out'
    const at = this.now()
    this.queue.enqueue({
      task_id: input.taskId,
      user_id: userId,
      conversation_id: input.conversationId,
      text: input.text,
      payload: input.payload === undefined ? null : JSON.stringify(input.payload),
      required: JSON.stringify(routeDecision.required),
      state: 'queued',
      target_device_id: null,
      detail: 'Waiting for a computer that can run it.',
      created_at: at,
      updated_at: at
    })
    const progress: TaskProgress = {
      taskId: input.taskId,
      conversationId: input.conversationId,
      tier: 'unavailable',
      state: 'queued',
      targetDeviceId: null,
      detail: 'Waiting for a computer that can run it.',
      updatedAt: at
    }
    this.publishProgress(progress)
    return progress
  }

  /** Tier 3, `Cancel` — and the way out of every other stuck state. */
  cancel(taskId: string): TaskProgress {
    this.queue.remove(taskId)
    const known = this.progress.get(taskId)
    const progress: TaskProgress = {
      taskId,
      conversationId: known?.conversationId ?? null,
      tier: known?.tier ?? 'unavailable',
      state: 'cancelled',
      targetDeviceId: known?.targetDeviceId ?? null,
      detail: 'Cancelled.',
      updatedAt: this.now()
    }
    this.publishProgress(progress)
    return progress
  }

  /**
   * Dispatch everything queued for this account that a now-online worker can
   * run. Called from the presence heartbeat, so "when your desktop comes
   * online" is a real trigger and not a promise. Tasks whose requirements are
   * still unmet stay queued — a queue entry is never dropped for being early.
   */
  async flushQueue(): Promise<number> {
    const userId = this.options.userId()
    if (!userId || this.closed) return 0
    const rows = this.queue.listQueued(userId)
    if (!rows.length) return 0

    let dispatched = 0
    for (const row of rows) {
      const input: RouteTaskInput = {
        taskId: row.task_id,
        conversationId: row.conversation_id,
        text: row.text,
        payload: row.payload ? safeParse(row.payload) : undefined,
        declared: safeParse(row.required) as TaskCapability[] | undefined
      }
      const decisionResult = await this.route(input)
      if (decisionResult.tier === 'local') {
        // Runnable here now. Move it out of `queued` so the next flush cannot
        // dispatch it twice; `dispatching` is the honest state — it has been
        // handed to this computer, and only a real executor may advance it to
        // `running` or `succeeded`.
        this.queue.update(
          row.task_id,
          { state: 'dispatching', targetDeviceId: this.options.selfDeviceId, detail: 'Handed to this computer.' },
          this.now()
        )
        this.publishProgress({
          taskId: row.task_id,
          conversationId: row.conversation_id,
          tier: 'local',
          state: 'dispatching',
          targetDeviceId: this.options.selfDeviceId,
          detail: 'Handed to this computer.',
          updatedAt: this.now()
        })
        dispatched += 1
        continue
      }
      if (decisionResult.tier !== 'remote') continue
      const receipt = await this.dispatch(input, decisionResult)
      if (receipt.accepted) {
        // Leave `queued` or the next flush would send it a second time.
        this.queue.update(
          row.task_id,
          { state: 'dispatching', targetDeviceId: decisionResult.target?.device_id ?? null, detail: receipt.reason ?? null },
          this.now()
        )
        dispatched += 1
      } else {
        this.queue.update(row.task_id, { detail: receipt.reason ?? null }, this.now())
      }
    }
    this.log(`task-router: flushed ${dispatched}/${rows.length} queued task(s)`)
    return dispatched
  }

  queuedCount(): number {
    const userId = this.options.userId()
    return userId ? this.queue.countQueued(userId) : 0
  }

  close(): void {
    if (this.closed) return
    this.closed = true
    this.listeners.clear()
    this.progress.clear()
    this.queue.close()
  }
}

function safeParse(raw: string): unknown {
  try {
    return JSON.parse(raw)
  } catch {
    return undefined
  }
}
