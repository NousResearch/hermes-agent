import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { afterEach, describe, expect, test } from 'vitest'

import type { RegisteredDevice } from './account-sync'
import { NO_CAPABLE_DEVICE_MESSAGE, type TaskRouteEvent } from './task-router'
import { TaskRouter, type RouteTaskInput, type TaskRouteDecision } from './task-router'
import type { DispatchReceipt, TaskDispatchMessage, TaskTransport, TaskTransportEvent } from './task-transport'

class FakeTransport implements TaskTransport {
  readonly name = 'fake'
  readonly dispatched: TaskDispatchMessage[] = []
  accepted = true
  private readonly listeners = new Set<(event: TaskTransportEvent) => void>()

  async connect(): Promise<void> {}

  async dispatch(message: TaskDispatchMessage): Promise<DispatchReceipt> {
    if (!this.accepted) return { accepted: false, reason: 'Backend said no.' }
    this.dispatched.push(message)
    return { accepted: true }
  }

  subscribe(listener: (event: TaskTransportEvent) => void): () => void {
    this.listeners.add(listener)
    return () => {
      this.listeners.delete(listener)
    }
  }

  close(): void {}

  emit(event: TaskTransportEvent): void {
    for (const listener of [...this.listeners]) listener(event)
  }
}

function worker(overrides: Partial<RegisteredDevice> = {}): RegisteredDevice {
  return {
    device_id: 'desktop-1',
    user_id: 'user-1',
    device_name: 'Workstation',
    platform: 'windows',
    app_version: '2.0.6',
    capabilities: {},
    status: 'online',
    last_seen_at: 1_000,
    created_at: 0,
    control_enabled: true,
    ...overrides
  }
}

const SHELL_TASK: RouteTaskInput = {
  taskId: 'task-1',
  conversationId: 'conv-1',
  text: 'run pnpm install and the test suite'
}

interface Harness {
  router: TaskRouter
  transport: FakeTransport
  registryCalls: () => number
  setDevices: (devices: RegisteredDevice[]) => void
  setRegistry: (fn: (userId: string) => Promise<RegisteredDevice[]>) => void
}

let active: Harness | null = null

/** Every temp home a harness opened, closed out after each test. */
const TEMP_HOMES: string[] = []

function harness(options: { platform?: 'windows' | 'android'; signedIn?: boolean; registry?: (userId: string) => Promise<RegisteredDevice[]> } = {}): Harness {
  const homeDir = mkdtempSync(join(tmpdir(), 'openverse-task-router-'))
  TEMP_HOMES.push(homeDir)
  const transport = new FakeTransport()
  let calls = 0
  let devices: RegisteredDevice[] = []
  let registry =
    options.registry ?? (async (): Promise<RegisteredDevice[]> => {
      calls += 1
      return devices
    })

  const router = new TaskRouter({
    homeDir,
    userId: () => (options.signedIn === false ? null : 'user-1'),
    selfDeviceId: 'phone-1',
    platform: options.platform ?? 'android',
    capabilities: () => (options.platform === 'windows' ? { terminal: true } : { terminal: false }),
    registry: userId => registry(userId),
    transport,
    registryTimeoutMs: 50,
    now: () => 1_000
  })

  return {
    router,
    transport,
    registryCalls: () => calls,
    setDevices: next => {
      devices = next
    },
    setRegistry: next => {
      registry = next
    }
  }
}

function useHarness(options?: Parameters<typeof harness>[0]): Harness {
  active = harness(options)
  return active
}

afterEach(() => {
  active?.router.close()
  active = null
  for (const dir of TEMP_HOMES.splice(0)) {
    try {
      rmSync(dir, { recursive: true, force: true })
    } catch {
      // best effort — a leftover temp dir must not fail the suite
    }
  }
})

describe('tier 1 — run locally', () => {
  test('a device that can do the work never reads the registry', async () => {
    const h = useHarness({ platform: 'windows' })
    const decision = await h.router.route(SHELL_TASK)
    expect(decision.tier).toBe('local')
    expect(decision.reason).toBe('local-capable')
    expect(decision.target).toBeNull()
    expect(decision.message).toBeNull()
    expect(h.registryCalls()).toBe(0)
  })

  test('an ordinary chat is local on a phone too', async () => {
    const h = useHarness({ platform: 'android' })
    const decision = await h.router.route({ ...SHELL_TASK, text: 'hello there' })
    expect(decision.tier).toBe('local')
    expect(decision.required).toEqual(['chat', 'web_search'])
    expect(h.registryCalls()).toBe(0)
  })
})

describe('tier 2 — dispatch to a capable worker', () => {
  test('a phone task that needs a shell goes to the consented desktop', async () => {
    const h = useHarness({ platform: 'android' })
    h.setDevices([worker()])
    const decision = await h.router.route(SHELL_TASK)
    expect(decision.tier).toBe('remote')
    expect(decision.reason).toBe('remote-capable')
    expect(decision.target?.device_id).toBe('desktop-1')
    expect(decision.message).toBeNull()
    expect(h.registryCalls()).toBe(1)
  })

  test('dispatch sends a self-describing payload and reports honest progress', async () => {
    const h = useHarness({ platform: 'android' })
    h.setDevices([worker()])
    const decision = await h.router.route(SHELL_TASK)
    const receipt = await h.router.dispatch(SHELL_TASK, decision)

    expect(receipt.accepted).toBe(true)
    expect(h.transport.dispatched).toHaveLength(1)
    expect(h.transport.dispatched[0]).toMatchObject({
      taskId: 'task-1',
      originDeviceId: 'phone-1',
      targetDeviceId: 'desktop-1',
      conversationId: 'conv-1'
    })
    expect(h.transport.dispatched[0].required).toContain('shell')

    const progress = h.router.progressFor('task-1')
    expect(progress?.state).toBe('dispatching')
    expect(progress?.targetDeviceId).toBe('desktop-1')
    // The Task view scopes its card by conversation — without this the card
    // would paint over whichever chat happened to be in front.
    expect(progress?.conversationId).toBe('conv-1')
  })

  test('a refused dispatch surfaces the reason instead of claiming success', async () => {
    const h = useHarness({ platform: 'android' })
    h.setDevices([worker()])
    h.transport.accepted = false
    const decision = await h.router.route(SHELL_TASK)
    const receipt = await h.router.dispatch(SHELL_TASK, decision)

    expect(receipt.accepted).toBe(false)
    expect(receipt.reason).toBe('Backend said no.')
    expect(h.router.progressFor('task-1')?.state).toBe('failed')
  })

  test('dispatching a decision that is not tier 2 is refused, not silently run', async () => {
    const h = useHarness({ platform: 'windows' })
    const decision = await h.router.route(SHELL_TASK)
    const receipt = await h.router.dispatch(SHELL_TASK, decision)
    expect(receipt.accepted).toBe(false)
    expect(h.transport.dispatched).toHaveLength(0)
  })
})

describe('tier 3 — the honest structured status', () => {
  test('no capable device returns the verbatim message and exactly two actions', async () => {
    const h = useHarness({ platform: 'android' })
    h.setDevices([
      worker({ device_id: 'offline', status: 'offline' }),
      worker({ device_id: 'unconsented', control_enabled: false }),
      worker({ device_id: 'phone', platform: 'android', control_enabled: true })
    ])

    const decision = await h.router.route(SHELL_TASK)
    expect(decision.tier).toBe('unavailable')
    expect(decision.reason).toBe('no-capable-device')
    expect(decision.target).toBeNull()
    expect(decision.message).toBe(NO_CAPABLE_DEVICE_MESSAGE)
    expect(decision.message).toBe(
      'No online computer found for this task. Queue it for when your desktop comes online?'
    )
    expect(decision.actions.map(action => action.label)).toEqual(['Queue Task', 'Cancel'])
    expect(decision.actions.map(action => action.id)).toEqual(['queue', 'cancel'])
  })

  test('an empty registry is the same tier-3 answer, not a crash', async () => {
    const h = useHarness({ platform: 'android' })
    h.setDevices([])
    const decision = await h.router.route(SHELL_TASK)
    expect(decision.tier).toBe('unavailable')
    expect(decision.reason).toBe('no-capable-device')
  })

  test('a rejected registry read degrades honestly instead of reading as "no devices"', async () => {
    const h = useHarness({
      platform: 'android',
      registry: async () => {
        throw new Error('backend down')
      }
    })
    const decision = await h.router.route(SHELL_TASK)
    expect(decision.tier).toBe('unavailable')
    expect(decision.reason).toBe('registry-unreachable')
    expect(decision.message).toBe("Couldn't reach your other computers just now.")
    expect(decision.actions.map(action => action.id)).toEqual(['retry', 'cancel'])
  })

  test('a hanging registry is bounded — the task never sits and spins', async () => {
    const h = useHarness({
      platform: 'android',
      registry: () => new Promise<RegisteredDevice[]>(() => undefined)
    })
    const started = Date.now()
    const decision = await h.router.route(SHELL_TASK)
    expect(Date.now() - started).toBeLessThan(2_000)
    expect(decision.tier).toBe('unavailable')
    expect(decision.reason).toBe('registry-unreachable')
  })

  test('signed out, a task that needs a computer says so rather than pretending', async () => {
    const h = useHarness({ platform: 'android', signedIn: false })
    const decision = await h.router.route(SHELL_TASK)
    expect(decision.tier).toBe('unavailable')
    expect(decision.reason).toBe('not-signed-in')
    expect(decision.message).toBe('Sign in to OPEN-VERSE to run this task on another computer.')
    expect(h.registryCalls()).toBe(0)
  })
})

describe('queue and cancel', () => {
  test('Queue Task persists the task and reports queued progress', async () => {
    const h = useHarness({ platform: 'android' })
    h.setDevices([])
    const decision = await h.router.route(SHELL_TASK)
    h.router.queueTask(SHELL_TASK, decision)

    expect(h.router.queuedCount()).toBe(1)
    expect(h.router.progressFor('task-1')?.state).toBe('queued')
    expect(h.router.progressFor('task-1')?.detail).toBe('Waiting for a computer that can run it.')
    expect(h.router.progressFor('task-1')?.conversationId).toBe('conv-1')
  })

  test('Cancel removes it and never leaves the task looking alive', async () => {
    const h = useHarness({ platform: 'android' })
    h.setDevices([])
    h.router.queueTask(SHELL_TASK, await h.router.route(SHELL_TASK))
    expect(h.router.queuedCount()).toBe(1)

    h.router.cancel('task-1')
    expect(h.router.queuedCount()).toBe(0)
    expect(h.router.progressFor('task-1')?.state).toBe('cancelled')
  })

  test('a queued task dispatches the moment a capable desktop comes online', async () => {
    const h = useHarness({ platform: 'android' })
    h.setDevices([])
    h.router.queueTask(SHELL_TASK, await h.router.route(SHELL_TASK))
    expect(h.transport.dispatched).toHaveLength(0)

    h.setDevices([worker()])
    const flushed = await h.router.flushQueue()

    expect(flushed).toBe(1)
    expect(h.transport.dispatched).toHaveLength(1)
    expect(h.transport.dispatched[0].targetDeviceId).toBe('desktop-1')
    expect(h.router.queuedCount()).toBe(0)
  })

  test('a task whose requirements are still unmet stays queued, never dropped', async () => {
    const h = useHarness({ platform: 'android' })
    h.setDevices([])
    h.router.queueTask(SHELL_TASK, await h.router.route(SHELL_TASK))

    // A desktop comes online but still cannot run shell work.
    h.setDevices([worker({ capabilities: { task_capabilities: ['chat', 'web_search'] } })])
    const flushed = await h.router.flushQueue()

    expect(flushed).toBe(0)
    expect(h.transport.dispatched).toHaveLength(0)
    expect(h.router.queuedCount()).toBe(1)
  })

  test('flushing with nothing queued is a no-op', async () => {
    const h = useHarness({ platform: 'android' })
    expect(await h.router.flushQueue()).toBe(0)
    expect(h.transport.dispatched).toHaveLength(0)
  })
})

describe('streaming back to the Task view', () => {
  test('worker status and output reach every subscriber', async () => {
    const h = useHarness({ platform: 'android' })
    h.setDevices([worker()])
    const decision: TaskRouteDecision = await h.router.route(SHELL_TASK)
    await h.router.dispatch(SHELL_TASK, decision)

    const seen: TaskRouteEvent[] = []
    h.router.subscribe(event => seen.push(event))
    h.transport.emit({ kind: 'status', taskId: 'task-1', state: 'running', at: 2_000 })
    h.transport.emit({ kind: 'output', taskId: 'task-1', chunk: 'line 1\n', at: 2_001 })

    expect(seen).toHaveLength(2)
    expect(seen[0]).toMatchObject({ kind: 'progress' })
    expect(h.router.progressFor('task-1')?.state).toBe('running')
    // A status event names no conversation; the router carries the one it
    // recorded at dispatch so the card still lands in the right chat.
    expect(h.router.progressFor('task-1')?.conversationId).toBe('conv-1')
    expect(seen[1]).toMatchObject({ kind: 'output', chunk: 'line 1\n' })
  })

  test('an arriving assignment does not claim work is already running', async () => {
    const h = useHarness({ platform: 'windows' })
    h.transport.emit({
      kind: 'assign',
      at: 3_000,
      message: {
        taskId: 'task-9',
        userId: 'user-1',
        conversationId: 'conv-1',
        originDeviceId: 'phone-1',
        targetDeviceId: 'phone-1',
        required: ['chat'],
        payload: { text: 'hi' },
        createdAt: 3_000
      }
    })
    expect(h.router.progressFor('task-9')?.state).toBe('dispatching')
    expect(h.router.progressFor('task-9')?.detail).toBe('Assigned to this computer.')
  })

  test('a throwing listener cannot stop delivery to the others', async () => {
    const h = useHarness({ platform: 'android' })
    h.router.subscribe(() => {
      throw new Error('bad listener')
    })
    let delivered = 0
    h.router.subscribe(() => {
      delivered += 1
    })
    h.transport.emit({ kind: 'status', taskId: 'task-1', state: 'running', at: 1 })
    expect(delivered).toBe(1)
  })
})
