// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { UpdateReceiptDetail } from '@/api/system'
import type { DesktopRegistryConnection } from '@/global'
import type { ActionStatusResponse, UpdateReceiptSummary } from '@/types/hermes'

type Owner = { connectionId: null | string }

const getActionStatus =
  vi.fn<(name: string, lines: number, profile: undefined, owner: Owner, actionId?: string) => Promise<unknown>>()
const getUpdateReceipt = vi.fn<(owner: Owner) => Promise<{ receipt: UpdateReceiptDetail }>>()
const checkHermesUpdate = vi.fn<(force: boolean, owner: Owner) => Promise<unknown>>()

vi.mock('@/api/system', () => ({ checkHermesUpdate, getActionStatus, getUpdateReceipt }))

const { $connectionsRegistry } = await import('@/store/connection-registry-state')
const { $machineVersions } = await import('@/store/machine-versions')

const {
  $machineUpdateMessages,
  $machineUpdateRuns,
  adoptMachineUpdate,
  beginMachineUpdate,
  checkMachineUpdateAgain,
  clearSettledMachineUpdates,
  failMachineUpdate,
  followMachineUpdate,
  startMachineUpdateFollowing,
  stopMachineUpdateFollowing
} = await import('./machine-update-progress')

const STORAGE_KEY = 'hermes.desktop.machineUpdates.v1'
const NOW = Date.parse('2026-12-27T10:00:00Z')

const row = (id: string, over: Partial<DesktopRegistryConnection> = {}): DesktopRegistryConnection => ({
  id,
  kind: 'remote',
  label: id,
  tokenPreview: null,
  tokenSet: true,
  url: `https://${id}.example`,
  ...over
})

const HOMELAB = row('homelab')
const STUDIO = row('studio')

const saveMachines = (...connections: DesktopRegistryConnection[]) => $connectionsRegistry.set({ connections } as never)

const status = (over: Partial<ActionStatusResponse> = {}): ActionStatusResponse => ({
  exit_code: null,
  lines: [],
  name: 'hermes-update',
  pid: 1,
  running: true,
  ...over
})

const receipt = (over: Partial<UpdateReceiptSummary> = {}): UpdateReceiptSummary => ({
  action_id: 'a1',
  finished_at: '2026-12-27T10:05:00Z',
  fleet_states: [],
  outcome: 'success',
  post_sha: null,
  post_version: null,
  pre_sha: null,
  started_at: '2026-12-27T10:00:00Z',
  ...over
})

const finished = (over: Partial<UpdateReceiptSummary> = {}) => status({ receipt: receipt(over), running: false })

const version = (behind: boolean) => ({
  behind: behind ? 1 : 0,
  can_apply: true,
  current_version: behind ? '1.0.0' : '1.1.0',
  install_method: 'git',
  message: null,
  source_version: '1.1.0',
  update_available: behind,
  update_command: 'hermes update'
})

const run = (id = 'homelab') => $machineUpdateRuns.get()[id]
const saved = () => JSON.parse(localStorage.getItem(STORAGE_KEY) ?? '{}')
const pass = (ms: number) => vi.advanceTimersByTimeAsync(ms)

/** Start following `id` as if its machine had just accepted the update. */
function start(machine = HOMELAB, actionId: null | string = 'a1') {
  const runId = beginMachineUpdate(machine)
  followMachineUpdate(runId, { actionId })

  return runId
}

// jsdom has no Web Locks: one name, one holder, the rest queue.
let held: Map<string, Promise<unknown>>

function installLocks() {
  held = new Map()

  Object.defineProperty(navigator, 'locks', {
    configurable: true,
    value: {
      request: (name: string, _options: unknown, work: () => Promise<unknown>) => {
        const mine = (held.get(name) ?? Promise.resolve()).then(work)
        held.set(
          name,
          mine.catch(() => undefined)
        )

        return mine
      }
    }
  })
}

beforeEach(() => {
  vi.useFakeTimers({ now: NOW })
  localStorage.clear()
  installLocks()
  getActionStatus.mockReset().mockResolvedValue(status())
  getUpdateReceipt.mockReset().mockRejectedValue(new Error('404: no receipt'))
  checkHermesUpdate.mockReset().mockResolvedValue(version(false))
  $machineVersions.set({})
  saveMachines(HOMELAB, STUDIO)
})

afterEach(() => {
  stopMachineUpdateFollowing()
  $connectionsRegistry.set(null)
  Reflect.deleteProperty(navigator, 'locks')
  vi.useRealTimers()
})

it('follows a run to done and refreshes the version', async () => {
  start()
  await pass(100)
  expect(run()).toMatchObject({ actionId: 'a1', phase: 'updating' })

  getActionStatus.mockResolvedValue(finished())
  await pass(2_100)
  expect(run()?.phase).toBe('done')

  await pass(2_100)
  expect(checkHermesUpdate.mock.calls[0]![1]).toMatchObject({ connectionId: 'homelab' })
  expect($machineVersions.get().homelab).toMatchObject({ current: '1.1.0', state: 'known' })
})

it('shows the step this run is on', async () => {
  getUpdateReceipt.mockResolvedValue({ receipt: { action_id: 'a1', stages: [{ name: 'deps', outcome: 'success' }] } })
  start()
  await pass(100)

  expect(run()?.step).toBe(4)
})

it('keeps asking for the version while the machine comes back', async () => {
  getActionStatus.mockResolvedValue(finished())
  checkHermesUpdate.mockRejectedValue(new Error('ECONNREFUSED'))
  start()
  await pass(10_000)
  expect($machineVersions.get().homelab?.state).toBe('unknown')

  checkHermesUpdate.mockResolvedValue(version(false))
  await pass(20_000)
  expect($machineVersions.get().homelab?.state).toBe('known')
})

it('never has two polls out for one machine', async () => {
  getActionStatus.mockReturnValue(new Promise(() => undefined))
  start()
  await pass(10_000)

  expect(getActionStatus).toHaveBeenCalledTimes(1)
})

it('gives up on a hung poll after 20 s and counts it as silence', async () => {
  start()
  await pass(100)
  getActionStatus.mockReturnValue(new Promise(() => undefined))
  await pass(23_000)

  expect(run()?.phase).toBe('updating')
  expect(run()?.silentMs).toBeGreaterThanOrEqual(20_000)
})

it('keeps two machines apart', async () => {
  getActionStatus.mockImplementation((_name, _lines, _profile, owner) =>
    Promise.resolve(owner.connectionId === 'studio' ? finished({ action_id: 's1' }) : status())
  )
  start()
  start(STUDIO, 's1')
  await pass(100)

  expect(run()?.phase).toBe('updating')
  expect(run('studio')?.phase).toBe('done')
})

/** What the last launch left behind: a run saved, nothing following it. */
async function relaunch(change: object = {}) {
  start()
  await pass(100)
  stopMachineUpdateFollowing()
  localStorage.setItem(STORAGE_KEY, JSON.stringify({ homelab: { ...saved().homelab, ...change } }))
  installLocks()
  getActionStatus.mockClear()
  startMachineUpdateFollowing()
}

it('resumes a saved run after a relaunch', async () => {
  await relaunch()
  await pass(100)

  expect(getActionStatus).toHaveBeenCalledTimes(1)
  expect(getActionStatus.mock.calls[0]).toEqual([
    'hermes-update',
    200,
    undefined,
    { connectionId: 'homelab', profile: null },
    'a1'
  ])
  expect(run()?.phase).toBe('updating')
})

it('asks once before any limit after hours away', async () => {
  getActionStatus.mockResolvedValue(status())
  await relaunch({ observedMs: 3_590_000 })
  await pass(50)
  vi.setSystemTime(NOW + 8 * 3_600_000)
  await pass(2_100)
  expect(run()?.phase).toBe('updating')

  getActionStatus.mockResolvedValue(finished())
  await pass(2_100)
  expect(run()?.phase).toBe('done')
})

it('ignores an answer meant for the run before a retry', async () => {
  let answer: (value: unknown) => void = () => undefined
  getActionStatus.mockReturnValueOnce(new Promise(resolve => (answer = resolve)))
  const first = start()
  await pass(100)
  failMachineUpdate(first, 'refused', 'busy')

  const second = beginMachineUpdate(HOMELAB)
  answer(finished())
  await pass(100)

  expect(run()).toMatchObject({ phase: 'starting', runId: second })
})

it('drops the run when the row leads elsewhere', async () => {
  start()
  await pass(100)
  getActionStatus.mockClear()
  saveMachines(row('homelab', { url: 'https://elsewhere.example' }))
  await pass(10_000)

  expect(run()).toBeUndefined()
  expect(saved()).toEqual({})
  expect(getActionStatus).not.toHaveBeenCalled()
})

it('drops the run when the machine is removed', async () => {
  start()
  await pass(100)
  saveMachines(STUDIO)

  expect(run()).toBeUndefined()
})

it('leaves polling to the window holding the lock and shows what it saved', async () => {
  let release: (value?: unknown) => void = () => undefined
  held.set('hermes:machine-update:homelab', new Promise(resolve => (release = resolve)))
  start()
  await pass(10_000)
  expect(getActionStatus).not.toHaveBeenCalled()

  // The other window writes what it saw.
  localStorage.setItem(STORAGE_KEY, JSON.stringify({ homelab: { ...saved().homelab, phase: 'updating', step: 3 } }))
  window.dispatchEvent(new StorageEvent('storage', { key: STORAGE_KEY }))
  expect(run()).toMatchObject({ phase: 'updating', step: 3 })

  // It closed: this one takes over.
  release()
  await pass(100)
  expect(getActionStatus).toHaveBeenCalledTimes(1)
})

it('keeps its own count while another window saves another machine', async () => {
  start()
  await pass(100)
  getActionStatus.mockRejectedValue(new Error('ECONNRESET'))
  await pass(50_000)
  const silent = run()!.silentMs
  expect(silent).toBeGreaterThan(20_000)

  localStorage.setItem(STORAGE_KEY, JSON.stringify({ ...saved(), studio: { ...run(), connectionId: 'studio' } }))
  window.dispatchEvent(new StorageEvent('storage', { key: STORAGE_KEY }))

  expect(run()?.silentMs).toBe(silent)
})

it('stops polling when the session is rejected', async () => {
  getActionStatus.mockRejectedValue(new Error('401: {"detail":"Unauthorized"}'))
  start()
  await pass(60_000)

  expect(run()?.phase).toBe('sign-in')
  expect(getActionStatus).toHaveBeenCalledTimes(1)
})

it('adopts a running update when the start got no answer', async () => {
  getActionStatus.mockResolvedValue(status({ action_id: 'a9' }))
  const runId = beginMachineUpdate(HOMELAB)
  await adoptMachineUpdate(runId, 'Timed out connecting to Hermes backend after 15000ms')
  await pass(100)

  expect(run()).toMatchObject({ actionId: 'a9', phase: 'updating' })
})

it('says not confirmed when a start got no answer and nothing is running', async () => {
  getActionStatus.mockResolvedValue(status({ running: false }))
  const runId = beginMachineUpdate(HOMELAB)
  await adoptMachineUpdate(runId, 'Timed out connecting to Hermes backend after 15000ms')

  expect(run()?.phase).toBe('unknown')
})

it('fails at once when the start was never sent', async () => {
  const runId = beginMachineUpdate(HOMELAB)
  await adoptMachineUpdate(runId, 'connect ECONNREFUSED 10.0.0.4:9119')

  expect(run()).toMatchObject({ phase: 'failed', reason: 'not-sent' })
  expect(getActionStatus).not.toHaveBeenCalled()
})

it('picks up a start this app quit in the middle of', async () => {
  beginMachineUpdate(HOMELAB)
  stopMachineUpdateFollowing()
  installLocks()
  getActionStatus.mockResolvedValue(status({ action_id: 'a9' }))
  startMachineUpdateFollowing()
  await pass(100)

  expect(run()).toMatchObject({ actionId: 'a9', phase: 'updating' })
})

it('saves no address, credential or machine message', async () => {
  const secret = row('homelab', { url: 'https://u:p4ss@h.example?k=s3cret' })
  saveMachines(secret)
  getActionStatus.mockResolvedValue(finished({ outcome: 'failed' }))
  getUpdateReceipt.mockResolvedValue({ receipt: { action_id: 'a1', stop_reason: 'not enough disk space\nmore' } })
  const runId = start(secret)
  await pass(100)

  expect(run()?.phase).toBe('failed')
  expect($machineUpdateMessages.get()[runId]).toBe('not enough disk space')

  const text = localStorage.getItem(STORAGE_KEY)!

  for (const secretText of ['h.example', 'u:p4ss', 's3cret', 'disk space']) {
    expect(text).not.toContain(secretText)
  }
})

it('redacts a credential in the machine’s message', () => {
  const runId = beginMachineUpdate(HOMELAB)
  failMachineUpdate(runId, 'refused', 'cannot reach https://bob:hunter2@git.example/repo')

  expect($machineUpdateMessages.get()[runId]).not.toContain('hunter2')
})

it('names the step an update left to the user', async () => {
  getActionStatus.mockResolvedValue(
    finished({ followups: [{ reason: 'restart the gateway', step: 'gateway' }], outcome: 'partial' })
  )
  const runId = start()
  await pass(100)

  expect(run()).toMatchObject({ owed: true, phase: 'done' })
  expect($machineUpdateMessages.get()[runId]).toBe('restart the gateway')
})

it('forgets an update that never started once the machine is current', async () => {
  const runId = beginMachineUpdate(HOMELAB)
  failMachineUpdate(runId, 'refused', 'busy')
  const known = { checked: true, cloud: false, current: '1', state: 'known', target: null, updatable: true } as const

  $machineVersions.setKey('homelab', { ...known, behind: true })
  expect(run()?.phase).toBe('failed')
  $machineVersions.setKey('homelab', { ...known, behind: false })
  expect(run()).toBeUndefined()
})

it('keeps a failure the machine reported, though its new code already reads as current', async () => {
  getActionStatus.mockResolvedValue(finished({ outcome: 'failed' }))
  start()
  await pass(100)
  expect(run()?.phase).toBe('failed')

  $machineVersions.setKey('homelab', {
    behind: false,
    checked: true,
    cloud: false,
    current: '1',
    state: 'known',
    target: null,
    updatable: true
  })
  expect(run()?.phase).toBe('failed')
})

it('checks the same run again when asked', async () => {
  getActionStatus.mockRejectedValue(new Error('403: forbidden'))
  const runId = start()
  await pass(100)
  getActionStatus.mockResolvedValue(status())
  checkMachineUpdateAgain('homelab')
  await pass(100)

  expect(run()).toMatchObject({ actionId: 'a1', phase: 'updating', runId, silentMs: 0 })
})

it('clears read results and keeps the ones that need the user', async () => {
  getActionStatus.mockResolvedValue(finished())
  start()
  failMachineUpdate(beginMachineUpdate(STUDIO), 'refused', 'busy')
  await pass(100)
  clearSettledMachineUpdates()

  expect(run()).toBeUndefined()
  expect(run('studio')?.phase).toBe('failed')
})

it('starts clean from a damaged saved record', () => {
  localStorage.setItem(STORAGE_KEY, JSON.stringify({ homelab: { phase: 'exploded' }, studio: 7 }))
  startMachineUpdateFollowing()

  expect($machineUpdateRuns.get()).toEqual({})
})

it.each(['502', '503', '504', '524'])('asks the machine when a proxy answered the start with %s', async code => {
  getActionStatus.mockResolvedValue(status({ action_id: 'a9' }))
  const runId = beginMachineUpdate(HOMELAB)
  await adoptMachineUpdate(runId, `Error: ${code}: <html>Gateway</html>`)
  await pass(100)

  expect(run()).toMatchObject({ actionId: 'a9', phase: 'updating' })
})

describe('checking an unconfirmed update again', () => {
  const idle = () => status({ exit_code: null, pid: null, running: false })

  async function unanswered() {
    getActionStatus.mockResolvedValue(idle())
    await adoptMachineUpdate(beginMachineUpdate(HOMELAB), 'Timed out connecting to Hermes backend after 15000ms')
    expect(run()?.phase).toBe('unknown')
  }

  it('gives the row back when the machine is idle, with its version asked again', async () => {
    checkHermesUpdate.mockResolvedValue(version(true))
    await unanswered()
    checkMachineUpdateAgain('homelab')
    await pass(100)

    expect(run()).toBeUndefined()
    expect($machineVersions.get().homelab).toMatchObject({ behind: true, state: 'known' })
  })

  it('stays unconfirmed while the machine cannot be reached', async () => {
    await unanswered()
    getActionStatus.mockRejectedValue(new Error('ETIMEDOUT'))
    checkMachineUpdateAgain('homelab')
    await pass(100)

    expect(run()?.phase).toBe('unknown')
  })

  it('gives the row back when an update the machine accepted left no trace', async () => {
    checkHermesUpdate.mockResolvedValue(version(true))
    getActionStatus.mockRejectedValue(new Error('ETIMEDOUT'))
    start()
    await pass(17 * 60_000)
    expect(run()?.phase).toBe('unknown')

    getActionStatus.mockResolvedValue(idle())
    checkMachineUpdateAgain('homelab')
    await pass(100)
    expect(run()).toBeUndefined()
  })

  it('gives the row back when the machine lost power in the middle', async () => {
    checkHermesUpdate.mockResolvedValue(version(true))
    getActionStatus.mockResolvedValue({ ...idle(), receipt: receipt({ finished_at: null, outcome: 'running' }) })
    start()
    await pass(11 * 60_000)
    expect(run()?.phase).toBe('unknown')

    checkMachineUpdateAgain('homelab')
    await pass(100)
    expect(run()).toBeUndefined()
  })
})

describe('a finished update and a later one', () => {
  const known = { checked: true, cloud: false, current: '1', state: 'known', target: null, updatable: true } as const

  it('makes way for a newer update', async () => {
    getActionStatus.mockResolvedValue(finished())
    start()
    await pass(3_000)
    expect(run()?.phase).toBe('done')

    $machineVersions.setKey('homelab', { ...known, behind: true })
    expect(run()).toBeUndefined()
  })

  it('makes way after a relaunch too', async () => {
    await relaunch({ phase: 'done' })
    $machineVersions.setKey('homelab', { ...known, behind: true })

    expect(run()).toBeUndefined()
  })

  it('is not undone by a machine that has not noticed its new version yet', async () => {
    checkHermesUpdate.mockResolvedValue(version(true))
    getActionStatus.mockResolvedValue(finished())
    start()
    await pass(3_000)

    expect($machineVersions.get().homelab).toMatchObject({ behind: true })
    expect(run()?.phase).toBe('done')
  })
})

it('does not ask an older Hermes to check for updates at every look', async () => {
  checkHermesUpdate.mockResolvedValue(version(true))
  getActionStatus.mockResolvedValue(status({ running: false }))
  start(HOMELAB, null)
  await pass(60_000)

  expect(checkHermesUpdate.mock.calls.length).toBeLessThanOrEqual(3)
})
