// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type { DesktopConnectionUpdateResult, DesktopRegistryConnection } from '@/global'

const getActionStatus = vi.fn<() => Promise<unknown>>()

vi.mock('@/api/system', () => ({
  checkHermesUpdate: () => Promise.reject(new Error('offline')),
  getActionStatus,
  getUpdateReceipt: () => Promise.reject(new Error('404: none'))
}))

const { $connectionsRegistry } = await import('@/store/connection-registry-state')

const { $machineUpdateMessages, $machineUpdateRuns, stopMachineUpdateFollowing } =
  await import('./machine-update-progress')

const { startMachineUpdates } = await import('./machine-update-start')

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
const PI = row('pi', { host: 'pi.lan', kind: 'ssh', url: undefined })
const LOCAL = row('local', { kind: 'local', url: undefined })

type Options = { excludeIds?: string[]; onlyTargets?: { id: string; target: string }[] }
type Answer = Partial<DesktopConnectionUpdateResult> | Promise<Partial<DesktopConnectionUpdateResult>>

const RUNNING = { exit_code: null, lines: [], name: 'hermes-update', pid: 1, running: true }

/** The desktop bridge: `answers` by machine id, everything else accepted with an action id. */
function bridge(answers: Record<string, Answer> = {}) {
  return vi.fn(async (options?: Options) => ({
    ok: true,
    results: await Promise.all(
      (options?.onlyTargets ?? []).map(async ({ id }): Promise<DesktopConnectionUpdateResult> => ({
        actionId: `${id}-1`,
        connectionId: id,
        kind: 'remote',
        label: id,
        ok: true,
        ...(await answers[id])
      }))
    )
  }))
}

const asked = (updateAll: ReturnType<typeof bridge>) =>
  updateAll.mock.calls.map(([options]) => options?.onlyTargets?.map(({ id }) => id).join('+'))

const run = (id = 'homelab') => $machineUpdateRuns.get()[id]

beforeEach(() => {
  localStorage.clear()
  getActionStatus.mockReset().mockResolvedValue(RUNNING)
  $connectionsRegistry.set({ connections: [LOCAL, HOMELAB, STUDIO, PI] } as never)
})

afterEach(() => {
  stopMachineUpdateFollowing()
  $connectionsRegistry.set(null)
})

it('shows a URL row as starting before its machine answers', () => {
  void startMachineUpdates([HOMELAB], bridge({ homelab: new Promise(() => undefined) }))

  expect(run()?.phase).toBe('starting')
})

it('starts URL and SSH machines together, and this device after both', async () => {
  let finishSsh: (value: object) => void = () => undefined
  const updateAll = bridge({ pi: new Promise(resolve => (finishSsh = resolve)) })
  const started = startMachineUpdates([LOCAL, HOMELAB, PI], updateAll)

  await vi.waitFor(() => expect(run()?.actionId).toBe('homelab-1'))
  expect(asked(updateAll).sort()).toEqual(['homelab', 'pi'])

  finishSsh({})
  await started
  expect(asked(updateAll).at(-1)).toBe('local')
})

it('one dead machine fails on its own row while the others carry on', async () => {
  await startMachineUpdates([HOMELAB, STUDIO], bridge({ homelab: { error: 'connect ECONNREFUSED', ok: false } }))

  expect(run()).toMatchObject({ phase: 'failed', reason: 'not-sent' })
  expect(run('studio')).toMatchObject({ accepted: true, actionId: 'studio-1' })
})

it('a refusal keeps the machine’s own words', async () => {
  const refusal = { detail: 'Managed by Docker', ok: false, reason: 'docker', skipped: true }
  await startMachineUpdates([HOMELAB], bridge({ homelab: refusal }))

  expect(run()).toMatchObject({ phase: 'failed', reason: 'refused' })
  expect($machineUpdateMessages.get()[run()!.runId]).toBe('Managed by Docker')
})

it('leaves only what no row will show to be announced', async () => {
  const announced = await startMachineUpdates(
    [LOCAL, HOMELAB, STUDIO, PI],
    bridge({ studio: { ok: false, reason: 'target-changed', skipped: true } })
  )

  expect(announced.map(result => result.connectionId).sort()).toEqual(['local', 'pi', 'studio'])
  // The confirmed machine is not the one behind that name any more, so nothing of it is shown.
  expect(run('studio')).toBeUndefined()
})

it('starts nothing twice while an update is under way', async () => {
  const updateAll = bridge()
  await startMachineUpdates([HOMELAB], updateAll)
  await startMachineUpdates([HOMELAB], updateAll)

  expect(updateAll).toHaveBeenCalledTimes(1)
})

it('a call that breaks fails that machine, not the caller', async () => {
  const updateAll = vi.fn(() => Promise.reject(new Error('connect ECONNREFUSED')))

  await expect(startMachineUpdates([HOMELAB], updateAll)).resolves.toEqual([])
  expect(run()?.phase).toBe('failed')
})

it('passes on what the caller updates another way', async () => {
  const updateAll = bridge()
  await startMachineUpdates([HOMELAB], updateAll, { excludeIds: ['local'] })

  expect(updateAll.mock.calls[0]![0]?.excludeIds).toEqual(['local'])
})
