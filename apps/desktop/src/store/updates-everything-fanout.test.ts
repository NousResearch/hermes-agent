// @vitest-environment jsdom
import { atom } from 'nanostores'
import { afterEach, expect, it, vi } from 'vitest'

const $registry = atom<unknown>(null)

vi.mock('@/store/connections', () => ({
  $connectionsRegistry: $registry,
  refreshConnectionsRegistry: () => Promise.resolve($registry.get())
}))

const notifySpy = vi.fn()

vi.mock('@/store/notifications', () => ({
  $notifications: { get: () => [] },
  dismissNotification: vi.fn(),
  notify: (...args: unknown[]) => notifySpy(...args)
}))

// Each machine answers its own version check: `behind` has an update waiting, `current` is up to
// date, `dark` refuses, `container` runs in one, and `hung` never answers at all.
// `raced` answers the user's check only when the test releases it; a background check of it fails.
let releaseRaced: () => void = () => undefined
const racedAsked = vi.fn()

vi.mock('@/api/system', () => ({
  checkHermesUpdate: (_force: boolean, owner: { connectionId: string }, contact: { passive?: boolean } = {}) =>
    owner.connectionId === 'raced'
      ? contact.passive
        ? Promise.reject(new Error('ECONNREFUSED'))
        : new Promise(resolve => {
            racedAsked()
            releaseRaced = () =>
              resolve({
                behind: 2,
                can_apply: true,
                current_version: '1.0.2',
                install_method: 'git',
                update_available: true
              })
          })
      : owner.connectionId === 'hung'
        ? new Promise(() => undefined)
        : owner.connectionId === 'dark'
          ? Promise.reject(new Error('ECONNREFUSED'))
          : owner.connectionId === 'container'
            ? Promise.resolve({
                behind: null,
                can_apply: false,
                current_version: '1.0.2',
                install_method: 'managed-runtime',
                message: 'Hermes updates are managed outside this dashboard in containerized environments.',
                update_available: false
              })
            : Promise.resolve({
                behind: ['behind', 'mini'].includes(owner.connectionId) ? 2 : 0,
                can_apply: true,
                current_version: '1.0.2',
                install_method: 'git',
                update_available: ['behind', 'mini'].includes(owner.connectionId)
              })
}))

const { applyEverythingUpdate } = await import('@/store/updates')
const { refreshMachineVersion, updateAllPlan } = await import('@/store/machine-versions')
const { notifyNothingToUpdate } = await import('@/app/settings/machine-version')
const { machineVersionCopy } = await import('@/app/settings/machine-version-copy')

function desktopWith(updateAll: ReturnType<typeof vi.fn>, ids: string[]): void {
  Object.defineProperty(window, 'hermesDesktop', {
    configurable: true,
    value: {
      connections: { updateAll },
      updates: { apply: vi.fn(), check: vi.fn().mockResolvedValue({ behind: 0, supported: true }) }
    },
    writable: true
  })
  $registry.set({
    connections: ids.map(id => ({ id, kind: id === 'local' ? 'local' : 'remote', label: id })),
    primary: 'local',
    version: 2
  })
}

afterEach(() => {
  Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: undefined, writable: true })
})

it('update everything updates only the machines that are behind: up to date skipped, unchecked left as is', async () => {
  const updateAll = vi.fn().mockResolvedValue({ ok: true, results: [] })

  Object.defineProperty(window, 'hermesDesktop', {
    configurable: true,
    value: {
      connections: { updateAll },
      updates: { apply: vi.fn(), check: vi.fn().mockResolvedValue({ behind: 0, supported: true }) }
    },
    writable: true
  })
  $registry.set({
    connections: ['local', 'behind', 'current', 'dark', 'container'].map(id => ({
      id,
      kind: id === 'local' ? 'local' : 'remote',
      label: id
    })),
    primary: 'local',
    version: 2
  })

  await applyEverythingUpdate()

  expect(updateAll).toHaveBeenCalledTimes(1)
  const options = updateAll.mock.calls[0]?.[0] as { onlyTargets?: { id: string }[] }
  expect(options.onlyTargets?.map(target => target.id)).toEqual(['behind'])
  expect(notifySpy).toHaveBeenCalledWith(
    expect.objectContaining({ message: 'Couldn’t check, so it is left as is', title: 'dark' })
  )
  expect(notifySpy).toHaveBeenCalledWith({
    message: 'Runs in a container, such as Docker: pull a newer image and recreate it',
    title: 'container'
  })
}, 15_000)

it("acts on the user's own check even when a newer background check of that machine failed meanwhile", async () => {
  const updateAll = vi.fn().mockResolvedValue({ ok: true, results: [] })

  desktopWith(updateAll, ['local', 'raced'])
  const done = applyEverythingUpdate()

  await vi.waitFor(() => expect(racedAsked).toHaveBeenCalled(), { timeout: 10_000 })
  // The machine's socket opens mid-check: a background probe of it starts and fails.
  await refreshMachineVersion({ id: 'raced', kind: 'remote', label: 'raced' } as never)
  releaseRaced()
  await done

  expect((updateAll.mock.calls[0]?.[0] as { onlyTargets?: { id: string }[] })?.onlyTargets).toEqual([
    expect.objectContaining({ id: 'raced' })
  ])
}, 20_000)

it('names an SSH machine that is behind but refused, and never calls the fleet up to date', async () => {
  const updateAll = vi.fn()
  const blocker = { message: 'Skipped: this connection uses the remote gateway.', reason: 'remote-gateway-attached' }
  const mini = { id: 'mini', kind: 'ssh', label: 'Mac mini' } as never
  const copy = machineVersionCopy('en')

  const refused = expect.objectContaining({
    detail: blocker.message,
    message: expect.stringContaining(copy.updateOnRemote),
    title: 'Mac mini'
  })

  desktopWith(updateAll, ['local'])
  window.hermesDesktop!.connections!.updateBlockers = async () => ({ mini: blocker })
  $registry.set({ connections: [{ id: 'local', kind: 'local', label: 'local' }, mini], primary: 'local', version: 2 })

  // Settings' Update all.
  notifySpy.mockClear()
  notifyNothingToUpdate(updateAllPlan([mini], { mini: await refreshMachineVersion(mini) }), copy, 'Update all')
  expect(notifySpy.mock.calls).toEqual([[refused]])

  // The updates window's "update everything".
  notifySpy.mockClear()
  await applyEverythingUpdate()
  expect(notifySpy).toHaveBeenCalledWith(refused)
  expect(updateAll).not.toHaveBeenCalled()
}, 15_000)

it('a machine that never answers does not hold up the update of one that is behind', async () => {
  const updateAll = vi.fn().mockResolvedValue({ ok: true, results: [] })

  desktopWith(updateAll, ['local', 'hung', 'behind'])
  void applyEverythingUpdate()

  await vi.waitFor(() => expect(updateAll).toHaveBeenCalledTimes(1), { timeout: 5_000 })
  expect((updateAll.mock.calls[0][0] as { onlyTargets: { id: string }[] }).onlyTargets).toEqual([
    expect.objectContaining({ id: 'behind' })
  ])
})
