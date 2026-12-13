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
// date, `dark` refuses, and `hung` never answers at all.
vi.mock('@/api/system', () => ({
  checkHermesUpdate: (_force: boolean, owner: { connectionId: string }) =>
    owner.connectionId === 'hung'
      ? new Promise(() => undefined)
      : owner.connectionId === 'dark'
      ? Promise.reject(new Error('ECONNREFUSED'))
      : Promise.resolve({
          behind: owner.connectionId === 'behind' ? 2 : 0,
          can_apply: true,
          current_version: '1.0.2',
          install_method: 'git',
          update_available: owner.connectionId === 'behind'
        })
}))

const { applyEverythingUpdate } = await import('@/store/updates')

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
    connections: ['local', 'behind', 'current', 'dark'].map(id => ({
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
