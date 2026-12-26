// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $pluginRecords } from '@/contrib/plugins-store'
import { discoverRuntimePlugins } from '@/contrib/runtime-loader'
import { loadAgentPlugins } from '@/store/agent-plugins'
import { $notifications } from '@/store/notifications'
import { $activeGatewayProfile } from '@/store/profile'
import { $connection } from '@/store/session'

vi.mock('@/contrib/runtime-loader', () => ({ discoverRuntimePlugins: vi.fn().mockResolvedValue(undefined) }))

const SHA = 'a'.repeat(40)

const row = (name: string, sha = SHA) => ({
  has_desktop_half: true,
  installed_sha: sha,
  installed_source: `https://example.com/${name}.git`,
  key: name,
  name
})

const list = (...plugins: object[]) => vi.fn().mockResolvedValue({ plugins }) as never
const follow = vi.fn()

beforeEach(() => {
  vi.stubGlobal('hermesDesktop', { followDesktopHalf: follow })
  follow.mockReset().mockResolvedValue({ status: 'updated' })
  $connection.set({ connectionId: 'spark', mode: 'remote' } as never)
  $pluginRecords.set({ board: { id: 'board', kind: 'disk', name: 'Board', packageName: 'board', status: 'loaded' } })
})

afterEach(() => {
  vi.unstubAllGlobals()
  vi.clearAllMocks()
  $connection.set(null)
  $activeGatewayProfile.set('default')
  $pluginRecords.set({})
  $notifications.set([])
})

describe('followDesktopHalves', () => {
  it('moves the pages this app has to what the other machine reports, then reloads them', async () => {
    await loadAgentPlugins(list(row('board'), row('not-in-this-app')), null)
    await vi.waitFor(() => expect(discoverRuntimePlugins).toHaveBeenCalledOnce())

    expect(follow).toHaveBeenCalledExactlyOnceWith({
      follower: JSON.stringify(['spark', 'default']),
      package: 'board',
      sha: SHA,
      source: 'https://example.com/board.git'
    })
  })

  it('names a page that could not be moved, once', async () => {
    follow.mockResolvedValue({ status: 'failed', error: 'no access' })
    await loadAgentPlugins(list(row('board', 'b'.repeat(40))), null)
    await vi.waitFor(() => expect($notifications.get()).toHaveLength(1))
    expect($notifications.get()[0].message).toContain('board')
    expect($notifications.get()[0].message).toContain('no access')

    $notifications.set([])
    await loadAgentPlugins(list(row('board', 'b'.repeat(40))), null)
    await vi.waitFor(() => expect(follow).toHaveBeenCalledTimes(2))
    expect($notifications.get()).toEqual([])
    expect(discoverRuntimePlugins).not.toHaveBeenCalled()
  })

  it('stays out of the way when Hermes runs on this computer', async () => {
    $connection.set({ connectionId: 'local', mode: 'local' } as never)
    await loadAgentPlugins(list(row('board')), null)
    await loadAgentPlugins(Object.assign(list(row('board')), { ownerKey: JSON.stringify(['local', 'default']) }), null)
    expect(follow).not.toHaveBeenCalled()
  })

  it('never takes one agent for another when both answer on one connection', async () => {
    const work = 'c'.repeat(40)
    $activeGatewayProfile.set('work')

    // As the gateway: a request that names nobody is answered for its own agent, `default`.
    const request = vi.fn(async (_method: string, params?: Record<string, unknown>) => ({
      plugins: [row('board', params?.profile === 'work' ? work : SHA)]
    }))

    await loadAgentPlugins(request as never, null)
    await vi.waitFor(() => expect(follow).toHaveBeenCalled())
    expect(follow.mock.calls).toEqual([
      [expect.objectContaining({ follower: JSON.stringify(['spark', 'work']), sha: work })]
    ])
  })

  it('credits a list to the machine it was asked of, not the one the window moved to', async () => {
    const request = vi.fn(async () => {
      $connection.set({ connectionId: 'laptop', mode: 'remote' } as never)

      return { plugins: [row('board')] }
    })

    await loadAgentPlugins(request as never, 'default')
    await vi.waitFor(() => expect(follow).toHaveBeenCalled())
    expect(follow.mock.calls[0][0].follower).toBe(JSON.stringify(['spark', 'default']))
  })
})
