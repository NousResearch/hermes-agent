// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $pluginDecisions, $pluginRecords, publishPlugin } from '@/contrib/plugins-store'
import { discoverRuntimePlugins } from '@/contrib/runtime-loader'
import { loadAgentPlugins } from '@/store/agent-plugins'
import { checkDesktopHalves } from '@/store/follow-desktop-halves'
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
  window.localStorage.clear()
  $connection.set(null)
  $activeGatewayProfile.set('default')
  $pluginDecisions.set({})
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

describe('syncEnabledDesktopHalves', () => {
  const publishPackageHalf = (
    id: string,
    packageName: string,
    { pluginDefaultEnabled = true }: { pluginDefaultEnabled?: boolean } = {}
  ) => {
    const activate = vi.fn(() => {
      publishPlugin({
        id,
        kind: 'disk',
        name: id,
        packageName,
        pluginDefaultEnabled,
        status: 'loaded'
      })
    })
    publishPlugin(
      {
        id,
        kind: 'disk',
        name: id,
        packageName,
        pluginDefaultEnabled,
        status: 'disabled'
      },
      { activate, deactivate: vi.fn() }
    )

    return activate
  }

  it('activates an undecided desktop half on connect when its agent half is already enabled (Webapp / CLI parity)', async () => {
    vi.stubGlobal('hermesDesktop', {})
    $connection.set({ connectionId: 'local', mode: 'local' } as never)
    const activateGenui = publishPackageHalf('hermes-genui', 'hermes-genui')
    const activateInert = publishPackageHalf('inert-board', 'inert-board')

    const request = list(
      { ...row('hermes-genui'), status: 'enabled' },
      { ...row('inert-board'), status: 'not enabled' }
    )

    await checkDesktopHalves(request)

    expect(activateGenui).toHaveBeenCalledTimes(1)
    expect($pluginRecords.get()['hermes-genui']?.status).toBe('loaded')
    expect($pluginDecisions.get()['hermes-genui']).toBe(true)
    expect(activateInert).not.toHaveBeenCalled()
    expect($pluginRecords.get()['inert-board']?.status).toBe('disabled')
  })

  it('leaves author-opt-in desktop halves (plugin.defaultEnabled === false) and explicit user opt-outs disabled', async () => {
    vi.stubGlobal('hermesDesktop', {})
    $connection.set({ connectionId: 'local', mode: 'local' } as never)
    const activateOptIn = publishPackageHalf('memory-wiki', 'memory-wiki', { pluginDefaultEnabled: false })
    const activateOptedOut = publishPackageHalf('hermes-genui', 'hermes-genui')
    $pluginDecisions.set({ 'hermes-genui': false })

    const request = list({ ...row('memory-wiki'), status: 'enabled' }, { ...row('hermes-genui'), status: 'enabled' })

    await checkDesktopHalves(request)
    await loadAgentPlugins(request, null)

    expect(request).toHaveBeenCalledTimes(1)
    expect(activateOptIn).not.toHaveBeenCalled()
    expect(activateOptedOut).not.toHaveBeenCalled()
    expect($pluginRecords.get()['memory-wiki']?.status).toBe('disabled')
    expect($pluginRecords.get()['hermes-genui']?.status).toBe('disabled')
  })

  it('does not activate app-wide desktop halves when inspecting a non-active profile in Settings', async () => {
    vi.stubGlobal('hermesDesktop', {})
    $connection.set({ connectionId: 'local', mode: 'local' } as never)
    $activeGatewayProfile.set('default')
    const activateGenui = publishPackageHalf('hermes-genui', 'hermes-genui')

    const otherProfileRequest = Object.assign(list({ ...row('hermes-genui'), status: 'enabled' }), {
      ownerKey: JSON.stringify(['local', 'other-bot'])
    })

    await loadAgentPlugins(otherProfileRequest, 'other-bot')
    expect(activateGenui).not.toHaveBeenCalled()
    expect($pluginRecords.get()['hermes-genui']?.status).toBe('disabled')

    const activeProfileRequest = Object.assign(list({ ...row('hermes-genui'), status: 'enabled' }), {
      ownerKey: JSON.stringify(['local', 'default'])
    })

    await loadAgentPlugins(activeProfileRequest, 'default')
    await vi.waitFor(() => expect(activateGenui).toHaveBeenCalledTimes(1))
    expect($pluginRecords.get()['hermes-genui']?.status).toBe('loaded')
  })
})
