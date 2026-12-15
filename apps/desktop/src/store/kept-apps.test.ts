import { atom } from 'nanostores'
import { beforeEach, describe, expect, it, vi } from 'vitest'

const focus = atom<null | { connectionId: string; profile: string }>({ connectionId: 'local', profile: 'alice' })
const calls: { connectionId: null | string; method: string; params: Record<string, unknown>; profile: string }[] = []
const failFor = new Set<string>()

vi.mock('./focused-agent', () => ({ $focusedAgentOwner: focus }))
vi.mock('./gateway', () => ({
  requestGatewayForAgent: async (
    connectionId: null | string,
    profile: string,
    method: string,
    params: Record<string, unknown>
  ) => {
    calls.push({ connectionId, method, params, profile })

    if (failFor.has(profile)) {
      throw new Error(`${profile} is offline`)
    }

    return method === 'apps.list' ? { apps: [{ id: `${profile}-app`, title: profile }] } : { ok: true }
  }
}))

const { $keptApps, getKeptApp, loadKeptApps, saveKeptAppEntries } = await import('./kept-apps')

describe('kept apps follow the agent they were read for', () => {
  beforeEach(() => {
    calls.length = 0
    failFor.clear()
    focus.set({ connectionId: 'local', profile: 'alice' })
    $keptApps.set({ apps: [], error: null, loaded: false, owner: null })
  })

  it("never shows one agent's apps as another's when the new agent's list fails", async () => {
    await loadKeptApps()
    expect($keptApps.get().apps.map(app => app.id)).toEqual(['alice-app'])

    focus.set({ connectionId: 'local', profile: 'bob' })
    failFor.add('bob')
    await loadKeptApps()

    const state = $keptApps.get()
    expect(state.apps).toEqual([])
    expect(state.owner?.profile).toBe('bob')
    expect(state.error).toBeInstanceOf(Error)
  })

  it('opens and saves an app on the agent it was listed for, even after focus moved', async () => {
    await loadKeptApps()
    const owner = $keptApps.get().owner!

    focus.set({ connectionId: 'remote', profile: 'bob' })
    await getKeptApp(owner, 'alice-app')
    await saveKeptAppEntries(owner, 'alice-app', { books: '[]' })

    expect(calls.slice(1).map(call => [call.method, call.connectionId, call.profile])).toEqual([
      ['apps.get', 'local', 'alice'],
      ['apps.data.set', 'local', 'alice']
    ])
  })
})
