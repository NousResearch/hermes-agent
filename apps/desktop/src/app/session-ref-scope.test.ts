// @vitest-environment jsdom
import { beforeEach, describe, expect, it, vi } from 'vitest'

import type { DesktopConnectionsRegistry } from '@/global'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $sessions } from '@/store/session'
import { $sessionTiles } from '@/store/session-states'
import { makeSessionInfo } from '@/test/session-info'

import { sessionRefScope } from './session-ref-scope'

const api = vi.fn()

/** Which machines (`gw-b`) or agents (`gw-b/work`) answer that they have the chat; `offline` ones give no answer.
 *  Only `gw-b` has more agents than `default`: `work`, and `unused`, which never had a chat. */
function machinesHolding(holding: string[], offline: string[] = []) {
  api.mockImplementation(async ({ connectionId, path }: { connectionId: string; path: string }) => {
    const agent = /profile=(\w+)/.exec(path)?.[1]

    if (offline.includes(connectionId) || offline.includes(`${connectionId}/${agent}`)) {
      throw new Error('connect ECONNREFUSED')
    }

    if (path === '/api/profiles') {
      return { profiles: ['default', ...(connectionId === 'gw-b' ? ['work', 'unused'] : [])].map(name => ({ name })) }
    }

    if (agent === 'unused') {
      throw new Error(
        '503: {"detail":"Session store is not initialized. Start this profile\'s gateway to initialize it."}'
      )
    }

    if (agent === 'work' && connectionId !== 'gw-b') {
      throw new Error('404: {"detail":"Profile \'work\' does not exist."}')
    }

    if (!holding.includes(`${connectionId}/${agent}`) && !(agent === 'default' && holding.includes(connectionId))) {
      throw new Error('404: {"detail":"Session not found"}')
    }

    return makeSessionInfo({ id: 'target' })
  })
}

const listed = (connection_id: string, profile = 'default') => makeSessionInfo({ connection_id, id: 'target', profile })
const on = (connectionId: string, profile = 'default') => ({ connectionId, profile })
const target = async (...args: [Parameters<typeof sessionRefScope>[1], string?]) => {
  const scope = await sessionRefScope('target', ...args)

  return scope && scope.ownerRoute
}

describe('sessionRefScope', () => {
  beforeEach(() => {
    window.hermesDesktop = { api } as unknown as Window['hermesDesktop']
    api.mockReset()
    $sessionTiles.set([])
    $sessions.set([])
    $connectionsRegistry.set({
      connections: ['local', 'gw-a', 'gw-b'].map(id => ({ id, kind: id === 'local' ? 'local' : 'remote', label: id })),
      primary: 'local'
    } as DesktopConnectionsRegistry)
  })

  it('opens an unlisted chat on the machine of the chat the link stands in', async () => {
    machinesHolding(['gw-a', 'gw-b', 'gw-b/work'])

    expect(await target(on('gw-a'))).toEqual(on('gw-a'))
    expect(await target(on('gw-b'), 'work')).toEqual(on('gw-b', 'work'))
  })

  it("never opens another machine's chat of the same id", async () => {
    $sessions.set([listed('gw-b')])
    machinesHolding(['gw-a', 'gw-b'])
    expect(await target(on('gw-a'))).toEqual(on('gw-a'))

    // The machine the link was written on cannot answer: the listed copy may be another chat.
    $sessions.set([listed('gw-b')])
    machinesHolding(['gw-b'], ['gw-a'])
    expect(await target(on('gw-a'))).toBeNull()
  })

  it('opens the only machine that has the chat, and none when several do', async () => {
    machinesHolding(['gw-b'])
    expect(await target(on('gw-a'))).toEqual(on('gw-b'))
    expect(await target(null)).toEqual(on('gw-b'))

    $sessions.set([])
    machinesHolding(['gw-a', 'gw-b'])
    expect(await target(null)).toBeNull()

    // Listed from one machine only, but another one has the same id.
    $sessions.set([listed('gw-a')])
    expect(await target(null)).toBeNull()
  })

  it('is undecided while a machine that could have the chat does not answer', async () => {
    machinesHolding(['gw-b'], ['gw-a'])
    expect(await target(null)).toBeNull()

    $sessions.set([listed('gw-b')])
    expect(await target(null)).toBeNull()

    $sessions.set([])
    machinesHolding([], ['gw-a'])
    expect(await target(null, 'default')).toBeNull()

    machinesHolding([])
    expect(await target(null)).toBeNull()
  })

  it('asks a machine the app remembers the chat from like every other one', async () => {
    // Deleted on the remembered machine since: the one that has it now is the only answer.
    $sessions.set([listed('gw-a')])
    machinesHolding(['gw-b'])
    expect(await target(null)).toEqual(on('gw-b'))
    expect(await target(null, 'default')).toEqual(on('gw-b'))

    // Remembered, but it cannot say so now.
    machinesHolding(['gw-a'], ['gw-a'])
    expect(await target(null)).toBeNull()
  })

  it('asks every agent of every machine when the link names none', async () => {
    machinesHolding(['gw-b/work'])
    expect(await target(null)).toEqual(on('gw-b', 'work'))

    // Only one of the two copies is listed.
    $sessions.set([listed('gw-a')])
    machinesHolding(['gw-a', 'gw-b/work'])
    expect(await target(null)).toBeNull()

    // One agent of a machine gives no answer.
    machinesHolding(['gw-a'], ['gw-b/work'])
    expect(await target(null)).toBeNull()
  })

  it.each([
    "The remote Hermes profile 'work' does not exist. Select an existing remote profile.",
    'Error invoking remote method \'hermes:api\': Error: Profile "work" no longer exists.',
    "Profile 'work' does not exist: no directory at profiles/work"
  ])('takes a dial the app refuses for a missing agent as "not there": %s', async refusal => {
    const answer = (error: string) =>
      api.mockImplementation(async ({ connectionId }: { connectionId: string }) => {
        if (connectionId !== 'gw-b') {
          throw new Error(error)
        }

        return makeSessionInfo({ id: 'target' })
      })

    answer(refusal)
    expect(await target(null, 'work')).toEqual(on('gw-b', 'work'))

    // The same words about another agent say nothing about this one.
    answer(refusal.replaceAll('work', 'other'))
    expect(await target(null, 'work')).toBeNull()
  })

  it('counts what the app remembers only when a connected machine confirms it', async () => {
    const tab = (ownerRoute: object) =>
      $sessionTiles.set([{ dir: 'center', ownerRoute, storedSessionId: 'target', workspaceMode: 'sessions' }] as never)

    machinesHolding(['gw-b/work'])
    tab(on('removed'))
    expect(await target(null)).toEqual(on('gw-b', 'work'))

    // An alias in an open tab and the real name are one agent, and the tab stays the one that is fronted.
    const alias = { connectionId: 'gw-b', profile: 'ssh-alias', targetProfile: 'work' }
    tab(alias)
    expect(await target(null)).toEqual(alias)

    // Deleted on the source machine: its old entry does not open there.
    $sessionTiles.set([])
    $sessions.set([listed('gw-a')])
    expect(await target(on('gw-a'))).toEqual(on('gw-b', 'work'))
  })

  it('takes a machine without the named agent as one that does not have the chat', async () => {
    $sessions.set([listed('gw-b', 'work')])
    machinesHolding(['gw-b/work'])

    expect(await target(on('gw-a'), 'work')).toEqual(on('gw-b', 'work'))
    expect(await target(null, 'work')).toEqual(on('gw-b', 'work'))
  })

  it('leaves a single machine to the normal resolution', async () => {
    $connectionsRegistry.set({
      connections: [{ id: 'local', kind: 'local', label: 'local' }]
    } as DesktopConnectionsRegistry)

    expect(await sessionRefScope('target', on('local'))).toBeUndefined()
    expect(await sessionRefScope('target', null)).toBeUndefined()
    expect(api).not.toHaveBeenCalled()

    // The link was written on a machine that is no longer connected.
    machinesHolding(['local'], ['gw-a'])
    expect(await sessionRefScope('target', on('gw-a'))).toBeNull()
  })

  describe('on every kind of connection', () => {
    // The agents each machine really has. The host of the pinned connection lists more than the one it serves.
    const agents: Record<string, string[]> = {
      cloud: ['default', 'work'],
      local: ['default', 'work'],
      pinned: ['bot-a'],
      remote: ['default'],
      ssh: ['default', 'work', 'bot-a']
    }

    const machines = Object.keys(agents)
    const places = machines.flatMap(id => agents[id].map(agent => `${id}/${agent}`))

    const noAgent: Record<string, (agent: string) => string> = {
      cloud: agent => `404: {"detail":"Profile '${agent}' does not exist."}`,
      local: agent => `Profile '${agent}' does not exist: no directory at profiles/${agent}`,
      remote: agent => `404: {"detail":"Profile '${agent}' does not exist."}`,
      ssh: agent => `The remote Hermes profile '${agent}' does not exist. Select an existing remote profile.`
    }

    function serve(holding: string[], offline?: string) {
      api.mockImplementation(async ({ connectionId, path }: { connectionId: string; path: string }) => {
        if (connectionId === offline) {
          throw new Error('connect ECONNREFUSED')
        }

        if (path === '/api/profiles') {
          const names = connectionId === 'pinned' ? ['default', 'work', 'bot-a'] : agents[connectionId]

          return { profiles: names.map(name => ({ name })) }
        }

        const asked = /profile=([\w-]+)/.exec(path)?.[1] ?? 'default'
        const agent = connectionId === 'pinned' ? 'bot-a' : asked

        if (!agents[connectionId].includes(agent)) {
          throw new Error(noAgent[connectionId](agent))
        }

        if (!holding.includes(`${connectionId}/${agent}`)) {
          throw new Error('404: {"detail":"Session not found"}')
        }

        return makeSessionInfo({ id: 'target' })
      })
    }

    const holdings = [
      [],
      ...places.map(place => [place]),
      ...places.flatMap((one, index) => places.slice(index + 1).map(two => [one, two]))
    ]

    beforeEach(() => {
      $connectionsRegistry.set({
        connections: machines.map(id => ({
          id,
          kind: id === 'pinned' ? 'ssh' : id,
          label: id,
          ...(id === 'pinned' ? { remoteProfile: 'bot-a' } : {})
        })),
        primary: 'local'
      } as DesktopConnectionsRegistry)
    })

    it.each([undefined, 'default', 'work', 'bot-a'])('opens the one chat that is meant, agent %s', async named => {
      const opened = async (source: null | string) => {
        const [connectionId, profile] = source?.split('/') ?? []
        const route = await target(source ? on(connectionId, profile) : null, named)

        return route ? `${route.connectionId}/${route.targetProfile ?? route.profile}` : route
      }

      const wrong: unknown[] = []

      for (const holding of holdings) {
        for (const source of [null, ...places]) {
          for (const offline of [undefined, ...machines]) {
            serve(holding, offline)
            const meant = holding.filter(place => !named || place.endsWith(`/${named}`))
            const own = source && (named ? `${source.split('/')[0]}/${named}` : source)
            // A pinned connection has no other agent, so it need not be asked for one.
            const silent = (id?: string) => id === offline && (id !== 'pinned' || !named || named === 'bot-a')
            const undecided = offline && silent(offline)
            const ownSilent = own && offline && silent(own.split('/')[0])
            const searched = meant.length === 1 && !undecided ? meant[0] : null
            const expected = own && !ownSilent && holding.includes(own) ? own : searched
            const actual = await opened(source)

            if (actual !== expected) {
              wrong.push({ actual, expected, holding, offline, source })
            }
          }
        }
      }

      expect(wrong).toEqual([])
    })

    it('knows the open tab of a pinned connection under each of its names', async () => {
      serve(['pinned/bot-a'])

      for (const ownerRoute of [on('pinned'), on('pinned', 'bot-a')]) {
        $sessionTiles.set([
          { dir: 'center', ownerRoute, storedSessionId: 'target', workspaceMode: 'sessions' }
        ] as never)
        expect(await target(null)).toEqual(ownerRoute)
      }
    })
  })
})
