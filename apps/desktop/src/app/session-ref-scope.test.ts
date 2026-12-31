// @vitest-environment jsdom
import { beforeEach, describe, expect, it, vi } from 'vitest'

import type { DesktopConnectionsRegistry } from '@/global'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $sessions } from '@/store/session'
import { $sessionTiles } from '@/store/session-states'
import { makeSessionInfo } from '@/test/session-info'

import { openReferencedSession, sessionRefScope } from './session-ref-scope'

const openSession = vi.hoisted(() => vi.fn())
vi.mock('./open-session', () => ({ openSession }))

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
      throw new Error('503: {"detail":"Session store is not initialized. Start this profile\'s gateway to initialize it."}')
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

  it('never lets a slow earlier link take the focus from a later one', async () => {
    let answerSlow!: () => void
    const slow = new Promise<void>(resolve => (answerSlow = resolve))
    api.mockImplementation(async ({ path }: { path: string }) => {
      if (path.includes('/first')) {
        await slow
      }

      return makeSessionInfo({ id: 'target' })
    })

    const first = openReferencedSession('first', on('gw-a'))
    await openReferencedSession('second', on('gw-a'))
    answerSlow()
    await first

    expect(openSession.mock.calls.map(call => call[0])).toEqual(['second'])
  })

  it('takes a machine without the named agent as one that does not have the chat', async () => {
    $sessions.set([listed('gw-b', 'work')])
    machinesHolding(['gw-b/work'])

    expect(await target(on('gw-a'), 'work')).toEqual(on('gw-b', 'work'))
    expect(await target(null, 'work')).toEqual(on('gw-b', 'work'))
  })

  it('leaves a single machine to the normal resolution', async () => {
    $connectionsRegistry.set({ connections: [{ id: 'local', kind: 'local', label: 'local' }] } as DesktopConnectionsRegistry)

    expect(await sessionRefScope('target', on('local'))).toBeUndefined()
    expect(await sessionRefScope('target', null)).toBeUndefined()
    expect(api).not.toHaveBeenCalled()

    // The link was written on a machine that is no longer connected.
    machinesHolding(['local'], ['gw-a'])
    expect(await sessionRefScope('target', on('gw-a'))).toBeNull()
  })
})
