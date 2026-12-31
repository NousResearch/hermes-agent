// @vitest-environment jsdom
import { beforeEach, describe, expect, it, vi } from 'vitest'

import type { DesktopConnectionsRegistry } from '@/global'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $sessions } from '@/store/session'
import { $sessionTiles } from '@/store/session-states'
import { makeSessionInfo } from '@/test/session-info'

import { sessionRefScope } from './session-ref-scope'

const api = vi.fn()

/** Which machines answer that they have the chat; `offline` ones fail without an answer, and only `gw-b` has an
 *  agent named `work`. */
function machinesHolding(holding: string[], offline: string[] = []) {
  api.mockImplementation(async ({ connectionId, path }: { connectionId: string; path: string }) => {
    if (offline.includes(connectionId)) {
      throw new Error('connect ECONNREFUSED')
    }

    if (path.includes('profile=work') && connectionId !== 'gw-b') {
      throw new Error('404: {"detail":"Profile \'work\' does not exist."}')
    }

    if (!holding.includes(connectionId)) {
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
    machinesHolding(['gw-a', 'gw-b'])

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

  it('takes a machine without the named agent as one that does not have the chat', async () => {
    $sessions.set([listed('gw-b', 'work')])
    machinesHolding(['gw-b'])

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
