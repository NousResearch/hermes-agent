// @vitest-environment jsdom
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { sidebarSnapshotMachineKey } from '@/store/sidebar-snapshot'

import { connectionScopeSuffix } from './connection-scoped'

const remote = (profile: string, baseUrl = 'https://gw.example:8443') => ({
  baseUrl,
  mode: 'remote' as const,
  profile
})

/** An SSH connection: the baseUrl is the loopback tunnel it dialed through this launch. */
const ssh = (connectionId: string, port: number, remoteHost = 'me@pro', profile = 'default') => ({
  baseUrl: `http://127.0.0.1:${port}`,
  connectionId,
  mode: 'remote' as const,
  profile,
  remoteHost,
  remoteKind: 'ssh' as const
})

describe('connectionScopeSuffix', () => {
  it('is empty for a local connection', () => {
    expect(connectionScopeSuffix({ baseUrl: 'http://127.0.0.1:8000', mode: 'local', profile: 'default' })).toBe('')
  })

  it('includes the profile by default so profile-local lists stay apart', () => {
    expect(connectionScopeSuffix(remote('default'))).toBe(
      `.remote.${encodeURIComponent('https://gw.example:8443')}.default`
    )
    expect(connectionScopeSuffix(remote('k9'))).not.toBe(connectionScopeSuffix(remote('default')))
  })

  it('is stable across profile switch when includeProfile is false', () => {
    const a = connectionScopeSuffix(remote('default'), false)
    const b = connectionScopeSuffix(remote('k9'), false)

    expect(a).toBe(`.remote.${encodeURIComponent('https://gw.example:8443')}`)
    expect(a).toBe(b)
  })

  it('still isolates different gateways when includeProfile is false', () => {
    expect(connectionScopeSuffix(remote('default', 'https://gw-a.example'), false)).not.toBe(
      connectionScopeSuffix(remote('default', 'https://gw-b.example'), false)
    )
  })
})

describe('connectionScopeSuffix for an SSH connection', () => {
  it('survives the fresh loopback port every launch hands the tunnel', () => {
    expect(connectionScopeSuffix(ssh('pro-1', 52940), false)).toBe(connectionScopeSuffix(ssh('pro-1', 57535), false))
    expect(connectionScopeSuffix(ssh('pro-1', 52940))).toBe(connectionScopeSuffix(ssh('pro-1', 57535)))
  })

  it('moves when the connection is re-pointed at another host, or is another connection', () => {
    const scope = connectionScopeSuffix(ssh('pro-1', 57535), false)

    expect(connectionScopeSuffix(ssh('pro-1', 57535, 'me@studio'), false)).not.toBe(scope)
    expect(connectionScopeSuffix(ssh('pro-2', 57535), false)).not.toBe(scope)
  })

  it('moves when the configured SSH port changes, keeping the default-port key bare', () => {
    const at = (sshPort?: number) => ({
      ...ssh('pro-1', 57535, 'me@box'),
      ...(sshPort ? { ssh: { port: sshPort } } : {})
    })
    const keys = (sshPort?: number) => [
      connectionScopeSuffix(at(sshPort), false),
      sidebarSnapshotMachineKey(at(sshPort) as never)
    ]

    expect(keys(2222)[0]).not.toBe(keys(2223)[0])
    expect(keys(2222)[1]).not.toBe(keys(2223)[1])
    expect(keys(2222)).toEqual([
      connectionScopeSuffix({ ...at(2222), baseUrl: 'http://127.0.0.1:40115' }, false),
      sidebarSnapshotMachineKey({ ...at(2222), baseUrl: 'http://127.0.0.1:40115' } as never)
    ])
    expect(keys()).toEqual([
      `.remote.${encodeURIComponent('ssh:pro-1:me@box')}`,
      `registry:pro-1:${encodeURIComponent('ssh:me@box')}`
    ])
  })

  it('survives a fresh tunnel port when the route carries no registry id', () => {
    const at = (port: number) => ({ ...ssh('', port), connectionId: undefined })

    expect(connectionScopeSuffix(at(52940))).toBe(connectionScopeSuffix(at(57535)))
    expect(sidebarSnapshotMachineKey(at(52940) as never)).toBe(sidebarSnapshotMachineKey(at(57535) as never))
    expect(connectionScopeSuffix(at(57535))).not.toBe(connectionScopeSuffix(ssh('pro-1', 57535)))
  })

  it('leaves a URL connection keyed on its address', () => {
    expect(connectionScopeSuffix({ ...remote('default'), connectionId: 'gw', remoteKind: 'url' }, false)).toBe(
      `.remote.${encodeURIComponent('https://gw.example:8443')}`
    )
  })
})

/** A fresh renderer: the module graph is re-imported, as a relaunch does. */
async function relaunch(connection: Parameters<typeof connectionScopeSuffix>[0]) {
  vi.resetModules()
  const scoped = await import('./connection-scoped')
  scoped.rescopeConnectionScopedStores(connection)

  return scoped.connectionScopedAtom('hermes.desktop.pinnedSessions', [] as string[], undefined, {
    includeProfile: false
  })
}

describe('connection-scoped storage across relaunches', () => {
  beforeEach(() => window.localStorage.clear())

  it("keeps an SSH connection's pin order when its tunnel comes up on a new port", async () => {
    const before = await relaunch(ssh('pro-1', 37037))
    before.set(['b', 'a'])

    const after = await relaunch(ssh('pro-1', 40115))

    expect(after.get()).toEqual(['b', 'a'])
  })

  it('keeps the order made before the machine had a saved id', async () => {
    const before = await relaunch({ ...ssh('', 37037), connectionId: null })
    before.set(['b', 'a'])

    const after = await relaunch(ssh('pro-1', 40115))

    expect(after.get()).toEqual(['b', 'a'])
  })

  it('does not hand that order to the connection once it points at another host', async () => {
    const before = await relaunch(ssh('pro-1', 37037))
    before.set(['b', 'a'])

    const after = await relaunch(ssh('pro-1', 40115, 'me@studio'))

    expect(after.get()).toEqual([])
  })

  // The three lists saved per machine, each filled and cleared the way the app does it.
  const lists = [
    {
      key: 'hermes.desktop.files.showIgnored',
      open: async () => {
        const { $showIgnoredRoots, setShowIgnoredFiles } = await import('@/app/right-sidebar/files/prefs')

        return {
          clear: () => setShowIgnoredFiles('/repo', false),
          fill: () => setShowIgnoredFiles('/repo', true),
          get: () => $showIgnoredRoots.get()
        }
      },
      perProfile: true,
      what: 'projects showing ignored files'
    },
    {
      key: 'hermes.desktop.pinnedSessions',
      open: async () => {
        const { $pinnedSessionIds, pinSession, unpinSession } = await import('@/store/layout')

        return { clear: () => unpinSession('a'), fill: () => pinSession('a'), get: () => $pinnedSessionIds.get() }
      },
      perProfile: false,
      what: 'pinned chats'
    },
    {
      key: 'hermes.desktop.sessionOrder',
      open: async () => {
        const layout = await import('@/store/layout')

        return {
          clear: () => layout.setSidebarSessionOrderIds([]),
          fill: () => layout.setSidebarSessionOrderIds(['b', 'a']),
          get: () => layout.$sidebarSessionOrderIds.get()
        }
      },
      perProfile: true,
      what: 'chat order'
    }
  ]

  const launch = async (list: (typeof lists)[number], connection: Parameters<typeof connectionScopeSuffix>[0]) => {
    await relaunch(connection)

    return list.open()
  }

  it.each(lists)('keeps cleared $what cleared once the machine has an id', async list => {
    ;(await launch(list, { ...ssh('', 37037), connectionId: null })).fill()

    // Nothing saved under the id yet: the earlier list takes over, and clearing it sticks.
    const named = await launch(list, ssh('pro-1', 40115))
    expect(named.get()).not.toEqual([])
    named.clear()

    expect((await launch(list, ssh('pro-1', 41200))).get()).toEqual([])
  })

  it.each(lists)('leaves no key behind for cleared $what on a URL connection', async list => {
    const saved = () =>
      window.localStorage.getItem(list.key + connectionScopeSuffix(remote('default'), list.perProfile))

    const opened = await launch(list, remote('default'))
    opened.fill()
    expect(saved()).not.toBeNull()
    opened.clear()

    expect(saved()).toBeNull()
  })
})
