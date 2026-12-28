// @vitest-environment jsdom
import { beforeEach, describe, expect, it } from 'vitest'

import type { HermesConnection } from '@/global'

import { $connection, getRememberedWorkspaceCwd, setConnection, setCurrentCwd } from './session'

/** One launch of an SSH connection: the tunnel port is new each time, the registry id may be missing. */
const launch = (port: number, connectionId: null | string, remoteHost = 'me@pro') =>
  setConnection({
    baseUrl: `http://127.0.0.1:${port}`,
    ...(connectionId ? { connectionId } : {}),
    mode: 'remote',
    profile: 'default',
    remoteHost,
    remoteKind: 'ssh'
  } as HermesConnection)

describe('the folder remembered for an SSH machine (#170876)', () => {
  beforeEach(() => {
    window.localStorage.clear()
    $connection.set(null)
  })

  it('survives relaunches whether or not each launch carries the registry id', () => {
    launch(49218, null)
    setCurrentCwd('/srv/work')

    launch(62284, null)
    expect(getRememberedWorkspaceCwd()).toBe('/srv/work')
    launch(50553, 'pro-1')
    expect(getRememberedWorkspaceCwd()).toBe('/srv/work')

    launch(50554, null, 'me@studio')
    expect(getRememberedWorkspaceCwd()).toBe('')
  })

  it('keeps a folder saved under the registry id by an earlier version, until another is picked', () => {
    const earlier = `hermes.desktop.workspace-cwd.remote.${encodeURIComponent('ssh:pro-1:me@pro')}.default`
    window.localStorage.setItem(earlier, '/srv/old')

    launch(61973, 'pro-1')
    expect(getRememberedWorkspaceCwd()).toBe('/srv/old')

    setCurrentCwd('')
    expect(getRememberedWorkspaceCwd()).toBe('')
  })
})
