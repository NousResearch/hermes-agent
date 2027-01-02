import { afterEach, expect, it } from 'vitest'

import { $previewTabs } from './preview'
import { previewTabMachineStore } from './preview-captures'
import { $pendingRuntimeByTab } from './preview-ownership'
import { $connection, $sessions } from './session'

const page = { kind: 'url', label: 'Call', source: 'https://meet.test', url: 'https://meet.test' } as const
const machine = previewTabMachineStore('url:call')

const open = (tab: object, connection: object = { connectionId: 'local', mode: 'local' }) => {
  $connection.set({ baseUrl: 'http://127.0.0.1:1', ...connection } as never)
  $previewTabs.set([{ id: 'url:call', pinned: false, target: page, ...tab }])
}

afterEach(() => {
  $previewTabs.set([])
  $sessions.set([])
  $connection.set(null)
  $pendingRuntimeByTab.set(new Map())
})

it("does not know a restored tab's machine before the list its chat is in, whatever its old stamp says", () => {
  open({ connectionId: 'local', sessionId: 'chat' })
  const heard: (string | undefined)[] = []
  const stop = machine.subscribe(value => heard.push(value))

  $sessions.set([{ connection_id: 'remote-box', id: 'chat' }] as never)
  expect(heard).toEqual([undefined, 'remote-box'])
  stop()
})

it('reads a row that names no machine as this one, but not while the window is on a listed remote', () => {
  $sessions.set([{ id: 'chat' }] as never)
  open({ sessionId: 'chat' })
  expect(machine.get()).toBe('local')

  open({ sessionId: 'chat' }, { mode: 'remote' })
  expect(machine.get()).toBe('remote http://127.0.0.1:1')

  open({ sessionId: 'chat' }, { connectionId: 'remote-box', mode: 'remote' })
  expect(machine.get()).toBeUndefined()
})

it("takes a page without a chat by its stamp, and never as another new chat's", () => {
  open({ connectionId: 'remote-box' })
  expect(machine.get()).toBe('remote-box')

  open({})
  expect(machine.get()).toBe('local')
  $pendingRuntimeByTab.set(new Map([['url:call', 'runtime']]))
  expect(machine.get()).toBeUndefined()
})
