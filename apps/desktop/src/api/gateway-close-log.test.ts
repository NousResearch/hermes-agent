import { afterEach, expect, test, vi } from 'vitest'

import { HermesGateway } from './client'

class FakeSocket extends EventTarget {
  static OPEN = 1
  static CLOSED = 3
  readyState = 0

  constructor(readonly url: string) {
    super()
    queueMicrotask(() => {
      this.readyState = 1
      this.dispatchEvent(new Event('open'))
      const ready = { jsonrpc: '2.0', method: 'event', params: { type: 'gateway.ready', payload: { heartbeat: false } } }
      this.dispatchEvent(Object.assign(new Event('message'), { data: JSON.stringify(ready) }))
    })
  }

  send() {}

  close() {
    this.readyState = 3
  }
}

afterEach(() => vi.unstubAllGlobals())

// The server sees a renderer-initiated close as a bare 1005; desktop.log must say which socket and why.
test('a close with a reason writes one desktop.log line naming the reason, role, route and session', async () => {
  vi.stubGlobal('WebSocket', FakeSocket)
  const lines: string[] = []
  vi.stubGlobal('window', { hermesDesktop: { logLine: (line: string) => lines.push(line) }, location: { search: '' } })

  const gateway = new HermesGateway({
    dialTarget: () => ({ connectionId: 'box-1', launcher: undefined, mode: 'remote', profile: 'coder', sharedRemote: false }),
    role: 'secondary'
  })

  await gateway.connect('ws://127.0.0.1:9/api/ws?token=x')
  ;(gateway as unknown as { attached: Set<string> }).attached.add('sess-42')
  gateway.close('disposeSecondary: one-off request session.usage finished')
  gateway.close('second close of a dead socket')

  expect(lines).toHaveLength(1)
  expect(lines[0]).toMatch(/^\[gateway-close win=main\] role=saved-connection conn=box-1 profile=coder sessions=sess-42 /)
  expect(lines[0]).toContain('reason="disposeSecondary: one-off request session.usage finished"')
})
