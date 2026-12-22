import { JsonRpcGatewayError } from '@hermes/shared'
import { afterEach, expect, test, vi } from 'vitest'

import { closeLine, oneOffCloseReason } from '@/lib/identity-trace'

import { HermesGateway } from './client'

const READY = { jsonrpc: '2.0', method: 'event', params: { type: 'gateway.ready', payload: { heartbeat: false } } }

class FakeSocket extends EventTarget {
  static CONNECTING = 0
  static OPEN = 1
  static CLOSED = 3
  static refuse = false
  readyState = 0

  constructor(readonly url: string) {
    super()
    queueMicrotask(() => {
      if (FakeSocket.refuse) {
        // A refused upgrade (HTTP 403): the socket is already CLOSED when `error` fires.
        this.readyState = 3
        this.dispatchEvent(new Event('error'))

        return
      }

      this.readyState = 1
      this.dispatchEvent(new Event('open'))
      this.dispatchEvent(Object.assign(new Event('message'), { data: JSON.stringify(READY) }))
    })
  }

  send() {}

  close() {
    this.readyState = 3
  }
}

function desktopWithLog(connectionId: string) {
  const lines: string[] = []
  vi.stubGlobal('WebSocket', FakeSocket)
  vi.stubGlobal('window', { hermesDesktop: { logLine: (line: string) => lines.push(line) }, location: { search: '' } })

  const gateway = new HermesGateway({
    dialTarget: () => ({ connectionId, launcher: undefined, mode: 'remote', profile: 'coder', sharedRemote: false }),
    role: 'secondary'
  })

  return { gateway, lines }
}

afterEach(() => {
  FakeSocket.refuse = false
  vi.unstubAllGlobals()
})

// The server sees a renderer-initiated close as a bare 1005; desktop.log must say which socket and why,
// on one line, without leaking a credential-bearing connection id.
test('a close with a reason writes one safe desktop.log line naming the reason, role, route and session', async () => {
  const { gateway, lines } = desktopWithLog('https://alice:hunter2@box.example:8443/api?token=sekrit')

  await gateway.connect('ws://127.0.0.1:9/api/ws?token=x')
  ;(gateway as unknown as { attached: Set<string> }).attached.add('sess-42')
  gateway.close('disposeSecondary: one-off request session.usage finished\nforged line')
  gateway.close('second close of a dead socket')

  expect(lines).toHaveLength(1)
  expect(lines[0]).toMatch(
    /^\[gateway-close win=main\] role=saved-connection conn=box\.example#[0-9a-f]{8} profile=coder sessions=sess-42 /
  )
  expect(lines[0]).toContain('reason="disposeSecondary: one-off request session.usage finished\\nforged line"')
  expect(lines[0]).not.toMatch(/alice|hunter2|sekrit|[\n\r]/)

  // A token-shaped id that is not a URL never shows either.
  const token = desktopWithLog('sk-1234567890abcdefgh')
  await token.gateway.connect('ws://127.0.0.1:9/api/ws?token=x')
  token.gateway.close('manual reconnect')
  expect(token.lines[0]).toMatch(/ conn=#[0-9a-f]{8} /)
  expect(token.lines[0]).not.toContain('sk-1234567890abcdefgh')

  // A one-off socket that got its reply and served no session is routine and silent; a failed one, or one
  // that served a session, logs.
  const oneOff = { connectionId: 'local', profile: 'work', role: 'secondary', sessions: [] as string[] }
  const failed = Object.assign(new Error('Timed out after 5000ms Bearer abc123'), { kind: 'no_reply' })
  expect(closeLine({ ...oneOff, reason: `disposeSecondary: ${oneOffCloseReason('bot_relay.roster.sync')}` })).toBeNull()
  expect(closeLine({ ...oneOff, reason: `disposeSecondary: ${oneOffCloseReason('session.resume', failed)}` })).toContain(
    'reason="disposeSecondary: one-off request session.resume failed: no_reply"'
  )
  expect(closeLine({ ...oneOff, reason: `disposeSecondary: ${oneOffCloseReason('session.resume')}`, sessions: ['s2'] })).toContain('sessions=s2')
  // An error reply is an answer (an older backend's -32601), not a failed request.
  const answered = new JsonRpcGatewayError('Method not found', { code: -32601 })
  expect(closeLine({ ...oneOff, reason: `disposeSecondary: ${oneOffCloseReason('bot_relay.roster.sync', answered)}` })).toBeNull()
})

test('a refused handshake is not logged as a renderer close, and a throwing log bridge never blocks a close', async () => {
  const { gateway, lines } = desktopWithLog('box-1')
  FakeSocket.refuse = true

  await expect(gateway.connect('ws://127.0.0.1:9/api/ws?token=x')).rejects.toThrow()

  expect(lines).toEqual([])

  // A log bridge that throws never keeps the socket open.
  FakeSocket.refuse = false
  vi.stubGlobal('window', { hermesDesktop: { logLine: () => { throw new Error('bridge gone') } }, location: { search: '' } })

  await gateway.connect('ws://127.0.0.1:9/api/ws?token=x')
  const socket = (gateway as unknown as { socket: FakeSocket | null }).socket
  gateway.close('manual reconnect')

  expect(socket?.readyState).toBe(FakeSocket.CLOSED)
})
