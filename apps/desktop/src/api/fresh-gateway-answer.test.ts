import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { freshGatewayAnswer } from './fresh-gateway-answer'

class Socket extends EventTarget {
  static last: Socket
  close = vi.fn()

  constructor(readonly url: string) {
    super()
    Socket.last = this
  }

  end(code: number) {
    this.dispatchEvent(Object.assign(new Event('close'), { code }))
  }
}

const DIALED = 'wss://gateway.test/box/api/ws?token=secret&profile=work'
const mint = async () => 'wss://gateway.test/box/api/ws?ticket=fresh'
const signal = () => new AbortController().signal

beforeEach(() => vi.stubGlobal('WebSocket', Socket))
afterEach(() => vi.unstubAllGlobals())

it('asks the same gateway without a credential, and takes a refusal for an answer', async () => {
  const answer = freshGatewayAnswer('reachable', signal(), DIALED, mint)
  expect(Socket.last.url).toBe('wss://gateway.test/box/api/health')
  Socket.last.end(1006)
  await expect(answer).resolves.toBe(true)
  expect(Socket.last.close).toHaveBeenCalled()
})

it("a relay's own 'gateway unavailable' is not an answer from the gateway", async () => {
  const answer = freshGatewayAnswer('session', signal(), DIALED, mint)
  await Promise.resolve()
  await Promise.resolve()
  Socket.last.dispatchEvent(new Event('open'))
  Socket.last.end(4513)
  await expect(answer).resolves.toBe(false)
})
