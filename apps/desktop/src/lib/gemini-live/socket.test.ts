import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { GeminiSocket, SocketSetupError } from './socket'

const URL_WITH_TOKEN = 'wss://example.test/live?access_token=SECRET-TOKEN'

function options(WebSocketCtor: unknown, extra: object = {}) {
  return {
    WebSocketCtor: WebSocketCtor as typeof WebSocket,
    model: 'm',
    onClose: vi.fn(),
    onMessage: vi.fn(),
    sentResumeHandle: false,
    setupTimeoutMs: 1000,
    url: URL_WITH_TOKEN,
    ...extra
  }
}

describe('GeminiSocket', () => {
  beforeEach(() => vi.useFakeTimers())
  afterEach(() => vi.useRealTimers())

  it('replaces a constructor exception with fixed text that has no url, token or cause', () => {
    class Throwing {
      constructor(url: string) {
        throw new SyntaxError(`Failed to construct WebSocket: ${url}`, { cause: new Error(url) })
      }
    }

    let thrown: unknown

    try {
      new GeminiSocket(options(Throwing))
    } catch (error) {
      thrown = error
    }

    expect(thrown).toBeInstanceOf(Error)

    const error = thrown as Error

    expect(error.message).toBe('Could not open the Gemini Live connection.')
    expect(error.message).not.toContain('access_token')
    expect(`${error.stack}`).not.toContain('SECRET-TOKEN')
    expect(error.cause).toBeUndefined()
  })

  it('rejects whenReady with fixed text when sending setup throws', async () => {
    class Fake {
      onopen: (() => void) | null = null
      send() {
        throw new Error(`boom ${URL_WITH_TOKEN}`)
      }
      close() {}
    }

    let ws: Fake | undefined

    const Ctor = function () {
      ws = new Fake()

      return ws
    }

    const socket = new GeminiSocket(options(Ctor))

    ws?.onopen?.()

    const error = await socket.whenReady.catch((e: unknown) => e)

    expect(error).toBeInstanceOf(SocketSetupError)
    expect((error as Error).message).not.toContain('SECRET')
    expect((error as Error).cause).toBeUndefined()
  })

  it('does not copy the server close reason into the setup error', async () => {
    class Fake {
      onclose: ((event: { code: number; reason: string }) => void) | null = null
      close() {}
    }

    let ws: Fake | undefined

    const Ctor = function () {
      ws = new Fake()

      return ws
    }

    const socket = new GeminiSocket(options(Ctor))

    ws?.onclose?.({ code: 1011, reason: 'vendor secret wording' })

    const error = (await socket.whenReady.catch((e: unknown) => e)) as Error

    expect(error.message).not.toContain('vendor')
  })
})
