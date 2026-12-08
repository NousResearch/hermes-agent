import { afterEach, expect, test, vi } from 'vitest'

import { HermesGateway } from './client'

class UploadSocket extends EventTarget {
  static readonly OPEN = 1
  static readonly CLOSED = 3
  static canonical = false
  static sent: string[] = []
  readyState = UploadSocket.OPEN

  constructor() {
    super()
    queueMicrotask(() => {
      this.dispatchEvent(new Event('open'))
      this.message({
        jsonrpc: '2.0',
        method: 'event',
        params: {
          type: 'gateway.ready',
          payload: { session_authority: UploadSocket.canonical, heartbeat: true }
        }
      })
    })
  }

  message(frame: unknown) {
    this.dispatchEvent(new MessageEvent('message', { data: JSON.stringify(frame) }))
  }

  send(text: string) {
    const frame = JSON.parse(text)
    UploadSocket.sent.push(frame.method)
    const result =
      frame.method === 'session.resume'
        ? { session_id: 's', revision: 1, execution_generation: 1, messages: [], info: {} }
        : { attached: true }
    const delay = ['file.attach', 'image.attach_bytes', 'slow.read'].includes(frame.method) ? 45_000 : 0
    setTimeout(() => this.message({ jsonrpc: '2.0', id: frame.id, result }), delay)
  }

  close() {
    this.readyState = UploadSocket.CLOSED
    this.dispatchEvent(new Event('close'))
  }
}

afterEach(() => {
  vi.unstubAllGlobals()
  vi.useRealTimers()
})

async function connected(canonical: boolean) {
  vi.useFakeTimers()
  vi.stubGlobal('WebSocket', UploadSocket)
  UploadSocket.canonical = canonical
  UploadSocket.sent = []
  const client = new HermesGateway()
  await client.connect('ws://localhost/api/ws')

  return client
}

test.each([false, true])(
  'slow file and image uploads finish on canonical=%s while normal deadlines stay short',
  async canonical => {
    const client = await connected(canonical)

    try {
      const file = client.request('file.attach', { session_id: 's', data_url: 'data:application/zip;base64,AA==' })
      const image = client.request('image.attach_bytes', { session_id: 's', content_base64: 'AA==' })
      const results = Promise.all([file, image])
      const completed = expect(results).resolves.toEqual([{ attached: true }, { attached: true }])
      const read = expect(client.request('slow.read')).rejects.toThrow(/timed out/)
      await vi.advanceTimersByTimeAsync(45_001)
      await completed
      await read
      expect(client.connectionState).toBe('open')
      expect(UploadSocket.sent.filter(method => method === 'file.attach')).toHaveLength(1)
      expect(UploadSocket.sent.filter(method => method === 'image.attach_bytes')).toHaveLength(1)
    } finally {
      client.close()
    }
  }
)

test('upload caller deadlines and cancellation still apply without replaying the write', async () => {
  const client = await connected(false)
  const params = { session_id: 's', data_url: 'data:application/zip;base64,AA==' }

  try {
    const limited = expect(client.request('file.attach', params, 100)).rejects.toThrow(/timed out/)
    await vi.advanceTimersByTimeAsync(101)
    await limited
    const controller = new AbortController()
    const cancelled = expect(client.request('file.attach', params, undefined, controller.signal)).rejects.toThrow(
      /abort/i
    )
    controller.abort()
    await cancelled
    const unlimited = expect(client.request('file.attach', params, 0)).resolves.toEqual({ attached: true })
    await vi.advanceTimersByTimeAsync(45_001)
    await unlimited
    expect(UploadSocket.sent.filter(method => method === 'file.attach')).toHaveLength(3)
  } finally {
    client.close()
  }
})
