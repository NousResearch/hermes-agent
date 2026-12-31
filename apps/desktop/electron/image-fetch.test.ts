import http from 'node:http'
import type { AddressInfo, Socket } from 'node:net'

import { afterAll, beforeAll, describe, expect, it } from 'vitest'

import { fetchImageUrl } from './image-fetch'

let server: http.Server
let base = ''
const sockets = new Set<Socket>()
let slowRequests = 0
let slowClosed = 0

beforeAll(async () => {
  server = http.createServer((req, res) => {
    if (req.url === '/ok') {
      res.writeHead(200, { 'Content-Type': 'image/png' })
      res.end(Buffer.from('png'))
      return
    }

    if (req.url === '/large') {
      res.writeHead(200, { 'Content-Type': 'image/png' })
      res.end(Buffer.alloc(64, 1))
      return
    }

    if (req.url === '/declared-large') {
      res.writeHead(200, {
        'Content-Type': 'image/png',
        'Content-Length': '1024'
      })
      res.end(Buffer.alloc(1024, 1))
      return
    }

    if (req.url === '/stream') {
      let remaining = 20
      const timer = setInterval(() => {
        res.write('x')
        if (--remaining === 0) {
          res.end()
        }
      }, 20)
      res.on('close', () => clearInterval(timer))
      return
    }

    if (req.url === '/slow') {
      slowRequests += 1
      req.on('close', () => {
        slowClosed += 1
      })
      return
    }

    res.writeHead(404)
    res.end()
  })

  server.on('connection', socket => {
    sockets.add(socket)
    socket.on('close', () => sockets.delete(socket))
  })

  await new Promise<void>(resolve => server.listen(0, '127.0.0.1', resolve))
  const address = server.address() as AddressInfo
  base = 'http://127.0.0.1:' + address.port
})

afterAll(async () => {
  for (const socket of sockets) {
    socket.destroy()
  }
  await new Promise<void>((resolve, reject) => server.close(error => (error ? reject(error) : resolve())))
})

describe('fetchImageUrl', () => {
  it('returns the body and content type for a small image', async () => {
    const result = await fetchImageUrl(base + '/ok', { maxBytes: 16 })

    expect(result.buffer.toString()).toBe('png')
    expect(result.mimeType).toBe('image/png')
  })

  it('rejects a chunked body that grows past the cap', async () => {
    await expect(fetchImageUrl(base + '/large', { maxBytes: 16 })).rejects.toThrow('larger than 16 bytes')
  })

  it('rejects a declared Content-Length over the cap before reading the body', async () => {
    await expect(fetchImageUrl(base + '/declared-large', { maxBytes: 16 })).rejects.toThrow('larger than 16 bytes')
  })

  it('bounds total download time even while data keeps arriving', async () => {
    await expect(fetchImageUrl(base + '/stream', { timeoutMs: 150 })).rejects.toThrow('timed out')
  })

  it('rejects a silent server long before the total limit', async () => {
    await expect(fetchImageUrl(base + '/slow', { idleTimeoutMs: 100 })).rejects.toThrow('timed out')
  })

  it('keeps a slow download that is still sending', async () => {
    const result = await fetchImageUrl(base + '/stream', { idleTimeoutMs: 300 })

    expect(result.buffer.toString()).toBe('x'.repeat(20))
  })

  it('rejects a non-http scheme', async () => {
    await expect(fetchImageUrl('file:///tmp/image.png')).rejects.toThrow('Unsupported image URL scheme')
  })

  it('destroys the in-flight request when the signal aborts, closing the stream server-side', async () => {
    const controller = new AbortController()
    const requestsBefore = slowRequests
    const closedBefore = slowClosed
    const pending = fetchImageUrl(base + '/slow', { idleTimeoutMs: 60_000, signal: controller.signal })

    for (let i = 0; i < 80 && slowRequests === requestsBefore; i++) {
      await new Promise(resolve => setTimeout(resolve, 25))
    }
    expect(slowRequests).toBe(requestsBefore + 1)

    controller.abort(new Error('Timed out downloading the image'))

    await expect(pending).rejects.toThrow('Timed out downloading the image')
    for (let i = 0; i < 80 && slowClosed === closedBefore; i++) {
      await new Promise(resolve => setTimeout(resolve, 25))
    }
    expect(slowClosed).toBe(closedBefore + 1)
  })

  it('rejects immediately when the signal is already aborted', async () => {
    const controller = new AbortController()
    controller.abort(new Error('Image download canceled'))

    await expect(fetchImageUrl(base + '/ok', { signal: controller.signal })).rejects.toThrow(
      'Image download canceled'
    )
  })
})
