// @vitest-environment jsdom
import { expect, it, vi } from 'vitest'

it('loads RFB while the optional H.264 decoder is still flushing', async () => {
  const flush = vi.fn(() => new Promise<void>(() => {}))
  vi.stubGlobal('EncodedVideoChunk', class {})
  vi.stubGlobal(
    'VideoDecoder',
    class {
      static async isConfigSupported() {
        return { supported: true }
      }
      configure() {}
      decode() {}
      flush = flush
    }
  )
  try {
    const { default: RFB } = await import('@novnc/novnc')

    expect(flush).toHaveBeenCalledOnce()
    expect(RFB).toBeTypeOf('function')
  } finally {
    vi.unstubAllGlobals()
  }
})
