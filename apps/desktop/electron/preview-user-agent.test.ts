import { fileURLToPath } from 'node:url'
import { createContext, runInContext, runInNewContext } from 'node:vm'

import { build } from 'esbuild'
import { describe, expect, it, vi } from 'vitest'

import { applyPreviewWorkerUserAgent } from './preview-user-agent'

const ELECTRON =
  'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Hermes/1.2.3 Chrome/152.0.0.0 Electron/44.1.0 Safari/537.36'
const CHROMIUM = 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/152.0.0.0 Safari/537.36'

describe('applyPreviewWorkerUserAgent', () => {
  it("corrects the header Chromium gives a worker's request, and leaves one the page chose", () => {
    let listener!: (details: unknown, callback: (response: unknown) => void) => void

    const session = {
      registerPreloadScript: vi.fn(),
      webRequest: { onBeforeSendHeaders: (_filter: unknown, added: typeof listener) => (listener = added) }
    }

    applyPreviewWorkerUserAgent(session as never, ELECTRON, '/guest-preload.js')

    const answer = (userAgent: string) => {
      const callback = vi.fn()
      listener({ requestHeaders: { Accept: '*/*', 'User-Agent': userAgent } }, callback)

      return callback.mock.calls[0]?.[0]
    }

    expect(answer(ELECTRON)).toEqual({ requestHeaders: { Accept: '*/*', 'User-Agent': CHROMIUM } })
    expect(answer('my-own-client/1')).toEqual({})
    expect(session.registerPreloadScript).toHaveBeenCalledWith({
      filePath: '/guest-preload.js',
      type: 'service-worker'
    })
    expect(session.registerPreloadScript).toHaveBeenCalledWith({ filePath: '/popup-preload.js', type: 'frame' })
  })
})

describe.each(['guest', 'popup'])('the %s preload', name => {
  it('makes a service worker or a first page read the user agent its requests carry', async () => {
    // Bundled as shipped: the code crosses into the worker as source text, so what the bundler adds counts.
    const { outputFiles } = await build({
      bundle: true,
      entryPoints: [fileURLToPath(new URL(`./preview-${name}-preload-entry.ts`, import.meta.url))],
      external: ['electron'],
      format: 'cjs',
      keepNames: true,
      minify: true,
      platform: 'node',
      write: false
    })

    const worker = createContext({})
    runInContext(
      `class WorkerNavigator { get userAgent() { return '${ELECTRON}' } get appVersion() { return this.userAgent } }
       globalThis.navigator = new WorkerNavigator()`,
      worker
    )

    const contextBridge = {
      executeInMainWorld: ({ args = [], func }: { args?: unknown[]; func: () => unknown }) =>
        runInContext(`(${func.toString()})`, worker)(...args)
    }

    runInNewContext(outputFiles[0]!.text, { navigator: { userAgent: ELECTRON }, require: () => ({ contextBridge }) })

    expect(runInContext('navigator.userAgent', worker)).toBe(CHROMIUM)
    expect(runInContext('navigator.appVersion', worker)).toBe(CHROMIUM.replace('Mozilla/', ''))
  })
})
