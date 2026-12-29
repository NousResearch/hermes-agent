// @vitest-environment node
import path from 'node:path'
import { pathToFileURL } from 'node:url'

import { describe, expect, it, vi } from 'vitest'

import { type AppEntry, installAppEntryNavigationGuard, isAppEntryUrl } from './app-entry-navigation'
import { openExternalUrl } from './external-open'

const unpackedIndex = path.resolve('/opt/Hermes/resources/app.asar.unpacked/dist/index.html')
const asarIndex = path.resolve('/opt/Hermes/resources/app.asar/dist/index.html')
const packaged = { rendererIndexes: [unpackedIndex, asarIndex] }
const indexUrl = pathToFileURL(unpackedIndex).toString()

describe('isAppEntryUrl (packaged)', () => {
  it('admits the renderer index with any window query and hash route', () => {
    expect(isAppEntryUrl(indexUrl, packaged)).toBe(true)
    expect(isAppEntryUrl(`${indexUrl}?win=secondary&session=abc#/chat/abc`, packaged)).toBe(true)
    expect(isAppEntryUrl(`${pathToFileURL(asarIndex).toString()}?win=quick#/`, packaged)).toBe(true)
  })

  it('refuses every other local file, including siblings of the index', () => {
    const others = [
      pathToFileURL(path.resolve('/home/me/project/chart.html')).toString(),
      pathToFileURL(path.resolve('/opt/Hermes/resources/app.asar.unpacked/dist/other.html')).toString(),
      `${indexUrl}/../../../../../home/me/project/chart.html`,
      `${indexUrl}.html`
    ]

    for (const url of others) {
      expect(isAppEntryUrl(url, packaged), url).toBe(false)
    }
  })

  it('refuses file URLs naming a host and non-file schemes', () => {
    expect(isAppEntryUrl('file://fileserver/share/chart.html', packaged)).toBe(false)
    expect(isAppEntryUrl('https://example.com/index.html', packaged)).toBe(false)
    expect(isAppEntryUrl('data:text/html,hi', packaged)).toBe(false)
    expect(isAppEntryUrl('not a url', packaged)).toBe(false)
  })
})

describe('isAppEntryUrl (dev server)', () => {
  const dev = { devServer: 'http://localhost:5174', rendererIndexes: [] }

  it('admits any route on the dev server origin', () => {
    expect(isAppEntryUrl('http://localhost:5174/?win=hud#/x', dev)).toBe(true)
  })

  it('compares origins, not string prefixes', () => {
    expect(isAppEntryUrl('http://localhost:5174.example.net/', dev)).toBe(false)
    expect(isAppEntryUrl('http://localhost:5174@example.net/', dev)).toBe(false)
    expect(isAppEntryUrl('http://localhost:5175/', dev)).toBe(false)
    expect(isAppEntryUrl(indexUrl, { ...dev, rendererIndexes: [unpackedIndex] })).toBe(false)
  })

  it('admits only http(s) documents on that origin', () => {
    expect(isAppEntryUrl('blob:http://localhost:5174/0b4a', dev)).toBe(false)
    expect(isAppEntryUrl('https://localhost:5174/', dev)).toBe(false)
  })
})

describe('installAppEntryNavigationGuard', () => {
  type Listener = (event: { preventDefault(): void; isMainFrame?: boolean }, url: string) => void

  function guarded(entry: AppEntry = packaged) {
    const listeners = new Map<string, Listener>()
    const contents = { on: (name: string, fn: Listener) => listeners.set(name, fn) }

    const deps = {
      isWsl: false,
      spawn: vi.fn(),
      openExternal: vi.fn(async () => {}),
      openFile: vi.fn(async () => {}),
      openLocalPath: vi.fn(async () => true),
      notifyFailure: vi.fn(),
      log: vi.fn()
    }

    installAppEntryNavigationGuard(
      contents,
      () => entry,
      url => openExternalUrl(url, deps)
    )

    const fire = (name: string, url: string, isMainFrame?: boolean) => {
      const event = { preventDefault: vi.fn(), isMainFrame }

      listeners.get(name)?.(event, url)

      return event.preventDefault.mock.calls.length > 0
    }

    return { deps, fire }
  }

  it('admits a navigation to its own entry document with a new query and route', () => {
    const { deps, fire } = guarded()

    expect(fire('will-navigate', `${indexUrl}?win=main#/`)).toBe(false)
    expect(deps.openExternal).not.toHaveBeenCalled()
  })

  it('cancels a link to another local HTML file without opening or revealing it', async () => {
    const { deps, fire } = guarded()
    const chart = pathToFileURL(path.resolve('/home/me/project/chart.html')).toString()

    expect(fire('will-navigate', chart)).toBe(true)
    expect(fire('will-navigate', 'custom-app://example.test/')).toBe(true)
    await Promise.resolve()
    expect(deps.openFile).not.toHaveBeenCalled()
    expect(deps.openLocalPath).not.toHaveBeenCalled()
    expect(deps.openExternal).not.toHaveBeenCalled()
  })

  it('sends a web or mail link to the system browser instead of the window', async () => {
    const { deps, fire } = guarded()

    expect(fire('will-navigate', 'https://example.com/docs')).toBe(true)
    expect(fire('will-navigate', 'mailto:someone@example.com')).toBe(true)
    await Promise.resolve()
    expect(deps.openExternal.mock.calls).toEqual([['https://example.com/docs'], ['mailto:someone@example.com']])
  })

  it('cancels a top-level redirect off the dev server without opening it', async () => {
    const { deps, fire } = guarded({ devServer: 'http://localhost:5174', rendererIndexes: [] })

    expect(fire('will-redirect', 'http://localhost:5174/?win=main', true)).toBe(false)
    expect(fire('will-redirect', 'https://example.com/', true)).toBe(true)
    await Promise.resolve()
    expect(deps.openExternal).not.toHaveBeenCalled()
  })

  it('leaves redirects inside embedded frames alone', () => {
    const { fire } = guarded({ devServer: 'http://localhost:5174', rendererIndexes: [] })

    expect(fire('will-redirect', 'https://example.com/embed', false)).toBe(false)
  })
})
