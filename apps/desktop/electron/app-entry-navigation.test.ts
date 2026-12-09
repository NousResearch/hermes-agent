// @vitest-environment node
import path from 'node:path'
import { pathToFileURL } from 'node:url'

import { describe, expect, it, vi } from 'vitest'

import { installAppEntryNavigationGuard, isAppEntryUrl } from './app-entry-navigation'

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
})

describe('installAppEntryNavigationGuard', () => {
  function navigate(url: string) {
    let listener: ((event: { preventDefault(): void }, url: string) => void) | undefined
    const contents = { on: (_name: 'will-navigate', fn: typeof listener) => (listener = fn) }
    const openOutside = vi.fn()
    const event = { preventDefault: vi.fn() }

    installAppEntryNavigationGuard(contents, () => packaged, openOutside)
    listener?.(event, url)

    return { openOutside, prevented: event.preventDefault.mock.calls.length > 0 }
  }

  it('lets the window reload its own entry document', () => {
    const { openOutside, prevented } = navigate(`${indexUrl}?win=main#/`)

    expect(prevented).toBe(false)
    expect(openOutside).not.toHaveBeenCalled()
  })

  it('keeps a link to another local HTML file out of the window', () => {
    const chart = pathToFileURL(path.resolve('/home/me/project/chart.html')).toString()
    const { openOutside, prevented } = navigate(chart)

    expect(prevented).toBe(true)
    expect(openOutside).toHaveBeenCalledWith(chart)
  })
})
