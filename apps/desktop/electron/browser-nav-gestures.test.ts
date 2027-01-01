import type { BrowserWindow, WebContents } from 'electron'
import { afterEach, beforeEach, describe, expect, it, type Mock, vi } from 'vitest'

import { forceReload, installBrowserNavGestures, notePreviewNavClaim } from './browser-nav-gestures'

interface FakeWindow {
  handlers: Map<string, (...args: unknown[]) => void>
  navigation: {
    canGoBack: Mock<() => boolean>
    canGoForward: Mock<() => boolean>
    goBack: Mock<() => void>
    goForward: Mock<() => void>
  }
  webContents: {
    id: number
    isDestroyed: () => boolean
    navigationHistory: FakeWindow['navigation']
    on: (event: string, handler: (...args: unknown[]) => void) => unknown
    reloadIgnoringCache: Mock<() => void>
    send: Mock<(...args: unknown[]) => void>
  }
  window: BrowserWindow
}

let nextWebContentsId = 0

function fakeWindow(): FakeWindow {
  const handlers = new Map<string, (...args: unknown[]) => void>()
  const navigation = {
    canGoBack: vi.fn(() => true),
    canGoForward: vi.fn(() => true),
    goBack: vi.fn(),
    goForward: vi.fn()
  }
  const webContents = {
    id: ++nextWebContentsId,
    isDestroyed: () => false,
    navigationHistory: navigation,
    on: (event: string, handler: (...args: unknown[]) => void) => handlers.set(event, handler),
    reloadIgnoringCache: vi.fn(),
    send: vi.fn()
  }
  const window = {
    isDestroyed: () => false,
    on: (event: string, handler: (...args: unknown[]) => void) => handlers.set(event, handler),
    webContents
  } as unknown as BrowserWindow

  return { handlers, navigation, webContents, window }
}

function swipe(target: FakeWindow, direction: 'left' | 'right') {
  target.handlers.get('swipe')?.(undefined, direction)
}

const host = { focusedWebContents: () => null as null | WebContents }

beforeEach(() => {
  vi.clearAllMocks()
})

describe('installBrowserNavGestures — macOS swipe', () => {
  it('navigates the swiped window, never another window', () => {
    const primary = fakeWindow()
    const secondary = fakeWindow()

    installBrowserNavGestures(primary.window, host)
    installBrowserNavGestures(secondary.window, host)

    swipe(secondary, 'left')

    const requestId = secondary.webContents.send.mock.calls[0]?.[2] as number

    expect(requestId).toEqual(expect.any(Number))
    notePreviewNavClaim(secondary.webContents as unknown as WebContents, requestId, false)

    expect(secondary.navigation.goBack).toHaveBeenCalledTimes(1)
    expect(primary.navigation.goBack).not.toHaveBeenCalled()
  })

  it('lets a focused preview pane claim the swipe first', () => {
    const target = fakeWindow()

    installBrowserNavGestures(target.window, host)
    swipe(target, 'right')

    const requestId = target.webContents.send.mock.calls[0]?.[2] as number

    notePreviewNavClaim(target.webContents as unknown as WebContents, requestId, true)

    expect(target.navigation.goForward).not.toHaveBeenCalled()
    expect(target.navigation.goBack).not.toHaveBeenCalled()
  })

  it('ignores a claim from another window', () => {
    const target = fakeWindow()
    const stranger = fakeWindow()

    installBrowserNavGestures(target.window, host)
    swipe(target, 'left')

    const requestId = target.webContents.send.mock.calls[0]?.[2] as number

    notePreviewNavClaim(stranger.webContents as unknown as WebContents, requestId, false)

    expect(target.navigation.goBack).not.toHaveBeenCalled()
  })
})

describe('Cmd+Shift+R with the focus in the app window', () => {
  const platform = process.platform
  const setPlatform = (value: string) => Object.defineProperty(process, 'platform', { value })

  beforeEach(() => void vi.useFakeTimers())
  afterEach(() => {
    setPlatform(platform)
    vi.useRealTimers()
  })

  function press(on: string) {
    setPlatform(on)
    const target = fakeWindow()
    const preventDefault = vi.fn()
    installBrowserNavGestures(target.window, host)
    target.handlers.get('before-input-event')?.(
      { preventDefault },
      { alt: false, code: 'KeyR', control: false, key: 'r', meta: true, shift: true, type: 'keyDown' }
    )

    const answer = (claimed: boolean) =>
      notePreviewNavClaim(
        target.webContents as unknown as WebContents,
        target.webContents.send.mock.calls[0]?.[2] as number,
        claimed
      )

    return { answer, preventDefault, ...target.webContents }
  }

  it('is the page\u2019s on macOS when a Browser tab has the focus: the menu item stays quiet, the app is not reloaded', () => {
    const { answer, preventDefault, reloadIgnoringCache, send } = press('darwin')

    expect(preventDefault).toHaveBeenCalledOnce()
    expect(send).toHaveBeenCalledExactlyOnceWith('hermes:preview-nav', 'hard-reload', expect.any(Number))
    answer(true)
    vi.runAllTimers()
    expect(reloadIgnoringCache).not.toHaveBeenCalled()
  })

  it('reloads the app when no page has it, once, and also when the window hangs', () => {
    const elsewhere = press('darwin')
    elsewhere.answer(false)
    vi.runAllTimers()
    expect(elsewhere.reloadIgnoringCache).toHaveBeenCalledOnce()

    const hanging = press('darwin')
    vi.runAllTimers()
    expect(hanging.reloadIgnoringCache).toHaveBeenCalledOnce()
  })

  it('is left alone on other systems', () => {
    expect(press('linux').preventDefault).not.toHaveBeenCalled()
  })
})

describe('View > Force Reload', () => {
  it.each([
    ['app', ['app']],
    ['page', ['page']],
    ['devTools', ['inspected']],
    ['nothing', []]
  ])('reloads what the built-in menu item would, with the focus in: %s', (focus, expected) => {
    const reloaded: string[] = []
    const contents = (name: string, more: object = {}) => ({
      devToolsWebContents: null,
      hostWebContents: null,
      reloadIgnoringCache: () => reloaded.push(name),
      ...more
    })
    const app = contents('app')
    const devTools = contents('devTools')
    const all: Record<string, object> = {
      app,
      devTools,
      inspected: contents('inspected', { devToolsWebContents: devTools }),
      page: contents('page', { hostWebContents: app })
    }

    forceReload({
      getAllWebContents: () => Object.values(all) as WebContents[],
      getFocusedWebContents: () => (all[focus] ?? null) as null | WebContents
    })
    expect(reloaded).toEqual(expected)
  })
})
