import type { BrowserWindow, WebContents } from 'electron'
import { beforeEach, describe, expect, it, type Mock, vi } from 'vitest'

import { installBrowserNavGestures, notePreviewNavClaim } from './browser-nav-gestures'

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
