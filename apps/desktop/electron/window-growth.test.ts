/**
 * window-state.json skips a window still at the bounds window sizing gave it,
 * but a user who moves or resizes it afterwards has placed it, and that
 * placement must be saved.
 */
import type { Rectangle, WebContents } from 'electron'
import { describe, expect, it } from 'vitest'

import {
  isAppSized,
  isUserMaximized,
  markAppSized,
  placedBounds,
  registerWindowSizing,
  type WindowSizingHost
} from './window-growth'
import type { WindowSizeMode } from './window-size-types'

const WORK_AREA: Rectangle = { height: 1080, width: 1920, x: 0, y: 0 }

// The size IPC as the main process delivers it, on one display.
function sizingHost(workArea: Rectangle = WORK_AREA) {
  let size: Parameters<WindowSizingHost['onSizeRequest']>[0]
  let pane: Parameters<WindowSizingHost['onRightPaneWidth']>[0]

  const host: WindowSizingHost = {
    onSizeRequest: listener => {
      size = listener
    },
    onRightPaneWidth: listener => {
      pane = listener
    },
    workAreaOf: () => workArea
  }

  return {
    host,
    send: (sender: WebContents, mode: WindowSizeMode) => size({ sender }, mode),
    rightPane: (win: AppWindow, width: unknown, senderFrame = win.webContents.mainFrame) =>
      pane({ sender: win.webContents, senderFrame }, width)
  }
}

function placedWindow(initial: Rectangle) {
  let bounds = { ...initial }

  return {
    getBounds: () => ({ ...bounds }),
    getNormalBounds: () => ({ ...bounds }),
    isMaximized: () => false,
    moveTo: (x: number, y: number) => {
      bounds = { ...bounds, x, y }
    }
  }
}

const GIVEN: Rectangle = { height: 642, width: 602, x: 500, y: 200 }

describe('isAppSized', () => {
  it('is true while the window sits at the bounds sizing gave it', () => {
    const win = placedWindow(GIVEN)

    markAppSized(win, GIVEN)

    expect(isAppSized(win)).toBe(true)
  })

  it('is false once the user moves the window without resizing it', () => {
    const win = placedWindow(GIVEN)

    markAppSized(win, GIVEN)
    win.moveTo(40, 60)

    expect(isAppSized(win)).toBe(false)
  })
})

// The main window as the size IPC sees it: the renderer's webContents, and bounds setBounds moves.
function mainWindow(initial: Rectangle) {
  let bounds = { ...initial }
  // SAFETY: the size IPC only compares the sender with the window's webContents by identity.
  const webContents = {} as WebContents

  return {
    getBounds: () => ({ ...bounds }),
    getNormalBounds: () => ({ ...bounds }),
    isDestroyed: () => false,
    isFullScreen: () => false,
    isMaximized: () => false,
    setBounds: (next: Rectangle) => {
      bounds = { ...next }
    },
    webContents
  }
}

describe('window sizing for the first-run intro', () => {
  it("puts an existing user's window back where it was when the intro ends", () => {
    const placed: Rectangle = { height: 900, width: 1500, x: 40, y: 60 }
    const win = mainWindow(placed)
    const { host, send } = sizingHost()
    // SAFETY: registerWindowSizing reads only the members mainWindow() fakes.
    registerWindowSizing({ host, mainWindow: () => win as never })
    const size = (mode: WindowSizeMode) => send(win.webContents, mode)

    size('onboarding')
    expect(win.getBounds()).not.toEqual(placed)

    size('normal')
    expect(win.getBounds()).toEqual(placed)
    expect(isAppSized(win)).toBe(false)
  })
})

type WindowMode = 'fullscreen' | 'maximized' | 'minimized' | 'normal' | 'snapped'

const LEAVES: Record<Exclude<WindowMode, 'normal'>, string> = {
  fullscreen: 'leave-full-screen',
  maximized: 'unmaximize',
  minimized: 'restore',
  snapped: 'resized'
}

function appWindow(initial: Rectangle, zoom = 1, workArea = WORK_AREA) {
  let bounds = { ...initial }
  let mode: WindowMode = 'normal'
  const listeners = new Map<string, () => void>()
  // SAFETY: the IPC compares the sender by identity and reads its zoom factor.
  const webContents = { getZoomFactor: () => zoom, mainFrame: {} } as WebContents

  return {
    emit: (event: string) => listeners.get(event)?.(),
    enter: (next: Exclude<WindowMode, 'normal'>) => {
      mode = next
    },
    getBounds: () =>
      mode === 'snapped'
        ? { ...workArea, width: 960 }
        : mode === 'maximized' || mode === 'fullscreen'
          ? { ...workArea }
          : { ...bounds },
    getMinimumSize: () => [400, 620],
    getNormalBounds: () => ({ ...bounds }),
    isDestroyed: () => false,
    isFullScreen: () => mode === 'fullscreen',
    isMaximized: () => mode === 'maximized',
    isMinimized: () => mode === 'minimized',
    isSnapped: () => mode === 'snapped',
    isSimpleFullScreen: () => false,
    leave: (snapEvent = LEAVES.snapped) => {
      const event = mode === 'normal' ? null : mode === 'snapped' ? snapEvent : LEAVES[mode]
      mode = 'normal'

      if (event) {
        listeners.get(event)?.()
      }
    },
    on: (event: string, listener: () => void) => listeners.set(event, listener),
    setBounds: (next: Rectangle) => {
      bounds = { ...next }
    },
    userSets: (next: Partial<Rectangle>) => {
      bounds = { ...bounds, ...next }
    },
    webContents
  }
}

type AppWindow = ReturnType<typeof appWindow>

function rightPaneIpc([main, ...peers]: AppWindow[], workArea = WORK_AREA) {
  const { host, rightPane } = sizingHost(workArea)

  // SAFETY: the module reads only the members appWindow() fakes.
  registerWindowSizing({ host, mainWindow: () => main as never, instanceWindows: new Set(peers) as never })

  return rightPane
}

const PLACED: Rectangle = { height: 800, width: 1300, x: 100, y: 50 }

describe('right pane window growth', () => {
  it('extends the window to the right by the pane and retracts exactly that, however often', () => {
    const win = appWindow(PLACED)
    const pane = rightPaneIpc([win])

    for (let round = 0; round < 5; round += 1) {
      pane(win, 380)
      expect(win.getBounds()).toEqual({ ...PLACED, width: 1680 })
      pane(win, 0)
      expect(win.getBounds()).toEqual(PLACED)
    }
  })

  it('does not grow again when a reloaded renderer reports the same open pane', () => {
    const win = appWindow(PLACED)
    const pane = rightPaneIpc([win])

    pane(win, 380)
    pane(win, 380)
    expect(win.getBounds().width).toBe(1680)
  })

  it('converts the pane width through the native zoom factor', () => {
    const win = appWindow(PLACED, 1.1)
    const pane = rightPaneIpc([win])

    pane(win, 375)
    expect(win.getBounds().width).toBe(1300 + 413)
    pane(win, 0)
    expect(win.getBounds()).toEqual(PLACED)
  })

  it('grows only into the room its own display has, and retracts only what it took', () => {
    const left: Rectangle = { height: 1040, width: 1600, x: -1600, y: -200 }
    const placed: Rectangle = { height: 700, width: 1300, x: -1500, y: -150 }
    const win = appWindow(placed)
    const pane = rightPaneIpc([win], left)

    pane(win, 380)
    expect(win.getBounds()).toEqual({ ...placed, width: 1500 })
    pane(win, 0)
    expect(win.getBounds()).toEqual(placed)
  })

  it('never takes back more than the window manager allowed', () => {
    const win = appWindow(PLACED)
    const pane = rightPaneIpc([win])
    const set = win.setBounds
    win.setBounds = bounds => set({ ...bounds, width: Math.min(1480, bounds.width) })

    pane(win, 380)
    expect(win.getBounds().width).toBe(1480)
    win.userSets({ width: 1500 })
    expect(placedBounds(win).width).toBe(1320)
    pane(win, 0)
    expect(win.getBounds().width).toBe(1320)
  })

  it('leaves a window already past the right edge where it is', () => {
    const placed: Rectangle = { ...PLACED, x: 700 }
    const win = appWindow(placed)
    const pane = rightPaneIpc([win])

    pane(win, 380)
    expect(win.getBounds()).toEqual(placed)
    pane(win, 0)
    expect(win.getBounds()).toEqual(placed)
  })

  it('keeps a manual move and resize made while the pane was open', () => {
    const win = appWindow(PLACED)
    const pane = rightPaneIpc([win])

    pane(win, 380)
    win.userSets({ height: 900, width: 1780, x: 60 })
    pane(win, 0)
    expect(win.getBounds()).toEqual({ height: 900, width: 1400, x: 60, y: 50 })
  })

  it.each([
    [1580, 1300],
    [1200, 1200],
    [700, 700]
  ])('only gives back growth left after resizing to %i', (width, base) => {
    const win = appWindow(PLACED)
    const pane = rightPaneIpc([win])

    pane(win, 380)
    win.userSets({ width })
    expect(placedBounds(win).width).toBe(base)
    pane(win, 0)
    expect(win.getBounds().width).toBe(base)
  })

  it.each([
    [760, 380, 1200, 1200],
    [380, 760, 1200, 1580],
    [380, 28, 1200, 1200],
    [760, 380, 1800, 1420]
  ])('only changes by the pane delta from %i to %i after a manual shrink to %i', (opened, next, userWidth, result) => {
    const win = appWindow(PLACED)
    const pane = rightPaneIpc([win], { ...WORK_AREA, width: 2560 })
    pane(win, opened)
    win.userSets({ width: userWidth })
    pane(win, next)
    expect(win.getBounds().width).toBe(result)
    pane(win, 0)
    expect(win.getBounds().width).toBe(Math.min(PLACED.width, userWidth))
  })

  it('retains only the available room when folding a column at the screen edge', () => {
    const win = appWindow(PLACED)
    const pane = rightPaneIpc([win], { ...WORK_AREA, width: 1600 })
    pane(win, 760)
    expect(win.getBounds().width).toBe(1500)
    pane(win, 380)
    expect(win.getBounds().width).toBe(1500)
    pane(win, 0)
    expect(win.getBounds()).toEqual(PLACED)
  })

  it('hands the size to the user when the renderer releases it', () => {
    const win = appWindow(PLACED)
    const pane = rightPaneIpc([win])

    pane(win, 380)
    win.userSets({ width: 1000 })
    pane(win, null)
    pane(win, 0)
    expect(win.getBounds().width).toBe(1000)
    expect(placedBounds(win).width).toBe(1000)
  })

  it.each(['maximized', 'fullscreen', 'minimized'] as const)(
    'does not resize a %s window, and retracts once it is back',
    mode => {
      const win = appWindow(PLACED)
      const pane = rightPaneIpc([win])

      pane(win, 380)
      win.enter(mode)
      pane(win, 0)
      expect(win.getNormalBounds().width).toBe(1680)
      win.leave()
      expect(win.getBounds()).toEqual(PLACED)
    }
  )

  it.each(['maximized', 'fullscreen', 'minimized'] as const)(
    'returns a window whose pane opened while %s to the size the user gave it',
    mode => {
      const win = appWindow(PLACED)
      const pane = rightPaneIpc([win])

      win.enter(mode)
      pane(win, 380)
      win.leave()
      expect(win.getBounds()).toEqual(PLACED)
      pane(win, 0)
      expect(win.getBounds()).toEqual(PLACED)
    }
  )

  it.each(['moved', 'resized'])('keeps the restore width separate from the snapped bounds on %s', event => {
    const win = appWindow(PLACED)
    const pane = rightPaneIpc([win])
    pane(win, 380)
    win.enter('snapped')
    expect(placedBounds(win, win.getBounds()).width).toBe(960)
    expect(placedBounds(win)).toEqual(PLACED)
    pane(win, 0)
    expect(win.getNormalBounds().width).toBe(1680)
    win.leave(event)
    expect(win.getBounds()).toEqual(PLACED)
  })

  it('keeps a docked pane owned across a narrow snap and return', () => {
    const win = appWindow(PLACED)
    const pane = rightPaneIpc([win])
    pane(win, 380)
    win.enter('snapped')
    pane(win, null)
    win.leave()
    expect(win.getBounds().width).toBe(1680)
    pane(win, 0)
    expect(win.getBounds()).toEqual(PLACED)
  })

  it('keeps the growth when the pane closes and reopens while maximized', () => {
    const win = appWindow(PLACED)
    const pane = rightPaneIpc([win])

    pane(win, 380)
    win.enter('maximized')
    pane(win, 0)
    pane(win, 380)
    win.leave()
    expect(win.getBounds().width).toBe(1680)
    pane(win, 0)
    expect(win.getBounds()).toEqual(PLACED)
  })

  it.each(['isSnapped', 'isSimpleFullScreen'] as const)('leaves an OS-managed window alone (%s)', state => {
    const win = appWindow(PLACED)
    const pane = rightPaneIpc([win])
    win[state] = () => true

    expect(pane(win, 380)).toBe(false)
    expect(win.getBounds()).toEqual(PLACED)
  })

  it('rejects subframe requests even inside the right window', () => {
    const win = appWindow(PLACED)
    const pane = rightPaneIpc([win])

    expect(pane(win, 380, appWindow(PLACED).webContents.mainFrame)).toBe(false)
    expect(win.getBounds()).toEqual(PLACED)
  })

  it('serves each app window on its own and refuses any other sender', () => {
    const main = appWindow(PLACED)
    const peer = appWindow(PLACED)
    const hud = appWindow(PLACED)
    const pane = rightPaneIpc([main, peer])

    pane(peer, 380)
    pane(hud, 380)
    expect(main.getBounds()).toEqual(PLACED)
    expect(peer.getBounds().width).toBe(1680)
    expect(hud.getBounds()).toEqual(PLACED)
  })

  it.each([Number.NaN, Number.POSITIVE_INFINITY, -20, '380', undefined, { width: 380 }])(
    'ignores a malformed width (%s)',
    width => {
      const win = appWindow(PLACED)

      rightPaneIpc([win])(win, width)
      expect(win.getBounds()).toEqual(PLACED)
    }
  )

  it('saves the size without the temporary growth, so a relaunch does not grow it twice', () => {
    const win = appWindow(PLACED)
    const pane = rightPaneIpc([win])

    pane(win, 380)
    expect(placedBounds(win)).toEqual(PLACED)
    win.userSets({ width: 1780, x: 60 })
    expect(placedBounds(win)).toEqual({ ...PLACED, width: 1400, x: 60 })
    win.enter('maximized')
    expect(placedBounds(win).width).toBe(1400)
  })

  it('still recognizes an app-sized window under the growth', () => {
    const win = appWindow(PLACED)

    markAppSized(win, PLACED)
    rightPaneIpc([win])(win, 380)
    expect(isAppSized(win)).toBe(true)
    win.userSets({ x: 40 })
    expect(isAppSized(win)).toBe(false)
  })

  it('does not take the growth out of the onboarding size, nor put it back after', () => {
    const win = appWindow(PLACED)
    const { host, rightPane: pane, send } = sizingHost()
    // SAFETY: registerWindowSizing reads only the members appWindow() fakes.
    registerWindowSizing({ host, mainWindow: () => win as never })

    pane(win, 380)
    send(win.webContents, 'onboarding')
    const onboarding = win.getBounds()
    pane(win, 0)
    expect(win.getBounds()).toEqual(onboarding)

    send(win.webContents, 'normal')
    expect(win.getBounds()).toEqual(PLACED)
    pane(win, 380)
    expect(win.getBounds()).toEqual({ ...PLACED, width: 1680 })
  })
})

const MAC_AREA: Rectangle = { height: 924, width: 1512, x: 0, y: 24 }
const FULL_HEIGHT: Rectangle = { ...MAC_AREA, width: 1300 }

function windowZoomedWhenFillingWorkArea(initial: Rectangle) {
  const win = appWindow(initial, 1, MAC_AREA)
  const { isMaximized } = win

  win.isMaximized = () => {
    const { height, width, x, y } = win.getBounds()
    const fills = x === MAC_AREA.x && y === MAC_AREA.y && width === MAC_AREA.width && height === MAC_AREA.height

    return isMaximized() || (fills && !win.isFullScreen() && !win.isMinimized())
  }

  return win
}

describe('right pane growth that fills the macOS work area', () => {
  it.each([
    ['exactly', 1132],
    ['clipped', 1300]
  ])('is not a user maximize, and retracts (%s)', (_fit, width) => {
    const placed = { ...FULL_HEIGHT, width }
    const win = windowZoomedWhenFillingWorkArea(placed)
    const pane = rightPaneIpc([win], MAC_AREA)
    markAppSized(win, placed)

    for (let round = 0; round < 2; round += 1) {
      pane(win, 380)
      expect(win.getBounds()).toEqual(MAC_AREA)
      expect(win.isMaximized()).toBe(true)
      expect(isUserMaximized(win)).toBe(false)
      expect(placedBounds(win)).toEqual(placed)
      expect(placedBounds(win, win.getBounds())).toEqual(placed)
      expect(isAppSized(win)).toBe(true)

      pane(win, 0)
      expect(win.getBounds()).toEqual(placed)
    }
  })

  it.each(['fullscreen', 'minimized'] as const)('waits for a %s window to come back, then retracts', mode => {
    const win = windowZoomedWhenFillingWorkArea(FULL_HEIGHT)
    const pane = rightPaneIpc([win], MAC_AREA)

    pane(win, 380)
    win.enter(mode)
    pane(win, 0)
    expect(win.getNormalBounds()).toEqual(MAC_AREA)
    win.leave()
    expect(win.getBounds()).toEqual(FULL_HEIGHT)
  })

  it('leaves a window the user maximized alone', () => {
    const win = windowZoomedWhenFillingWorkArea(MAC_AREA)
    const pane = rightPaneIpc([win], MAC_AREA)

    pane(win, 380)
    expect(isUserMaximized(win)).toBe(true)
    expect(placedBounds(win)).toEqual(MAC_AREA)
    pane(win, 0)
    expect(win.getBounds()).toEqual(MAC_AREA)
  })

  it.each(['maximize', 'resized'])('hands the filled frame to the user on %s', event => {
    const win = windowZoomedWhenFillingWorkArea(FULL_HEIGHT)
    const pane = rightPaneIpc([win], MAC_AREA)

    pane(win, 380)
    win.emit(event)
    expect(isUserMaximized(win)).toBe(true)
    pane(win, 0)
    expect(win.getBounds()).toEqual(MAC_AREA)
  })

  it('saves the placement without the growth when the user maximizes a clipped window', () => {
    const placed = { ...FULL_HEIGHT, height: 700 }
    const win = windowZoomedWhenFillingWorkArea(placed)
    const pane = rightPaneIpc([win], MAC_AREA)

    pane(win, 380)
    win.enter('maximized')
    win.emit('maximize')
    expect(isUserMaximized(win)).toBe(true)
    expect(placedBounds(win)).toEqual(placed)
    pane(win, 0)
    win.leave()
    expect(win.getBounds()).toEqual(placed)
  })

  it('lets onboarding size the window and put the placement back', () => {
    const win = windowZoomedWhenFillingWorkArea(FULL_HEIGHT)
    const { host, rightPane: pane, send } = sizingHost(MAC_AREA)
    // SAFETY: registerWindowSizing reads only the members appWindow() fakes.
    registerWindowSizing({ host, mainWindow: () => win as never })

    pane(win, 380)
    send(win.webContents, 'onboarding')
    expect(win.getBounds()).not.toEqual(MAC_AREA)
    send(win.webContents, 'normal')
    expect(win.getBounds()).toEqual(FULL_HEIGHT)
  })
})
