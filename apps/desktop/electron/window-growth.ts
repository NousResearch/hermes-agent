import { type BrowserWindow, ipcMain, type IpcMainEvent, type Rectangle, screen } from 'electron'

import type { WindowSizeMode } from './window-size-types'
import { windowSize } from './window-state'

type SizeRequestListener = (event: Pick<IpcMainEvent, 'sender'>, mode: WindowSizeMode) => void

/** The Electron surface window sizing uses: the size IPC and the display under a window. */
export interface WindowSizingHost {
  onSizeRequest: (listener: SizeRequestListener) => void
  onRightPaneWidth: (listener: (event: Pick<IpcMainEvent, 'sender' | 'senderFrame'>, width: unknown) => boolean) => void
  workAreaOf: (bounds: Rectangle) => Rectangle
}

const electronHost: WindowSizingHost = {
  onRightPaneWidth: listener => ipcMain.handle('hermes:window:right-pane', listener),
  onSizeRequest: listener => ipcMain.on('hermes:window:size', listener),
  workAreaOf: bounds => screen.getDisplayMatching(bounds).workArea
}

interface WindowSizingOptions {
  host?: WindowSizingHost
  mainWindow: () => BrowserWindow | null
  instanceWindows?: ReadonlySet<BrowserWindow>
}

// The bounds this module last gave each window. window-state.json skips a
// window still at them: app-chosen bounds are not where the user left the
// window, and a saved onboarding size reopened the app as a 602x642 chat. A
// user move or resize leaves them, so that placement is saved.
type PlacedWindow = Pick<BrowserWindow, 'getBounds' | 'getNormalBounds' | 'isMaximized'>

const appSized = new WeakMap<PlacedWindow, Rectangle>()

export function markAppSized(win: PlacedWindow, bounds: Rectangle): void {
  appSized.set(win, bounds)
}

interface PaneGrowth {
  applied: number
  base: number
  filled?: Rectangle
  paneWidth: number
  target: number
}

const paneGrowth = new WeakMap<PlacedWindow, PaneGrowth>()

function sameBounds(a: Rectangle, b: Rectangle): boolean {
  return a.x === b.x && a.y === b.y && a.width === b.width && a.height === b.height
}

function maximizedByPaneGrowth(win: PlacedWindow): boolean {
  const filled = paneGrowth.get(win)?.filled

  return filled !== undefined && win.isMaximized() && sameBounds(filled, win.getBounds())
}

export function isUserMaximized(win: PlacedWindow): boolean {
  return win.isMaximized() && !maximizedByPaneGrowth(win)
}

function normalBounds(win: PlacedWindow): Rectangle {
  return maximizedByPaneGrowth(win) ? win.getBounds() : win.getNormalBounds()
}

function withoutGrowth(win: PlacedWindow, bounds: Rectangle): Rectangle {
  const growth = paneGrowth.get(win)

  if (!growth?.applied || bounds.width <= growth.base) {
    return bounds
  }

  return { ...bounds, width: Math.max(growth.base, bounds.width - growth.applied) }
}

type ManagedWindow = PlacedWindow & Pick<BrowserWindow, 'isFullScreen' | 'isSimpleFullScreen' | 'isSnapped'>

function systemSized(win: ManagedWindow): boolean {
  return isUserMaximized(win) || win.isFullScreen() || win.isSimpleFullScreen?.() || win.isSnapped?.()
}

export function placedBounds(win: ManagedWindow, bounds = normalBounds(win)): Rectangle {
  return systemSized(win) && sameBounds(bounds, win.getBounds()) ? bounds : withoutGrowth(win, bounds)
}

function forgetGrowth(win: PlacedWindow): void {
  const growth = paneGrowth.get(win)

  if (growth) {
    growth.applied = growth.paneWidth = growth.target = 0
    growth.filled = undefined
  }
}

function sizeRightPane(win: BrowserWindow, growth: PaneGrowth, workAreaOf: WindowSizingHost['workAreaOf']): boolean {
  if (win.isDestroyed() || growth.target === growth.paneWidth) {
    return false
  }

  if (systemSized(win) || win.isMinimized()) {
    growth.target = Math.min(growth.target, growth.paneWidth)

    return false
  }

  const bounds = win.getBounds()
  const area = workAreaOf(bounds)
  const room = Math.max(0, area.x + area.width - (bounds.x + bounds.width))
  const base = withoutGrowth(win, bounds).width
  const [minimum] = win.getMinimumSize()
  const target = growth.target
  const delta =
    target > growth.paneWidth ? Math.min(room, target - growth.paneWidth) : Math.min(0, target - growth.applied)
  const width = Math.max(minimum, base, bounds.width + delta)

  growth.paneWidth = target
  if (width !== bounds.width) {
    win.setBounds({ ...bounds, width })
  }

  const actual = win.getBounds()
  growth.base = base
  growth.applied = target === 0 ? 0 : Math.max(0, actual.width - base)
  growth.filled = growth.applied > 0 && win.isMaximized() ? actual : undefined

  return actual.width !== bounds.width
}

function requestRightPane(win: BrowserWindow, width: unknown, host: WindowSizingHost): boolean {
  if (width === null) {
    if (!systemSized(win)) {
      forgetGrowth(win)
    }

    return false
  }

  if (typeof width !== 'number' || !Number.isFinite(width) || width < 0 || beforeOnboarding.has(win)) {
    return false
  }

  let growth = paneGrowth.get(win)

  if (!growth) {
    if (!width) {
      return false
    }

    const state: PaneGrowth = { applied: 0, base: 0, paneWidth: 0, target: 0 }
    const restore = () => sizeRightPane(win, state, host.workAreaOf)

    const releaseFilledFrame = () => {
      state.filled = undefined
    }

    const releaseFilledFrameAndRestore = () => {
      releaseFilledFrame()
      restore()
    }

    win.on('maximize', releaseFilledFrame)
    win.on('unmaximize', releaseFilledFrameAndRestore)
    win.on('resized', releaseFilledFrameAndRestore)
    win.on('leave-full-screen', restore)
    win.on('restore', restore)
    win.on('moved', restore)
    paneGrowth.set(win, state)
    growth = state
  }

  growth.target = Math.round(width * win.webContents.getZoomFactor())

  return sizeRightPane(win, growth, host.workAreaOf)
}

export function isAppSized(win: PlacedWindow): boolean {
  const given = appSized.get(win)

  if (!given || isUserMaximized(win)) {
    return false
  }

  const bounds = withoutGrowth(win, normalBounds(win))

  return (['x', 'y', 'width', 'height'] as const).every(key => Math.abs(bounds[key] - given[key]) <= 1)
}

// Onboarding sets the chat size outright. Normal grows each axis to the normal
// size and never shrinks one the user already made bigger.
function sizedBounds(mode: WindowSizeMode, bounds: Rectangle, workArea: Rectangle): Rectangle | null {
  const target = windowSize(mode, workArea)

  if (mode === 'onboarding') {
    return centeredBounds(workArea, target.width, target.height)
  }

  const width = Math.max(bounds.width, target.width)
  const height = Math.max(bounds.height, target.height)

  return width === bounds.width && height === bounds.height ? null : centeredBounds(workArea, width, height)
}

// The bounds each window had when onboarding sized it. Normal puts them back, so an intro replayed
// from Settings leaves an existing user's window where it was.
const beforeOnboarding = new WeakMap<BrowserWindow, Rectangle>()

export function registerWindowSizing({ host = electronHost, mainWindow, instanceWindows }: WindowSizingOptions): void {
  host.onRightPaneWidth(({ sender, senderFrame }, width) => {
    const win = [mainWindow(), ...(instanceWindows ?? [])].find(
      candidate => candidate && !candidate.isDestroyed() && candidate.webContents === sender
    )

    return win && senderFrame === sender.mainFrame ? requestRightPane(win, width, host) : false
  })

  host.onSizeRequest((event, mode) => {
    const win = mainWindow()

    if (!win || win.isDestroyed() || event.sender !== win.webContents) {
      return
    }

    if (mode !== 'normal' && mode !== 'onboarding') {
      return
    }

    const before = beforeOnboarding.get(win)
    beforeOnboarding.delete(win)

    if (isUserMaximized(win) || win.isFullScreen()) {
      return
    }

    const bounds = withoutGrowth(win, win.getBounds())

    if (mode === 'onboarding') {
      beforeOnboarding.set(win, bounds)
    } else if (before) {
      forgetGrowth(win)
      // The user's own placement, not one this module chose: window-state.json saves it.
      win.setBounds(before, true)

      return
    }

    const next = sizedBounds(mode, bounds, host.workAreaOf(bounds))

    if (next) {
      forgetGrowth(win)
      markAppSized(win, next)
      win.setBounds(next, true)
    }
  })
}

function centeredBounds(workArea: Rectangle, width: number, height: number): Rectangle {
  return {
    height,
    width,
    x: Math.round(workArea.x + (workArea.width - width) / 2),
    y: Math.round(workArea.y + (workArea.height - height) / 2)
  }
}
