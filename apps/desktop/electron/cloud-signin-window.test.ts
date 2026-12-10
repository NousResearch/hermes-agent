import { expect, test, vi } from 'vitest'

import {
  CLOUD_SIGNIN_DONE,
  CLOUD_SIGNIN_REQUEST,
  CLOUD_SIGNIN_SIGNED_IN,
  CLOUD_SIGNIN_START,
  CLOUD_SIGNIN_TAKE,
  routeCloudSignInToMainWindow
} from './cloud-signin-window'

function ipcStub() {
  const on = new Map<string, () => void>()
  const handle = new Map<string, (event: { sender: unknown }) => unknown>()

  return {
    handle: (channel: string, fn: (event: { sender: unknown }) => unknown) => void handle.set(channel, fn),
    on: (channel: string, fn: () => void) => void on.set(channel, fn),
    send: (channel: string) => on.get(channel)!(),
    take: (sender: unknown) => handle.get(CLOUD_SIGNIN_TAKE)!({ sender })
  }
}

interface FakeWindow {
  isDestroyed: () => boolean
  webContents: { send: ReturnType<typeof vi.fn> }
}

const fakeWindow = (): FakeWindow => ({ isDestroyed: () => false, webContents: { send: vi.fn() } })

// A pop-out's "Sign in to Nous" after the main window was closed: main recreates the main window
// (like a dock activate) and the request waits until that window's renderer takes it, once.
test('a sign-in request with the main window closed recreates it and is taken exactly once', () => {
  const ipc = ipcStub()
  let main: FakeWindow | null = null
  const createMainWindow = vi.fn(() => void (main = fakeWindow()))
  const activate = vi.fn()

  routeCloudSignInToMainWindow(ipc as never, {
    onSignedIn: () => undefined,
    activate,
    createMainWindow,
    mainWindow: () => main as never,
    windows: () => []
  })

  ipc.send(CLOUD_SIGNIN_REQUEST)
  expect(createMainWindow).toHaveBeenCalledOnce()
  expect(ipc.take(main!.webContents)).toBe(true)
  expect(ipc.take(main!.webContents)).toBe(false)

  // With the main window up, it is activated and poked; the request is queued for its take.
  ipc.send(CLOUD_SIGNIN_REQUEST)
  expect(activate).toHaveBeenCalledOnce()
  expect(main!.webContents.send).toHaveBeenCalledWith(CLOUD_SIGNIN_START)
  expect(ipc.take(main!.webContents)).toBe(true)
})

// Every renderer mounts the listener: a helper window (quick entry, wake, overlay) that loads while
// the recreated main window is still loading must not take the request, or it is never run.
test('only the real main window can take the queued sign-in', () => {
  const ipc = ipcStub()
  const main = fakeWindow()
  const helper = fakeWindow()

  routeCloudSignInToMainWindow(ipc as never, {
    onSignedIn: () => undefined,
    activate: vi.fn(),
    createMainWindow: vi.fn(),
    mainWindow: () => main as never,
    windows: () => [main, helper] as never
  })

  ipc.send(CLOUD_SIGNIN_REQUEST)
  expect(ipc.take(helper.webContents)).toBe(false)
  expect(ipc.take(main.webContents)).toBe(true)
})

// The sign-in a pop-out asked for succeeded in the main window: every window hears it, the pop-out
// parked on the refusal included (it redials; see src/store/window-machine-redial.ts).
test("the main window's successful sign-in reaches every window", () => {
  const ipc = ipcStub()
  const windows = [fakeWindow(), fakeWindow()]

  routeCloudSignInToMainWindow(ipc as never, {
    onSignedIn: () => undefined,
    activate: vi.fn(),
    createMainWindow: vi.fn(),
    mainWindow: () => windows[0] as never,
    windows: () => windows as never
  })

  ipc.send(CLOUD_SIGNIN_DONE)
  for (const window of windows) {
    expect(window.webContents.send).toHaveBeenCalledWith(CLOUD_SIGNIN_SIGNED_IN)
  }
})
