import { expect, test, vi } from 'vitest'

import { CLOUD_SIGNIN_REQUEST, CLOUD_SIGNIN_START, CLOUD_SIGNIN_TAKE, routeCloudSignInToMainWindow } from './cloud-signin-window'

function ipcStub() {
  const on = new Map<string, () => void>()
  const handle = new Map<string, () => unknown>()

  return {
    handle: (channel: string, fn: () => unknown) => void handle.set(channel, fn),
    on: (channel: string, fn: () => void) => void on.set(channel, fn),
    send: (channel: string) => on.get(channel)!(),
    take: () => handle.get(CLOUD_SIGNIN_TAKE)!()
  }
}

// A pop-out's "Sign in to Nous" after the main window was closed: main recreates the main window
// (like a dock activate) and the request waits until that window's renderer takes it, once.
test('a sign-in request with the main window closed recreates it and is taken exactly once', () => {
  const ipc = ipcStub()
  let main: null | { isDestroyed: () => boolean; webContents: { send: ReturnType<typeof vi.fn> } } = null
  const createMainWindow = vi.fn(() => void (main = { isDestroyed: () => false, webContents: { send: vi.fn() } }))
  const activate = vi.fn()

  routeCloudSignInToMainWindow(ipc as never, { activate, createMainWindow, mainWindow: () => main as never })

  ipc.send(CLOUD_SIGNIN_REQUEST)
  expect(createMainWindow).toHaveBeenCalledOnce()
  expect(ipc.take()).toBe(true)
  expect(ipc.take()).toBe(false)

  // With the main window up, it is activated and poked; the request is queued for its take.
  ipc.send(CLOUD_SIGNIN_REQUEST)
  expect(activate).toHaveBeenCalledOnce()
  expect(main!.webContents.send).toHaveBeenCalledWith(CLOUD_SIGNIN_START)
  expect(ipc.take()).toBe(true)
})
