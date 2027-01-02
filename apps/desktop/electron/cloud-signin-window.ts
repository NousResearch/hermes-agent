import type { BrowserWindow, IpcMain } from 'electron'

/**
 * The Hermes Cloud "Sign in to Nous" button runs the Nous sign-in where it can run: the main window
 * (only it mounts onboarding). A pop-out's prompt asks main for it; main queues the request, shows
 * the main window (recreating it like a dock `activate` when it was closed) and pokes it. The main
 * window's renderer takes the queued request when poked and once when it mounts, so a request made
 * while it was closed or still loading is run exactly once, never dropped. When that sign-in
 * succeeds (any Nous sign-in, from any entry point), main drops its parked refusals and tells every
 * window (`CLOUD_SIGNIN_SIGNED_IN`): each retires its stale prompts, and one whose own machine is a
 * Cloud row parked on the refusal redials it, the pop-out that asked included.
 */
export const CLOUD_SIGNIN_REQUEST = 'hermes:cloud-signin:request'
export const CLOUD_SIGNIN_START = 'hermes:cloud-signin:start'
export const CLOUD_SIGNIN_TAKE = 'hermes:cloud-signin:take'
export const CLOUD_SIGNIN_DONE = 'hermes:cloud-signin:done'
export const CLOUD_SIGNIN_SIGNED_IN = 'hermes:cloud-signin:signed-in'

export function routeCloudSignInToMainWindow(
  ipc: Pick<IpcMain, 'handle' | 'on'>,
  deps: {
    activate: (window: BrowserWindow) => void
    createMainWindow: () => void
    mainWindow: () => BrowserWindow | null
    /** A Nous sign-in succeeded: the refusals main parked (background never re-asks them) are stale. */
    onSignedIn: () => void
    windows: () => BrowserWindow[]
  }
): void {
  let pending = false

  ipc.on(CLOUD_SIGNIN_REQUEST, () => {
    pending = true
    const window = deps.mainWindow()

    if (!window || window.isDestroyed()) {
      deps.createMainWindow()

      return
    }

    deps.activate(window)
    window.webContents.send(CLOUD_SIGNIN_START)
  })

  // Only the real main window takes it: every renderer mounts the listener, and a helper window
  // (quick entry, wake, overlay) loading first would otherwise swallow the request.
  ipc.handle(CLOUD_SIGNIN_TAKE, event => {
    const main = deps.mainWindow()

    if (!main || main.isDestroyed() || event.sender !== main.webContents) {
      return false
    }

    const taken = pending
    pending = false

    return taken
  })

  ipc.on(CLOUD_SIGNIN_DONE, () => {
    deps.onSignedIn()

    for (const window of deps.windows()) {
      if (!window.isDestroyed()) {
        window.webContents.send(CLOUD_SIGNIN_SIGNED_IN)
      }
    }
  })
}
