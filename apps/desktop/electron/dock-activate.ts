import type { BrowserWindow, IpcMain } from 'electron'

import { activateWindow } from './main-window-lifecycle'

/** The round-trip takes milliseconds. A HUD too busy or hung to answer stays, as if it had said no. */
const HUD_ANSWER_MS = 500

type AskedHud = Pick<BrowserWindow, 'isDestroyed' | 'webContents'>

/**
 * Ask the HUD whether it can close without losing anything. Only its own page
 * knows: attached files, a recording or a call live in that page's memory.
 */
export function askHudToYield(win: AskedHud, ipc: Pick<IpcMain, 'on' | 'removeListener'>): Promise<boolean> {
  const { webContents } = win

  return new Promise(resolve => {
    const settle = (yields: boolean) => {
      clearTimeout(deadline)
      ipc.removeListener('hermes:hud:yield-answer', onAnswer)
      resolve(yields && !win.isDestroyed())
    }

    const onAnswer = (event: { sender: unknown }, yields: unknown) => {
      if (event.sender === webContents) {
        settle(yields === true)
      }
    }

    const deadline = setTimeout(() => settle(false), HUD_ANSWER_MS)
    ipc.on('hermes:hud:yield-answer', onAnswer)
    webContents.send('hermes:hud:yield')
  })
}

interface DockActivateDeps {
  /** Closes the HUD the normal way; its teardown brings the main window back once the draft is saved. */
  closeHud: () => void
  createWindow: () => unknown
  getHudWindow: () => AskedHud | null
  getMainWindow: () => Parameters<typeof activateWindow>[0]
  ipc: Pick<IpcMain, 'on' | 'removeListener'>
}

/**
 * macOS `activate`: the user clicked Hermes in the Dock, or opened it again.
 * The HUD stands in for the main window, so it makes way (#170329), unless it
 * holds something that cannot move to the main window.
 */
export async function handleDockActivate(deps: DockActivateDeps): Promise<void> {
  const hud = deps.getHudWindow()
  const yields = hud && !hud.isDestroyed() ? await askHudToYield(hud, deps.ipc) : false
  const main = deps.getMainWindow()

  if (yields) {
    deps.closeHud()
  }

  // Guard on the main window itself, not the window count: a Dock click brings
  // it back also when only secondary session windows remain open.
  if (!main || main.isDestroyed()) {
    deps.createWindow()
  } else if (!yields) {
    // #130810: explicit, so restore with activation, never showInactive.
    activateWindow(main)
  }
}
