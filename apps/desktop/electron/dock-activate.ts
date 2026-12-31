import type { BrowserWindow, IpcMain } from 'electron'

import { activateWindow } from './main-window-lifecycle'

/** The round-trip takes milliseconds. A HUD too busy or hung to answer stays, as if it had said no. */
const HUD_ANSWER_MS = 500

type AskedHud = Pick<BrowserWindow, 'isDestroyed' | 'webContents'>

/** Ask the HUD whether it holds nothing at all. Only its own page knows. */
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
  /** Closes the HUD the normal way; its teardown brings the main window back. */
  closeHud: () => void
  createWindow: () => unknown
  getHudWindow: () => AskedHud | null
  getMainWindow: () => Parameters<typeof activateWindow>[0]
  ipc: Pick<IpcMain, 'on' | 'removeListener'>
}

/**
 * macOS `activate`: the user clicked Hermes in the Dock, or opened it again.
 * An empty HUD makes way for the main window it hid (#170329). A HUD that holds
 * anything stays. So does one whose main window is already on screen: there is
 * nothing to bring back, and the hand-over would reload that window's own draft.
 */
export async function handleDockActivate(deps: DockActivateDeps): Promise<void> {
  const hud = deps.getHudWindow()

  const alive = () => {
    const main = deps.getMainWindow()

    return main && !main.isDestroyed() ? main : null
  }

  const yields = hud && !hud.isDestroyed() && !alive()?.isVisible() ? await askHudToYield(hud, deps.ipc) : false
  const main = alive()

  if (yields) {
    deps.closeHud()
  }

  // Guard on the main window itself, not the window count: a Dock click brings
  // it back also when only secondary session windows remain open.
  if (!main) {
    deps.createWindow()
  } else if (!yields) {
    // #130810: explicit, so restore with activation, never showInactive.
    activateWindow(main)
  }
}
