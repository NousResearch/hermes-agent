import type { BrowserWindow } from 'electron'

import { linuxOzoneBackend } from './hud-windowing'

/**
 * The custom (renderer) context menu's main-process half.
 *
 * The app popups no native menus: the renderer owns the menu UI so labels
 * are translated with the rest of the app. Main keeps only what Chromium
 * reports here and the renderer cannot see:
 *  - spell-check facts (misspelled word + suggestions) — forwarded so the
 *    renderer appends them to its already-open menu,
 *  - the gesture coordinates — kept for copyImageAt, which needs them.
 */
export const lastContextMenuPoint = new Map<number, { x: number; y: number }>()

export function installContextMenuBridge(window: BrowserWindow) {
  window.webContents.on('context-menu', (_event, params) => {
    lastContextMenuPoint.set(window.webContents.id, { x: params.x, y: params.y })

    const suggestions = Array.isArray(params.dictionarySuggestions) ? params.dictionarySuggestions : []

    if (params.isEditable && params.misspelledWord) {
      window.webContents.send('hermes:context-menu-spellcheck', {
        misspelledWord: params.misspelledWord,
        suggestions
      })
    }
  })
}

interface DragAreaWindow {
  on(event: 'system-context-menu', listener: (event: { preventDefault(): void }) => void): unknown
}

/**
 * Right-click on a `-webkit-app-region: drag` area under X11 (#174168).
 *
 * Electron asks the window manager for its window menu on the button PRESS,
 * while X11 still holds the pointer for the pressed window, so the window
 * manager cannot grab it. Cinnamon 6.6 then paints a menu that nothing closes;
 * KWin's ignores every click in the app. Prevented, Electron hands the same
 * click to the page as an ordinary `contextmenu`, and the app's own menu opens.
 * On Wayland the compositor owns the pointer and the menu, so it stays there.
 */
export function installDragAreaMenu(
  win: DragAreaWindow,
  platform: string = process.platform,
  env: NodeJS.ProcessEnv = process.env,
  argv: readonly string[] = process.argv
): void {
  if (platform === 'linux' && linuxOzoneBackend(env, argv) === 'x11') {
    win.on('system-context-menu', event => event.preventDefault())
  }
}
