/**
 * Browser keys pressed in an in-app Browser page (reload, Back, address, ...).
 *
 * Keys typed in a page never reach the window around it. The page answers
 * first, as in browsers; a chord it left alone goes to the window, which looks
 * it up in the user's own shortcuts (src/app/chat/right-rail/preview-page-keys.ts).
 * Bundled into the guest preload, so no Electron or Node imports.
 */

export const GUEST_KEY_CHANNEL = 'hermes:preview-page-key'
/** Mirrored by `PAGE_PRINT_CHANNEL` in src/app/chat/right-rail/preview-page-print.ts. */
export const GUEST_PRINT_CHANNEL = 'preview-page-print'

export interface PageKey {
  altKey: boolean
  code: string
  ctrlKey: boolean
  key: string
  metaKey: boolean
  shiftKey: boolean
}

export interface PageKeyEvent extends PageKey {
  webContentsId: number
}

/** A chord or a function key, never one that types a character: Option does on macOS, AltGr elsewhere. */
export function isPageChord({ altKey, ctrlKey, key, metaKey }: PageKey, isMac: boolean, altGraph = false): boolean {
  if (['Alt', 'AltGraph', 'Control', 'Meta', 'Shift'].includes(key) || altGraph) {
    return false
  }

  return ctrlKey || metaKey || (altKey && !isMac) || /^F\d{1,2}$/.test(key)
}

interface MainWorldBridge {
  executeInMainWorld(script: { args?: unknown[]; func: (...args: never[]) => unknown }): unknown
}

/**
 * `window.print()` tells the window around the page instead of opening the system's print panel. Runs in
 * the preload of every frame, before the page's first script. A frame without a preload hands its print
 * up to here as `print(true)` (preview-guest-print-block.ts), which asks for a part of the page.
 * `isHandler`: called while the page handles a press, not later.
 */
export function installGuestPrint(bridge: MainWorldBridge, ask: (isPart: boolean, isHandler: boolean) => void): void {
  bridge.executeInMainWorld({
    args: [ask, window !== window.top],
    func: (askHost: (isPart: boolean, isHandler: boolean) => void, isFrame: boolean) => {
      // A method, not an arrow function: the bundler wraps those in a helper that does not exist in the page.
      window.print = {
        print(isPart?: unknown) {
          const { isTrusted, type = '' } = window.event ?? {}
          const isHandler = isTrusted === true && /^(click|submit|(key|mouse|pointer|touch)(down|end|press|up))$/.test(type)
          askHost(isFrame || isPart === true, isHandler)
        }
      }.print
    }
  })
}
