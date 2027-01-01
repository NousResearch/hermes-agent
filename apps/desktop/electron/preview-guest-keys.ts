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
 * `window.print()` tells the window around the page instead of opening the system's print panel, which
 * crashes the whole app on macOS (#101880). Runs in the preload of every frame, before the page's first
 * script. A blank frame that a page fills to print a part of itself has no preload, so the frame around
 * it hands the same function in. `isHandler`: called while the page handles a press, not later.
 */
export function installGuestPrint(bridge: MainWorldBridge, ask: (isPart: boolean, isHandler: boolean) => void): void {
  bridge.executeInMainWorld({
    args: [ask, window !== window.top],
    func: (askHost: (isPart: boolean, isHandler: boolean) => void, isPart: boolean) => {
      // Methods, not arrow functions: the bundler wraps those in a helper that does not exist in the page.
      const { ask, part, whole } = {
        ask(ofPart: boolean) {
          const { isTrusted, type = '' } = window.event ?? {}
          askHost(
            ofPart,
            isTrusted === true && /^(click|submit|(key|mouse|pointer|touch)(down|end|press|up))$/.test(type)
          )
        },
        part() {
          ask(true)
        },
        whole() {
          ask(false)
        }
      }

      const inner = Object.getOwnPropertyDescriptor(HTMLIFrameElement.prototype, 'contentWindow')

      window.print = isPart ? part : whole

      if (inner?.get) {
        Object.defineProperty(HTMLIFrameElement.prototype, 'contentWindow', {
          ...inner,
          get(this: HTMLIFrameElement) {
            const frame = inner.get?.call(this) as null | Window

            try {
              if (frame) {
                frame.print = part
              }
            } catch {
              // Another site's frame: it has a preload of its own.
            }

            return frame
          }
        })
      }
    }
  })
}
