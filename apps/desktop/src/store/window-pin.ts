import { hostHas } from '@/lib/host-capabilities'
import { type Codec, persistentAtom } from '@/lib/persisted'

/**
 * PIN — keep the main window above other apps' windows.
 *
 * The PREFERENCE lives here (persisted, so a pin survives a relaunch); the
 * WINDOW is Electron's. Main applies whatever we send on
 * `hermes:window-control` to the window that asked, which keeps a second
 * window (session window, HUD) from being pinned by a click somewhere else.
 */
const KEY = 'hermes.desktop.alwaysOnTop.v1'

const codec: Codec<boolean> = {
  decode: raw => raw === '1',
  // Only a pinned window writes the key; unpinning removes it.
  encode: value => (value ? '1' : null)
}

/** Whether this host can pin a window at all (a browser tab cannot). */
export function canPinWindow(): boolean {
  return hostHas('alwaysOnTopWindow') && typeof window.hermesDesktop?.windowControls?.setAlwaysOnTop === 'function'
}

export const $alwaysOnTop = persistentAtom<boolean>(KEY, false, codec)

function apply(value: boolean) {
  window.hermesDesktop?.windowControls?.setAlwaysOnTop?.(value)
}

export function setAlwaysOnTop(value: boolean): void {
  $alwaysOnTop.set(value)
  apply(value)
}

export function toggleAlwaysOnTop(): void {
  setAlwaysOnTop(!$alwaysOnTop.get())
}

/**
 * Push the persisted preference onto this window once, at boot. A fresh
 * BrowserWindow starts unpinned, so a restored preference has to be re-sent;
 * a host without the capability is left alone.
 */
export function applyAlwaysOnTopPreference(): void {
  if (canPinWindow()) {
    apply($alwaysOnTop.get())
  }
}
