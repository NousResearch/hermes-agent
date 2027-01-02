import { atom } from 'nanostores'

/** Where the redesign's window controls sit, in CSS px. `bottom` is how far they reach down from the
 *  window top (the macOS lights plus their gap, or the self-drawn Windows/Linux cluster). Their
 *  column spans `start` px in from the window's left edge (macOS lights) and `end` px in from its
 *  right edge (Windows/Linux caption buttons), as main's `nativeChrome` reports them. `null` in
 *  classic, in fullscreen and on the browser host. `installTitlebarBandProperty` publishes it from
 *  the live connection beside `--window-native-top`, so floating menus can keep clear of the
 *  controls without every primitive importing the session store. */
export interface WindowControlsRect {
  bottom: number
  end: number
  start: number
}

export const $windowControlsRect = atom<WindowControlsRect | null>(null)
