import { atom } from 'nanostores'

/** How far the OS window controls reach down from the window top, in CSS px: main's
 *  `nativeChrome.top` (the macOS traffic lights plus their gap, or the Windows/Linux caption
 *  band); 0 in fullscreen and on the browser host. `installTitlebarBandProperty` publishes it from
 *  the live connection beside `--window-native-top`, so floating menus can keep clear of the
 *  controls without every primitive importing the session store. */
export const $nativeChromeTop = atom(0)
