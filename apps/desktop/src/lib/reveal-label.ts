import { IS_MAC } from '@/lib/keybinds/combo'

const IS_WIN = typeof navigator !== 'undefined' && /win/i.test(navigator.platform || navigator.userAgent || '')

/** The platform-appropriate "show in file manager" label (Finder / Explorer / containing folder).
 *  Shared so every file menu and button reads the same. */
export function pickRevealLabel(finder: string, explorer: string, fileManager: string): string {
  return IS_MAC ? finder : IS_WIN ? explorer : fileManager
}
