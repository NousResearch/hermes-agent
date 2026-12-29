import { isMacPlatform, isWindowsPlatform } from '@/lib/platform'

/** The platform-appropriate "show in file manager" label (Finder / Explorer / containing folder).
 *  Shared so every file menu and button reads the same. */
export function pickRevealLabel(finder: string, explorer: string, fileManager: string): string {
  return isMacPlatform() ? finder : isWindowsPlatform() ? explorer : fileManager
}
