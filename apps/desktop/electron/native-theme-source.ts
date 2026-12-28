// The persisted native appearance ('dark' | 'light' | 'system') main pins
// nativeTheme.themeSource to before the renderer has loaded (see main.ts).
import fs from 'node:fs'
import path from 'node:path'

export type ThemeSource = 'dark' | 'light' | 'system'

const THEME_SOURCES = new Set<unknown>(['dark', 'light', 'system'])

export const isThemeSource = (mode: unknown): mode is ThemeSource => THEME_SOURCES.has(mode)

/** The saved source; missing / malformed → follow the OS like a fresh install. */
export function readPersistedThemeSource(file: string): ThemeSource {
  try {
    const parsed = JSON.parse(fs.readFileSync(file, 'utf8'))

    if (parsed && isThemeSource(parsed.themeSource)) {
      return parsed.themeSource
    }
  } catch {
    // Fall through to the OS default.
  }

  return 'system'
}

export function writePersistedThemeSource(file: string, mode: ThemeSource, onError: (error: unknown) => void) {
  try {
    fs.mkdirSync(path.dirname(file), { recursive: true })
    fs.writeFileSync(file, JSON.stringify({ themeSource: mode }, null, 2), 'utf8')
  } catch (error) {
    onError(error)
  }
}
