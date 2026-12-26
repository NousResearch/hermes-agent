import type { App } from 'electron'

import { START_HIDDEN_FLAG } from './start-hidden'

interface Options {
  app: Pick<App, 'getLoginItemSettings' | 'isPackaged' | 'setLoginItemSettings'>
  execPath: string
}

/**
 * The Windows login item. Its Run key and Task Manager's switch are the only
 * record, so every read asks Windows instead of remembering what was requested.
 */
export function createLaunchAtLogin({ app, execPath }: Options) {
  // Windows matches a login item by its whole command line, so reads and writes
  // must describe the same one. The flag only hides the window when the tray can
  // bring it back; otherwise the app opens normally.
  const item = { path: execPath, args: [START_HIDDEN_FLAG] }

  function get(): boolean {
    const settings = app.getLoginItemSettings(item)

    // A login item disabled in Task Manager stays registered but never runs.
    return settings.openAtLogin && settings.executableWillLaunchAtLogin
  }

  function set(on: boolean): boolean {
    if (!app.isPackaged) {
      throw new Error('Only an installed Hermes can start with Windows')
    }

    app.setLoginItemSettings({ ...item, openAtLogin: on, enabled: on })

    // Electron does not report a refused registry write.
    if (get() !== on) {
      throw new Error('Windows did not save the startup setting')
    }

    return on
  }

  return { get, set }
}
