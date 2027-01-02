import { BrowserWindow, ipcMain } from 'electron'

import { lightToolPins, LightTools, lightToolsDir } from './light-tools'
import type { LightToolName } from './user-device/bridge-types'

const ACTIONS = ['state', 'install', 'cancel', 'remove'] as const
type Action = (typeof ACTIONS)[number]

/** Only an app window's own page may drive it. */
function handleLightTools<T>(act: (action: Action) => Promise<T>) {
  ipcMain.handle('hermes:light-tools', (event, action: unknown) => {
    const owner = BrowserWindow.fromWebContents(event.sender)
    if (owner?.webContents !== event.sender || event.senderFrame !== event.sender.mainFrame) {
      throw new Error('Only app windows can manage tools')
    }
    const known = ACTIONS.find(name => name === action)
    if (!known) {
      throw new Error('Invalid tools action')
    }
    return act(known)
  })
}

export function registerLightToolsIpc(host: {
  missing: () => LightToolName[]
  /** Settles what `missing` answers. */
  ready: () => Promise<unknown>
  changed: () => void
  log: (line: string) => void
}): LightTools | null {
  const root = lightToolsDir()
  if (!root) {
    return null
  }
  const tools = new LightTools({ ...host, pins: lightToolPins(), root })
  handleLightTools(async action => {
    await host.ready()
    return tools.act(action)
  })
  return tools
}
