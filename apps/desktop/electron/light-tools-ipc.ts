import { BrowserWindow, ipcMain } from 'electron'

import { lightToolPins, LightTools, lightToolsDir } from './light-tools'
import type { LightToolName } from './user-device/bridge-types'

const ACTIONS = ['state', 'install', 'cancel', 'remove'] as const
type Action = (typeof ACTIONS)[number]

/** One optional download's channel: only an app window's own page may drive it. */
export function handleLightDownload<T>(channel: string, act: (action: Action) => Promise<T>) {
  ipcMain.handle(channel, (event, action: unknown) => {
    const owner = BrowserWindow.fromWebContents(event.sender)
    if (owner?.webContents !== event.sender || event.senderFrame !== event.sender.mainFrame) {
      throw new Error('Only app windows can manage downloads')
    }
    const known = ACTIONS.find(name => name === action)
    if (!known) {
      throw new Error('Invalid download action')
    }
    return act(known)
  })
}

export function registerLightToolsIpc(host: {
  missing: () => LightToolName[]
  changed: () => void
  log: (line: string) => void
}): LightTools | null {
  const root = lightToolsDir()
  if (!root) {
    return null
  }
  const tools = new LightTools({ ...host, pins: lightToolPins(), root })
  handleLightDownload('hermes:light-tools', action => tools.act(action))
  return tools
}
