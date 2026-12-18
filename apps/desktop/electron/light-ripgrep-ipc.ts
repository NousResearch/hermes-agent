import { app, BrowserWindow, ipcMain } from 'electron'

import { isLightVariant } from './install-stamp'
import { LightRipgrep, ripgrepPin } from './light-ripgrep'
import { setDeviceRipgrep } from './user-device/executor'

export function registerLightRipgrepIpc() {
  if (!isLightVariant()) {
    return
  }
  const tool = new LightRipgrep(app.getPath('userData'), ripgrepPin())
  setDeviceRipgrep(() => tool.executable())
  ipcMain.handle('hermes:light-ripgrep', (event, action: unknown) => {
    const owner = BrowserWindow.fromWebContents(event.sender)
    if (owner?.webContents !== event.sender || event.senderFrame !== event.sender.mainFrame) {
      throw new Error('Only app windows can manage ripgrep')
    }
    if (action !== 'state' && action !== 'install' && action !== 'cancel' && action !== 'remove') {
      throw new Error('Invalid ripgrep action')
    }
    return tool.act(action)
  })
}
