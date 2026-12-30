import { app } from 'electron'

import { isLightVariant } from './install-stamp'
import { LightRipgrep, ripgrepPin } from './light-ripgrep'
import { handleLightDownload } from './light-tools-ipc'
import { setDeviceRipgrep } from './user-device/executor'

export function registerLightRipgrepIpc() {
  if (!isLightVariant()) {
    return
  }
  const tool = new LightRipgrep(app.getPath('userData'), ripgrepPin())
  setDeviceRipgrep(() => tool.executable())
  handleLightDownload('hermes:light-ripgrep', action => tool.act(action))
}
