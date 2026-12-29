import { BrowserWindow, ipcMain, powerMonitor } from 'electron'

import { sendToEveryWindow } from './presence'

/**
 * Mirror of powerMonitor's AC/battery state, broadcast to every window so renderer backstop polls can slow down on
 * battery (see store/power.ts). A window seeds from the IPC and stays current via the push.
 */
export function createBatteryState() {
  // `null` until the first powerMonitor read after app ready.
  let onBatteryPower: boolean | null = null

  ipcMain.handle('hermes:power-battery:get', () => onBatteryPower === true)

  const broadcast = (next: boolean) => {
    if (onBatteryPower === next) {
      return
    }

    onBatteryPower = next
    sendToEveryWindow(BrowserWindow.getAllWindows(), 'hermes:power-battery', next)
  }

  return {
    /** Needs the app ready: powerMonitor is unavailable before that on some platforms. */
    watch(): void {
      powerMonitor.on('on-battery', () => broadcast(true))
      powerMonitor.on('on-ac', () => broadcast(false))
      onBatteryPower = powerMonitor.isOnBatteryPower()
    }
  }
}
