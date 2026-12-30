/**
 * data-url-read-max-ipc.ts
 *
 * Persisted data-URL file load cap (Settings -> Chat) and its IPC handlers,
 * kept out of electron/main.ts to keep main.ts thin.
 */

import fs from 'node:fs'
import path from 'node:path'

import { ipcMain } from 'electron'

import { clampDataUrlReadMaxMb, DATA_URL_READ_DEFAULT_MAX_MB, dataUrlReadMaxBytesFromMb } from './hardening'

export interface DataUrlReadMaxController {
  getMaxMb: () => number
}

export function registerDataUrlReadMaxIpc(
  userDataDir: string,
  onWriteError?: (error: unknown) => void
): DataUrlReadMaxController {
  const configPath = path.join(userDataDir, 'data-url-read-max.json')

  const readPersisted = (): number => {
    try {
      return clampDataUrlReadMaxMb(JSON.parse(fs.readFileSync(configPath, 'utf8')).maxMb)
    } catch {
      return DATA_URL_READ_DEFAULT_MAX_MB
    }
  }

  let dataUrlReadMaxMb = readPersisted()

  const persist = (maxMb: unknown): number => {
    const next = clampDataUrlReadMaxMb(maxMb)
    dataUrlReadMaxMb = next

    try {
      fs.mkdirSync(path.dirname(configPath), { recursive: true })
      fs.writeFileSync(configPath, JSON.stringify({ maxMb: next }, null, 2), 'utf8')
    } catch (error) {
      onWriteError?.(error)
    }

    return next
  }

  const format = (maxMb: number) => ({
    defaultMaxMb: DATA_URL_READ_DEFAULT_MAX_MB,
    maxBytes: dataUrlReadMaxBytesFromMb(maxMb),
    maxMb
  })

  ipcMain.handle('hermes:data-url-read-max:get', () => format(dataUrlReadMaxMb))
  ipcMain.handle('hermes:data-url-read-max:set', (_event, maxMb) => format(persist(maxMb)))

  return { getMaxMb: () => dataUrlReadMaxMb }
}
