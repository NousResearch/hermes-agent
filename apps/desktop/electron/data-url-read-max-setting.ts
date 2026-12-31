import fs from 'node:fs'

import { clampDataUrlReadMaxMb, DATA_URL_READ_DEFAULT_MAX_MB, dataUrlReadMaxBytesFromMb } from './hardening'
import { writeSettingFile } from './setting-file'

export interface DataUrlReadMaxState {
  defaultMaxMb: number
  maxBytes: number
  maxMb: number
}

export interface DataUrlReadMaxSetting {
  get: (requestedBytes?: unknown) => DataUrlReadMaxState
  /** Throws when the value cannot be saved; the limit in force is then still the saved one. */
  set: (maxMb: unknown) => DataUrlReadMaxState
}

function readSavedMaxMb(configPath: string): number {
  try {
    return clampDataUrlReadMaxMb(JSON.parse(fs.readFileSync(configPath, 'utf8')).maxMb)
  } catch {
    return DATA_URL_READ_DEFAULT_MAX_MB
  }
}

/** Settings → Chat's max attachment size: the limit main applies and the file a fresh launch reads it from. */
export function createDataUrlReadMaxSetting(configPath: string): DataUrlReadMaxSetting {
  let maxMb = readSavedMaxMb(configPath)

  const get = (requestedBytes?: unknown): DataUrlReadMaxState => ({
    defaultMaxMb: DATA_URL_READ_DEFAULT_MAX_MB,
    maxBytes: dataUrlReadMaxBytesFromMb(maxMb, requestedBytes),
    maxMb
  })

  return {
    get,
    set: value => {
      const next = clampDataUrlReadMaxMb(value)

      writeSettingFile(configPath, { maxMb: next })
      maxMb = next

      return get()
    }
  }
}
