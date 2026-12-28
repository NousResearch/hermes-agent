import fs from 'node:fs'
import path from 'node:path'

import { writeTextFileSafe } from './atomic-text-write'
import { clampDataUrlReadMaxMb, DATA_URL_READ_DEFAULT_MAX_MB, dataUrlReadMaxBytesFromMb } from './hardening'

export interface DataUrlReadMaxState {
  defaultMaxMb: number
  maxBytes: number
  maxMb: number
}

export interface DataUrlReadMaxSetting {
  get: () => DataUrlReadMaxState
  /** Rejects when the value cannot be saved; the limit in force is then still the saved one. */
  set: (maxMb: unknown) => Promise<DataUrlReadMaxState>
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

  const get = (): DataUrlReadMaxState => ({
    defaultMaxMb: DATA_URL_READ_DEFAULT_MAX_MB,
    maxBytes: dataUrlReadMaxBytesFromMb(maxMb),
    maxMb
  })

  return {
    get,
    set: async value => {
      const next = clampDataUrlReadMaxMb(value)

      await fs.promises.mkdir(path.dirname(configPath), { recursive: true })
      await writeTextFileSafe(configPath, JSON.stringify({ maxMb: next }, null, 2))
      maxMb = next

      return get()
    }
  }
}
