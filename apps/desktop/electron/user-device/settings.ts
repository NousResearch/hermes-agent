// The persisted half of "Execution on this computer": the mode (machine-level,
// every connection) and this install's stable device id. One small JSON file in
// userData; a missing or malformed file reads as a fresh install (mode off).
import crypto from 'node:crypto'
import fs from 'node:fs'
import path from 'node:path'

import { isUserDeviceMode, type UserDeviceMode } from '../../../shared/src/user-device'

export interface UserDeviceSettings {
  mode: UserDeviceMode
  deviceId: string
}

export const USER_DEVICE_SETTINGS_FILE = 'user-device.json'

function readRaw(file: string): Record<string, unknown> {
  try {
    const parsed = JSON.parse(fs.readFileSync(file, 'utf8'))

    return parsed && typeof parsed === 'object' ? parsed : {}
  } catch {
    return {}
  }
}

/** The saved settings; mints and saves a device id the first time one is missing. */
export function readUserDeviceSettings(file: string): UserDeviceSettings {
  const raw = readRaw(file)
  const mode = isUserDeviceMode(raw.mode) ? raw.mode : 'off'
  const saved = typeof raw.deviceId === 'string' && /^[a-z0-9-]{8,64}$/.test(raw.deviceId) ? raw.deviceId : ''

  if (saved) {
    return { deviceId: saved, mode }
  }

  const settings = { deviceId: crypto.randomUUID(), mode }

  writeUserDeviceSettings(file, settings)

  return settings
}

export function writeUserDeviceSettings(file: string, settings: UserDeviceSettings): void {
  fs.mkdirSync(path.dirname(file), { recursive: true })
  fs.writeFileSync(file, JSON.stringify(settings, null, 2), 'utf8')
}
