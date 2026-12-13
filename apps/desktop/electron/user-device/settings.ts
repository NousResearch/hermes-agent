// The persisted half of "Execution on this computer": each agent's setting
// (keyed by userDeviceAgentKey; an agent with none is On) and this install's
// stable device id. One small JSON file in userData; a missing or malformed
// file reads as a fresh install. The machine-wide `mode` an older build saved
// is not read: the setting is per agent now and on by default. An older
// build's per-agent Ask every time / Always allow both read as On.
import crypto from 'node:crypto'
import fs from 'node:fs'
import path from 'node:path'

import { DEFAULT_USER_DEVICE_MODE, savedUserDeviceMode, type UserDeviceMode } from '../../../shared/src/user-device'

export interface UserDeviceSettings {
  agents: Record<string, UserDeviceMode>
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

/** A saved agent key is the JSON pair `[machine, profile]` userDeviceAgentKey writes. */
function isAgentKey(key: string): boolean {
  try {
    const parsed = JSON.parse(key)

    return Array.isArray(parsed) && parsed.length === 2 && parsed.every(part => typeof part === 'string' && part)
  } catch {
    return false
  }
}

function readAgents(raw: unknown): Record<string, UserDeviceMode> {
  if (!raw || typeof raw !== 'object') {
    return {}
  }

  return Object.fromEntries(
    Object.entries(raw).flatMap(([key, value]) => {
      const mode = savedUserDeviceMode(value)

      return isAgentKey(key) && mode && mode !== DEFAULT_USER_DEVICE_MODE ? [[key, mode]] : []
    })
  )
}

/** The saved settings; mints and saves a device id the first time one is missing. */
export function readUserDeviceSettings(file: string): UserDeviceSettings {
  const raw = readRaw(file)
  const agents = readAgents(raw.agents)
  const saved = typeof raw.deviceId === 'string' && /^[a-z0-9-]{8,64}$/.test(raw.deviceId) ? raw.deviceId : ''

  if (saved) {
    return { agents, deviceId: saved }
  }

  const settings = { agents, deviceId: crypto.randomUUID() }

  writeUserDeviceSettings(file, settings)

  return settings
}

export function writeUserDeviceSettings(file: string, settings: UserDeviceSettings): void {
  fs.mkdirSync(path.dirname(file), { recursive: true })
  fs.writeFileSync(file, JSON.stringify(settings, null, 2), 'utf8')
}
