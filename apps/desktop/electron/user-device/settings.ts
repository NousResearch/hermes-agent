// Desktop and Light may share userData, but never their device ids or consent.
// Older per-agent Ask / Always settings are not answers to Desktop's first-use question.
import crypto from 'node:crypto'
import fs from 'node:fs'
import path from 'node:path'

import { savedUserDeviceMode, type UserDeviceMode, type UserDevicePolicy } from '../../../shared/src/user-device'
import type { RegistryConnection } from '../connection-registry'

import { userDeviceTargetKey } from './target'

export interface UserDeviceSettings {
  agents: Record<string, UserDeviceMode>
  deviceId: string
  /** Desktop only, saved only as `false`: remote agents may not ask to use this computer. */
  mayAsk?: boolean
  targets?: Record<string, string>
}

// Registry ids are recycled and the shared list can change while Desktop is closed.
export function deviceTarget(row: RegistryConnection): string {
  return crypto.createHash('sha256').update(userDeviceTargetKey(row)).digest('hex')
}

export const USER_DEVICE_SETTINGS_FILE = 'user-device.json'
export const LIGHT_USER_DEVICE_SETTINGS_FILE = 'user-device-light.json'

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

    return (
      Array.isArray(parsed) &&
      parsed.length === 2 &&
      parsed.every(part => typeof part === 'string' && part) &&
      JSON.stringify(parsed) === key
    )
  } catch {
    return false
  }
}

function readAgents(raw: unknown, defaultMode: UserDevicePolicy['defaultMode']): Record<string, UserDeviceMode> {
  if (!raw || typeof raw !== 'object') {
    return {}
  }

  return Object.fromEntries(
    Object.entries(raw).flatMap(([key, value]) => {
      const mode = savedUserDeviceMode(value)

      return isAgentKey(key) && mode && mode !== defaultMode ? [[key, mode]] : []
    })
  )
}

/** The saved settings; mints and saves a device id the first time one is missing. */
export function readUserDeviceSettings(file: string, defaultMode: UserDevicePolicy['defaultMode']): UserDeviceSettings {
  const raw = readRaw(file)
  const saved = typeof raw.deviceId === 'string' && /^[a-z0-9-]{8,64}$/.test(raw.deviceId) ? raw.deviceId : ''

  const agents = !saved && defaultMode === 'off' ? {} : readAgents(raw.agents, defaultMode)
  const asking = raw.mayAsk === false ? { mayAsk: false } : {}

  if (saved) {
    const targets = raw.targets && typeof raw.targets === 'object' ? (raw.targets as Record<string, string>) : {}

    return { agents, deviceId: saved, ...asking, ...(defaultMode === 'off' ? { targets } : {}) }
  }

  const settings = { agents, deviceId: crypto.randomUUID(), ...asking }

  writeUserDeviceSettings(file, settings)

  return settings
}

export function writeUserDeviceSettings(file: string, settings: UserDeviceSettings): void {
  fs.mkdirSync(path.dirname(file), { recursive: true })
  fs.writeFileSync(file, JSON.stringify(settings, null, 2), 'utf8')
}
