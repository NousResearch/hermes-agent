// Desktop and Light may share userData, but never their device ids or consent.
// Older per-agent Ask / Always settings are not answers to the first-use question.
import crypto from 'node:crypto'
import fs from 'node:fs'
import path from 'node:path'

import { savedUserDeviceMode, type UserDeviceMode } from '../../../shared/src/user-device'
import {
  type ConnectionRegistry,
  type RegistryConnection,
  type ResolvedConnectionDescriptor,
  resolvedConnectionId
} from '../connection-registry'
import { isLightVariant } from '../install-stamp'

import { userDeviceTargetKey } from './target'

export interface UserDeviceSettings {
  agents: Record<string, UserDeviceMode>
  deviceId: string
  targets?: Record<string, string>
}

// Registry ids are recycled and the shared list can change while Desktop is closed.
export function deviceTarget(row: RegistryConnection): string {
  return crypto.createHash('sha256').update(userDeviceTargetKey(row)).digest('hex')
}

/**
 * Light: a connection descriptor names the saved gateway it was dialled for, and keeps that name while it is
 * reused, so a request on its socket is never judged by a gateway the saved connection was pointed at later.
 */
export function dialedSource(row: RegistryConnection): { connectionId: string; deviceTarget?: string } {
  const target = isLightVariant() && row.kind !== 'local' ? { deviceTarget: deviceTarget(row) } : {}

  return { connectionId: row.id, ...target }
}

/** The same for a primary dialled by address: the saved gateway it was matched to, when there is one. */
export function dialedRoute<C extends ResolvedConnectionDescriptor>(
  registry: ConnectionRegistry,
  route: { connectionId?: string },
  connection: C
): C & { connectionId?: string; deviceTarget?: string } {
  const named = route.connectionId ? { connectionId: route.connectionId } : {}

  if (!isLightVariant()) {
    return { ...connection, ...named }
  }

  const id = route.connectionId ?? resolvedConnectionId(registry, connection)
  const row = registry.connections.find(entry => entry.id === id)
  const { connectionId: _matched, ...target } = row ? dialedSource(row) : {}

  return { ...connection, ...target, ...named }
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

function readAgents(raw: unknown): Record<string, UserDeviceMode> {
  if (!raw || typeof raw !== 'object') {
    return {}
  }

  return Object.fromEntries(
    Object.entries(raw).flatMap(([key, value]) => {
      const mode = savedUserDeviceMode(value)

      return isAgentKey(key) && mode ? [[key, mode]] : []
    })
  )
}

/** The saved settings; mints and saves a device id the first time one is missing. */
export function readUserDeviceSettings(file: string, light: boolean): UserDeviceSettings {
  const raw = readRaw(file)
  const saved = typeof raw.deviceId === 'string' && /^[a-z0-9-]{8,64}$/.test(raw.deviceId) ? raw.deviceId : ''

  const agents = !saved && light ? {} : readAgents(raw.agents)

  if (saved) {
    const targets = raw.targets && typeof raw.targets === 'object' ? (raw.targets as Record<string, string>) : {}

    return { agents, deviceId: saved, ...(light ? { targets } : {}) }
  }

  const settings = { agents, deviceId: crypto.randomUUID() }

  writeUserDeviceSettings(file, settings)

  return settings
}

export function writeUserDeviceSettings(file: string, settings: UserDeviceSettings): void {
  fs.mkdirSync(path.dirname(file), { recursive: true })
  fs.writeFileSync(file, JSON.stringify(settings, null, 2), 'utf8')
}
