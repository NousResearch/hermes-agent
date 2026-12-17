/**
 * "Execution on this computer" in the renderer: each agent's setting as Electron
 * main reports it and the declaration each remote connection sends.
 *
 * Main is the authority (electron/user-device/): it persists the modes, mints
 * every grant and refuses `device.exec` without one. The renderer only relays
 * the four `device.*` requests; whether a command runs is the backend's command
 * approvals, as for any other. The Webapp has no bridge, so it never declares.
 */

import {
  type UserDeviceAgent,
  type UserDeviceDeclaration,
  userDeviceDeclaration,
  type UserDeviceMode,
  type UserDeviceState
} from '@hermes/shared'
import { atom } from 'nanostores'

import { hostHas } from '@/lib/host-capabilities'

import type { UserDeviceBridge } from '../../electron/user-device/bridge-types'

export const $userDevice = atom<UserDeviceState | null>(null)

export function userDeviceBridge(): UserDeviceBridge | undefined {
  return hostHas('userDeviceExecution') ? window.hermesDesktop?.userDevice : undefined
}

interface DeviceDeclarer {
  redeclareDevice: () => void
}

const declarers = new Set<WeakRef<DeviceDeclarer>>()
let loading: null | Promise<void> = null

function redeclareAll() {
  for (const ref of [...declarers]) {
    const declarer = ref.deref()

    if (declarer) {
      declarer.redeclareDevice()
    } else {
      declarers.delete(ref)
    }
  }
}

function adopt(state: UserDeviceState) {
  const previous = $userDevice.get()

  $userDevice.set(state)

  if (previous && JSON.stringify(previous.agents) !== JSON.stringify(state.agents)) {
    redeclareAll()
  }
}

// A newer broadcast (including a revoke from another window) wins over a late IPC reply.
async function adoptReply(read: () => Promise<UserDeviceState>) {
  const before = $userDevice.get()
  const state = await read()

  if ($userDevice.get() === before) {
    adopt(state)
  }
}

/** The setting, read once from main and then kept current by its change broadcast. */
export function loadUserDevice(): Promise<null | UserDeviceState> {
  const bridge = userDeviceBridge()

  if (!bridge) {
    return Promise.resolve(null)
  }

  if (!loading) {
    const unsubscribe = bridge.onChanged(adopt)

    loading = adoptReply(() => bridge.state()).catch(() => {
      unsubscribe()
      loading = null
    })
  }

  return loading.then(() => $userDevice.get())
}

/**
 * The agent was deleted (a later one under its name starts on the default) or renamed to *renamedTo*
 * (its setting follows it). Its grants and running commands end either way.
 */
export async function forgetUserDeviceAgent(agent: UserDeviceAgent, renamedTo?: string): Promise<void> {
  const bridge = userDeviceBridge()

  if (bridge) {
    await adoptReply(() => bridge.forgetAgent(agent, renamedTo))
  }
}

/** One agent's setting; every other agent keeps its own. */
export async function setUserDeviceMode(
  agent: UserDeviceAgent,
  mode: UserDeviceMode,
  targetKey?: string
): Promise<void> {
  const bridge = userDeviceBridge()

  if (!bridge) {
    return
  }

  await loadUserDevice()
  if (!targetKey) {
    return adoptReply(() => bridge.setMode(agent, mode))
  }

  const digest = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(targetKey))
  const displayedTarget = Array.from(new Uint8Array(digest), byte => byte.toString(16).padStart(2, '0')).join('')

  await adoptReply(() => bridge.setMode(agent, mode, displayedTarget))
}

/**
 * Send only this connection's profile settings. Main independently enforces each request.
 */
export async function deviceDeclaration(connectionId: null | string): Promise<null | UserDeviceDeclaration> {
  const state = await loadUserDevice()

  return state ? userDeviceDeclaration(state, connectionId) : null
}

/** A connection that declares; a setting change re-declares on every live one. */
export function registerDeviceDeclarer(declarer: DeviceDeclarer): void {
  declarers.add(new WeakRef(declarer))
}

export function isThisDevice(deviceId: unknown): boolean {
  const state = $userDevice.get()

  return Boolean(state && state.descriptor.device_id === deviceId)
}
