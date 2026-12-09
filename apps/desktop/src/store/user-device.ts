/**
 * "Execution on this computer" in the renderer: the setting as Electron main
 * reports it, the declaration each remote connection sends, and the consent
 * cards `device.authorize` parks in Ask mode.
 *
 * Main is the authority (electron/user-device/): it persists the mode, mints
 * every grant and refuses `device.exec` without one. The renderer only relays
 * the four `device.*` requests and asks main for a grant after the user
 * allows a card. The Webapp has no bridge, so it never declares.
 */

import {
  type DeviceAuthorizeResult,
  type DeviceGrantScope,
  type UserDeviceDeclaration,
  userDeviceDeclaration,
  type UserDeviceMode,
  type UserDeviceState
} from '@hermes/shared'
import { atom } from 'nanostores'

import { hostHas } from '@/lib/host-capabilities'

import type { UserDeviceBridge } from '../../electron/user-device/bridge-types'

import { respondToServerRequest } from './server-requests'

export const $userDevice = atom<UserDeviceState | null>(null)

export function userDeviceBridge(): UserDeviceBridge | undefined {
  return hostHas('userDeviceExecution') ? window.hermesDesktop?.userDevice : undefined
}

interface DeviceDeclarer {
  redeclareDevice: () => void
}

const declarers = new Set<WeakRef<DeviceDeclarer>>()
let loading: null | Promise<null | UserDeviceState> = null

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

  if (previous && previous.mode !== state.mode) {
    redeclareAll()

    if (state.mode === 'off') {
      denyAllConsents('off')
    }
  }
}

/** The setting, read once from main and then kept current by its change broadcast. */
export function loadUserDevice(): Promise<null | UserDeviceState> {
  const bridge = userDeviceBridge()

  if (!bridge) {
    return Promise.resolve(null)
  }

  loading ??= bridge.state().then(
    state => {
      bridge.onChanged(adopt)
      $userDevice.set(state)

      return state
    },
    () => {
      loading = null

      return null
    }
  )

  return loading.then(() => $userDevice.get())
}

export async function setUserDeviceMode(mode: UserDeviceMode): Promise<void> {
  const bridge = userDeviceBridge()

  if (bridge) {
    await loadUserDevice()
    adopt(await bridge.setMode(mode))
  }
}

/**
 * What a connection to another machine declares: the descriptor while the setting is on; while Off
 * only the install id and `off`, so a backend that (re)connects reports "turned off" rather than "not
 * connected" and learns nothing about the computer. Main still refuses every request while Off. Null
 * only when there is no bridge to declare.
 */
export async function deviceDeclaration(): Promise<null | UserDeviceDeclaration> {
  const state = await loadUserDevice()

  return state ? userDeviceDeclaration(state) : null
}

/** A connection that declares; a setting change re-declares on every live one. */
export function registerDeviceDeclarer(declarer: DeviceDeclarer): void {
  declarers.add(new WeakRef(declarer))
}

export function isThisDevice(deviceId: unknown): boolean {
  const state = $userDevice.get()

  return Boolean(state && state.descriptor.device_id === deviceId)
}

// Consent cards (Ask every time).

export interface DeviceConsentRequest {
  requestId: string
  sessionId: string
  tool: string
  summary: string
  detail: string
  toolCallId: null | string
}

export type DeviceConsentChoice = 'deny' | DeviceGrantScope

export const $deviceConsents = atom<DeviceConsentRequest[]>([])

export function parkDeviceConsent(request: DeviceConsentRequest): void {
  $deviceConsents.set([...$deviceConsents.get().filter(item => item.requestId !== request.requestId), request])
}

export function clearDeviceConsent(requestId: string): boolean {
  const current = $deviceConsents.get()
  const next = current.filter(item => item.requestId !== requestId)

  $deviceConsents.set(next)

  return next.length !== current.length
}

function denyAllConsents(reason: string) {
  for (const request of $deviceConsents.get()) {
    respondToServerRequest(request.requestId, { denied: true, reason })
  }

  $deviceConsents.set([])
}

/** Answer a card: Deny, or ask main to mint a grant and hand it to the agent. False when nothing was sent. */
export async function answerDeviceConsent(
  request: DeviceConsentRequest,
  choice: DeviceConsentChoice
): Promise<boolean> {
  const bridge = userDeviceBridge()
  let result: DeviceAuthorizeResult = { denied: true, reason: 'user' }

  if (choice !== 'deny' && bridge) {
    const answer = await bridge.grant(request.sessionId, choice)

    result = answer.ok ? answer.result : { denied: true, reason: answer.message }
  }

  const sent = respondToServerRequest(request.requestId, { ...result })

  if (sent) {
    clearDeviceConsent(request.requestId)
  }

  return sent
}
