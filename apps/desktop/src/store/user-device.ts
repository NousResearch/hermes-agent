/**
 * "Execution on this computer" in the renderer: each agent's setting as Electron
 * main reports it, the declaration each remote connection sends, and the
 * first-use card.
 *
 * An unset agent is offered this computer like an On one; its first
 * `device.authorize` parks a card in its chat (Allow saves On, Don't allow saves
 * Off, which withdraws the computer from that agent). Main is the authority
 * (electron/user-device/): it persists the answers, mints every grant and refuses
 * `device.exec` without one. After the answer, whether a command runs is the
 * backend's command approvals, as for any other. The Webapp has no bridge, so it
 * never declares.
 */

import {
  agentUserDeviceMode,
  DEVICE_REFUSED,
  type DeviceAuthorizeResult,
  savesUserDeviceAnswer,
  type UserDeviceAgent,
  userDeviceDeclaration,
  type UserDeviceDescriptor,
  type UserDeviceMode,
  type UserDeviceState
} from '@hermes/shared'
import { atom } from 'nanostores'

import { hostHas } from '@/lib/host-capabilities'

import type { UserDeviceBridge } from '../../electron/user-device/bridge-types'
import {
  DEVICE_PORTAL_AGENT_CHANGED,
  DEVICE_TARGET_CHANGED,
  userDeviceTargetKey
} from '../../electron/user-device/target'

import { $deviceConsents, type DeviceConsentRequest } from './device-consents'
import { failServerRequest, respondToServerRequest } from './server-requests'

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

  if (!previous) {
    return
  }

  const answered = JSON.stringify(previous.agents) !== JSON.stringify(state.agents)

  // A tool downloaded or removed changes what this computer offers without touching any setting.
  if (answered || JSON.stringify(previous.descriptor) !== JSON.stringify(state.descriptor)) {
    redeclareAll()
  }

  if (answered) {
    settleAnswered()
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

/** The digest of a saved gateway as main computes it: what the user was shown when they turned an agent On. */
export async function shownDeviceTarget(row: Parameters<typeof userDeviceTargetKey>[0]): Promise<string> {
  const digest = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(userDeviceTargetKey(row)))

  return Array.from(new Uint8Array(digest), byte => byte.toString(16).padStart(2, '0')).join('')
}

/** One agent's setting; every other agent keeps its own. Light saves On only for the gateway *target* names. */
export async function setUserDeviceMode(agent: UserDeviceAgent, mode: UserDeviceMode, target?: string): Promise<void> {
  const bridge = userDeviceBridge()

  if (!bridge) {
    return
  }

  await loadUserDevice()
  await adoptReply(() => (target ? bridge.setMode(agent, mode, target) : bridge.setMode(agent, mode)))
}

/**
 * Send only this connection's profile settings. Main independently enforces each request.
 */
export async function deviceDeclaration(connectionId: null | string): Promise<null | UserDeviceDescriptor> {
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

// The first-use card: an agent not asked yet reaching for this computer.

export { $deviceConsents, type DeviceConsentRequest }

export function parkDeviceConsent(request: DeviceConsentRequest): void {
  $deviceConsents.set([...$deviceConsents.get().filter(item => item.requestId !== request.requestId), request])
}

/** Drop a card whose request was withdrawn; nothing is saved. True when there was one. */
export function clearDeviceConsent(requestId: string): boolean {
  const current = $deviceConsents.get()
  const card = current.find(item => item.requestId === requestId)

  if (card) {
    $deviceConsents.set(current.filter(item => item !== card))
    card.settled()
  }

  return Boolean(card)
}

/**
 * Answer the request: a grant from main when *allowed*, else the Off refusal the agent reads. A chat stopped
 * (or a request withdrawn) while main was minting never receives the grant, which is given back. A reply
 * that could not be sent (socket dropped) leaves the request open: the reconnect replays it, and main then
 * answers it from the setting just saved (a backend that names no agent asks again).
 */
async function answer(card: DeviceConsentRequest, allowed: boolean): Promise<void> {
  const bridge = userDeviceBridge()
  let result: DeviceAuthorizeResult = { denied: true, reason: 'off' }

  if (card.gone()) {
    return
  }

  if (allowed && bridge) {
    const granted = await bridge
      .authorize(card.params, card.agent, true)
      .catch((error: unknown) => ({ code: DEVICE_REFUSED, message: String(error), ok: false }) as const)

    if (card.gone()) {
      if (granted.ok && granted.result.grant) {
        // `profile` names the agent the grant was minted for: main releases only that agent's grant.
        const { device_id, profile, session_id } = card.params

        void bridge.release({ device_id, grant: granted.result.grant, profile, session_id }, card.agent)
      }

      return
    }

    if (!granted.ok) {
      // Nobody said no: the agent hears what went wrong here, as when main refuses it without a card.
      failServerRequest(card.requestId, granted.code, granted.message)

      return
    }

    result = granted.result
  }

  respondToServerRequest(card.requestId, { ...result }) // forgets the request once sent
}

/**
 * An answer (on a card, on the agent's page, or in another window) settles every open card of an agent that
 * now has one: each is answered by that agent's saved setting.
 */
function settleAnswered() {
  const state = $userDevice.get()

  if (!state) {
    return
  }

  const settled = $deviceConsents.get().filter(request => agentUserDeviceMode(state, request.agent) !== 'unset')

  if (!settled.length) {
    return
  }

  $deviceConsents.set($deviceConsents.get().filter(request => !settled.includes(request)))

  for (const card of settled) {
    card.settled()
    void answer(card, agentUserDeviceMode(state, card.agent) === 'on').catch(() => undefined)
  }
}

/**
 * The user's answer on a card. A named agent's answer is saved (On or Off), which settles every open card of
 * that agent; one that is not kept (`savesUserDeviceAnswer`) is answered for this request alone.
 */
export async function answerDeviceConsent(card: DeviceConsentRequest, allowed: boolean): Promise<void> {
  if (savesUserDeviceAnswer($userDevice.get() ?? {}, card.agent)) {
    try {
      await setUserDeviceMode(card.agent, allowed ? 'on' : 'off', allowed ? card.agent.target : undefined)
    } catch (error) {
      // The gateway or Portal agent it was shown for is not the saved one any more: nothing on this card can be allowed.
      const reason = [DEVICE_TARGET_CHANGED, DEVICE_PORTAL_AGENT_CHANGED].find(text => String(error).endsWith(text))

      if (reason && clearDeviceConsent(card.requestId)) {
        failServerRequest(card.requestId, DEVICE_REFUSED, reason)
      }

      throw error
    }

    settleAnswered() // already saved that way (no change to broadcast): still answer this card

    return
  }

  if (clearDeviceConsent(card.requestId)) {
    await answer(card, allowed)
  }
}
