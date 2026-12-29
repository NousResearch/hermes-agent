/**
 * The first-use cards waiting in chats: a remote agent not asked yet reaching for this computer
 * (store/user-device.ts parks and answers them). Its own module so the blocking-prompt checks
 * (store/prompts.ts) can read it without loading the bridge.
 */
import type { DeviceAuthorizeRequestParams, UserDeviceAgent } from '@hermes/shared'
import { atom } from 'nanostores'

export interface DeviceConsentRequest {
  /** The agent asking: the answer is saved for it alone. */
  agent: UserDeviceAgent
  /** `userDeviceTargetKey` of the saved gateway that asked: Light saves Allow for that gateway only. */
  targetKey?: string
  params: DeviceAuthorizeRequestParams
  requestId: string
  sessionId: string
  summary: string
  /** Clears the chat's needs-input mark once the card is gone. */
  settled: () => void
  /**
   * True once the request was withdrawn or its chat stopped (a stopped chat's request is declined by
   * this check): the answer must never hand that chat a grant.
   */
  gone: () => boolean
}

export const $deviceConsents = atom<DeviceConsentRequest[]>([])

/**
 * Drop the cards of *sessionId* (every card when undefined) whose requests can no longer be answered: the
 * chat was stopped or closed, or its gateway restarted and lost them. Nothing is saved.
 */
export function dropDeviceConsents(sessionId?: null | string): void {
  const current = $deviceConsents.get()
  const dropped = current.filter(card => sessionId === undefined || card.sessionId === (sessionId ?? ''))

  if (dropped.length) {
    $deviceConsents.set(current.filter(card => !dropped.includes(card)))
    dropped.forEach(card => card.settled())
  }
}
