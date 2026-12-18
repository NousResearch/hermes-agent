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
