import { atom } from 'nanostores'

// "Hand off to <platform>" from a session menu (sidebar row, tab, chat header).
//
// The handoff itself — queue `handoff.request`, poll `handoff.state`, announce
// the result — lives in usePromptActions' `handoffSession`, the same function
// `/handoff <platform>` runs. A menu is rendered far from that hook, so it
// drops its intent here and the app controller (ContribWiring) consumes it
// once, exactly like `$newProjectSessionRequest`.
export interface SessionHandoffRequest {
  /** Destination platform id as the backend completes it (e.g. `telegram`). */
  platform: string
  /** The STORED session id the menu was opened on (not a runtime id). */
  sessionId: string
}

export const $sessionHandoffRequest = atom<SessionHandoffRequest | null>(null)

export function requestSessionHandoff(request: SessionHandoffRequest): void {
  $sessionHandoffRequest.set(request)
}
