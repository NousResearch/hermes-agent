import { atom } from 'nanostores'

export type WakeIndicatorState = 'capturing' | 'detected' | 'hidden'

export type WakeIndicatorVoiceStatus = 'blocked' | 'idle' | 'listening' | 'speaking' | 'thinking' | 'transcribing'

let wakeStartedConversation = false
let voiceConversationStarted = false
let lastState: WakeIndicatorState = 'hidden'

function pushState(state: WakeIndicatorState): void {
  if (state === lastState) {
    return
  }

  lastState = state
  window.hermesDesktop?.wakeIndicator?.setState(state)
}

/** How many wake detections this window has seen. A counter, not a mirror of any listener state:
 *  surfaces that only want to report the event (the Portal composer's metrics) subscribe to edges. */
export const $wakeDetectedCount = atom(0)

export function activateWakeIndicator(): void {
  wakeStartedConversation = true
  voiceConversationStarted = false
  $wakeDetectedCount.set($wakeDetectedCount.get() + 1)
  pushState('detected')
}

export function syncWakeIndicatorWithVoice(active: boolean, status: WakeIndicatorVoiceStatus): boolean {
  if (!wakeStartedConversation) {
    return false
  }

  if (!active && !voiceConversationStarted) {
    return false
  }

  if (!active) {
    wakeStartedConversation = false
    voiceConversationStarted = false
    pushState('hidden')

    return true
  }

  voiceConversationStarted = true
  pushState(status === 'listening' ? 'capturing' : 'detected')

  return true
}

export function clearWakeIndicator(): void {
  if (!wakeStartedConversation && lastState === 'hidden') {
    return
  }

  wakeStartedConversation = false
  voiceConversationStarted = false
  pushState('hidden')
}
