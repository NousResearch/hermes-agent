import type { AnyGatewayEvent } from '@hermes/shared/gateway-types'

import { reportSettledCard } from './cardPrompt.js'
import { handleVoiceCapture } from './voicePartialStore.js'

export function handleSideEvent(
  ev: AnyGatewayEvent,
  voice: Parameters<typeof handleVoiceCapture>[1],
  sys: (text: string) => void
): boolean {
  if (ev.type === 'card.update') {
    reportSettledCard(ev.payload, sys)

    return true
  }

  return handleVoiceCapture(ev, voice)
}
