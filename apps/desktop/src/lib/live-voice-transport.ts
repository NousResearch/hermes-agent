import type { OwnerScope } from '@/api/client'

import { GeminiLiveSession } from './gemini-live'
import type { PrimedLiveAudio } from './live-audio'
import { type LiveVoiceEngine, type LiveVoiceTransport, type VoiceLiveHandlers, VoiceLiveSession } from './voice-live'

/**
 * Engine → transport constructor for the full-duplex voice chat.
 *
 * Kept apart from `voice-live.ts` so a hook test that mocks `@/lib/voice-live`
 * still replaces `VoiceLiveSession` here, and so GPT-Live's module never
 * imports the Gemini one.
 */

export interface LiveTransportDeps {
  /** Audio primed inside the click (iOS needs the unlock and mic request in the gesture). */
  primed?: PrimedLiveAudio | null
  /** Gemini only: whether the user's voice may interrupt a reply played on the speaker. */
  speakerBargeIn?: boolean
}

type LiveTransportFactory = (
  handlers: VoiceLiveHandlers,
  owner: null | OwnerScope,
  deps: LiveTransportDeps
) => LiveVoiceTransport

const TRANSPORTS: Record<LiveVoiceEngine, LiveTransportFactory> = {
  'gemini-live': (handlers, owner, deps) => new GeminiLiveSession(handlers, owner, deps),
  'gpt-live': (handlers, owner) => new VoiceLiveSession(handlers, owner)
}

export function createLiveVoiceTransport(
  engine: LiveVoiceEngine,
  handlers: VoiceLiveHandlers,
  owner: null | OwnerScope,
  deps: LiveTransportDeps = {}
): LiveVoiceTransport {
  return TRANSPORTS[engine](handlers, owner, deps)
}
