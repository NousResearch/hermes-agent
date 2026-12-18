import type { OwnerScope } from '@/api/client'

import type { LiveEngineMode, LiveHistoryMessage, VoiceLiveHandlers, VoiceLiveTransport } from './voice-live'
import { prewarmLiveGrant } from './voice-live-grant'

/**
 * The live voice engines the renderer can mount, by `voice.voice_chat_mode`.
 *
 * One row per vendor adapter; every adapter implements `VoiceLiveTransport`,
 * so the conversation hook (`use-voice-live-conversation.ts`) drives GPT-Live,
 * Grok Voice and Gemini Live through the same delegation plumbing. Mirrors
 * `speech/voice/live_engines.py::LIVE_ENGINES`.
 *
 * Each engine implementation is loaded on demand inside `create()` so cold boot
 * never downloads/parses WebRTC or realtime WebSocket PCM streaming code.
 */

interface LiveEngine {
  create: (handlers: VoiceLiveHandlers, owner: null | OwnerScope) => Promise<VoiceLiveTransport> | VoiceLiveTransport
  /** Mint the session grant ahead of the call; absent when the session cannot be made early. */
  prewarm?: (owner: null | OwnerScope, history: LiveHistoryMessage[]) => void
}

export const LIVE_ENGINES: Record<LiveEngineMode, LiveEngine> = {
  'elevenlabs-live': {
    create: async (handlers, owner) => {
      const { RealtimeSocketLiveSession } = await import('./realtime-socket-live')

      return new RealtimeSocketLiveSession('elevenlabs-live', handlers, owner)
    },
    prewarm: (owner, history) => prewarmLiveGrant('elevenlabs-live', owner, history)
  },
  'gemini-live': {
    create: async (handlers, owner) => {
      const { GeminiLiveSession } = await import('./gemini-live')

      return new GeminiLiveSession(handlers, owner)
    },
    prewarm: (owner, history) => prewarmLiveGrant('gemini-live', owner, history)
  },
  // Its session is created from the call's own WebRTC offer, and creating it starts billing.
  'gpt-live': {
    create: async (handlers, owner) => {
      const { VoiceLiveSession } = await import('./voice-live')

      return new VoiceLiveSession(handlers, owner)
    }
  },
  'grok-live': {
    create: async (handlers, owner) => {
      const { RealtimeSocketLiveSession } = await import('./realtime-socket-live')

      return new RealtimeSocketLiveSession('grok-live', handlers, owner)
    },
    prewarm: (owner, history) => prewarmLiveGrant('grok-live', owner, history)
  }
}
