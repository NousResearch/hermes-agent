/** Words said aloud to a voice chat, marked by the surface that heard them: `voice_aside` on
 *  `session.steer`, `session.redirect` and `prompt.submit` (agent/voice_turn_route.py). The backend
 *  never infers it from the turn the words land in. `live`: a live voice (GPT-Live, Grok, Gemini Live)
 *  already answered the user aloud. `chained`: standard Voice Chat, where Hermes still owes the spoken
 *  answer. The row the words become shows them plainly and carries `display_metadata.voice_aside`. */
export type VoiceAsideMode = 'chained' | 'live'

export interface VoiceAside {
  mode: VoiceAsideMode
  spoken: true
}

export const spokenAside = (mode: VoiceAsideMode): VoiceAside => ({ mode, spoken: true })
