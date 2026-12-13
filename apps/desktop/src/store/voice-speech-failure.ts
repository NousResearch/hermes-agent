import { atom } from 'nanostores'

/** Why the current voice conversation's replies are not being spoken. */
export interface VoiceSpeechFailure {
  /** Display name of the TTS provider that failed, when known. */
  provider: null | string
  /** `key`: the provider rejected the credentials (HTTP 401/403); `other`: anything else. */
  reason: 'key' | 'other'
  detail: string
}

/** Set by any TTS rung that fails during a voice turn; cleared once reply audio plays again. */
export const $voiceSpeechFailure = atom<null | VoiceSpeechFailure>(null)
