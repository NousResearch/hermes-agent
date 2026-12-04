// Desktop binding of the shared stop-word matcher (`@hermes/shared`
// voice-stop-word): the same matcher, reading this window's configured
// `voice.stop_phrases`.

import {
  interceptsTypedVoiceStop as sharedInterceptsTypedVoiceStop,
  isVoiceStopCommand as sharedIsVoiceStopCommand
} from '@hermes/shared'

import { $voiceStopPhraseConfig, type VoiceStopPhraseConfig } from '@/store/voice-prefs'

export function isVoiceStopCommand(
  transcript: string,
  config: VoiceStopPhraseConfig = $voiceStopPhraseConfig.get()
): boolean {
  return sharedIsVoiceStopCommand(transcript, config)
}

export function interceptsTypedVoiceStop(conversationActive: boolean, text: string, attachmentCount = 0): boolean {
  return sharedInterceptsTypedVoiceStop(conversationActive, text, attachmentCount, $voiceStopPhraseConfig.get())
}
