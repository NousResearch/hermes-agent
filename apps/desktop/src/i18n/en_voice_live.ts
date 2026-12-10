import type { VoiceLiveCopy, VoiceNoticeCopy } from './types_voice_live'

export const enVoiceLive: VoiceLiveCopy = {
  engineGemini: 'Gemini Live (full-duplex, delegates to Hermes)',
  engineGeminiShort: 'Gemini Live',
  engineGeminiNeedsKey: 'Add a Gemini API key in Tools & Keys to use Gemini Live',
  tapToResume: 'Tap to resume',
  tapToResumeHint: 'The system paused audio. Tap to resume the voice chat.',
  interrupt: 'Interrupt',
  speakerBargeIn: 'Allow speaker barge-in',
  speakerBargeInHint:
    'Let your voice interrupt replies while the speaker plays. Use headphones on phones to avoid echo.',
  insecureContext:
    'Live voice needs a secure page. Open this page over HTTPS (for example Tailscale Serve: https://<device>.<tailnet>.ts.net) or through an SSH tunnel to 127.0.0.1.',
  noAudioContext: 'This browser cannot play live audio (Web Audio is unavailable).',
  noMediaDevices: 'This browser does not expose a microphone here.',
  wakePauseFailed: 'Could not free the microphone from the wake word. Try again.',
  sessionLost: 'Gemini Live lost this conversation on its side. Tap Try again to start a new one.',
  geminiKeyReady: 'Gemini key found. Gemini Live is ready.',
  geminiKeyMissing:
    'No Gemini API key yet. Gemini Live uses GEMINI_LIVE_API_KEY, GEMINI_API_KEY or GOOGLE_API_KEY; no OpenAI key is needed.',
  addGeminiKey: 'Add Gemini key',
  geminiEngineUnsupported: 'This Hermes backend does not offer Gemini Live yet. Update Hermes to use it.'
}

/** `notifications.voice`: voice-mode errors and live-session notices. */
export const enVoiceNotices: VoiceNoticeCopy = {
    configureSpeechToText: 'Configure speech-to-text to use voice mode.',
    couldNotStartSession: 'Could not start voice session',
    microphoneAccessDenied: 'Microphone access denied.',
    microphoneConstraintsUnsupported: 'Microphone constraints are not supported by this device.',
    microphoneFailed: 'Microphone failed',
    microphoneInUse: 'Microphone is already in use by another app.',
    microphoneNeedsHttps:
      'The microphone needs a secure connection. Open the Webapp over HTTPS, or through an SSH tunnel to 127.0.0.1, to use it.',
    microphonePermissionDenied: 'Microphone permission was denied.',
    microphoneStartFailed: 'Could not start microphone recording.',
    microphoneUnsupported: 'This runtime does not support microphone recording.',
    noMicrophone: 'No microphone was found.',
    noSpeechDetected: 'No speech detected',
    playbackFailed: 'Voice playback failed',
    recordingFailed: 'Voice recording failed',
    sayStopToEnd: phrase => `Say "${phrase}" to end the voice chat.`,
    transcriptionFailed: 'Voice transcription failed',
    transcriptionUnavailable: 'Voice transcription is not available yet.',
    tryRecordingAgain: 'Try recording again.',
    unavailable: 'Voice unavailable',
    liveEnded: 'Live voice session ended',
    liveEndedConnectionLost: 'The live voice session lost its connection.',
    liveEndedClosed: 'The live voice session was closed by the service.',
    liveError: 'Live voice',
    liveDelegationFailed: 'Could not hand the request to Hermes',
    liveUnavailable: reason => `GPT-Live voice chat is not available: ${reason}. Using speech-to-text instead.`
}
