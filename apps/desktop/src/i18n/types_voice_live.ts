/** Live voice engines (Gemini Live picker rows, iOS audio unlock and resume, Gemini key onboarding). */
export interface VoiceLiveCopy {
  engineGemini: string
  engineGeminiShort: string
  engineGeminiNeedsKey: string
  tapToResume: string
  tapToResumeHint: string
  interrupt: string
  speakerBargeIn: string
  speakerBargeInHint: string
  insecureContext: string
  noAudioContext: string
  noMediaDevices: string
  wakePauseFailed: string
  sessionLost: string
  geminiKeyReady: string
  geminiKeyMissing: string
  addGeminiKey: string
  geminiEngineUnsupported: string
}

/** `notifications.voice`: voice-mode errors and live-session notices. */
export interface VoiceNoticeCopy {
    configureSpeechToText: string
    couldNotStartSession: string
    microphoneAccessDenied: string
    microphoneConstraintsUnsupported: string
    microphoneFailed: string
    microphoneInUse: string
    microphoneNeedsHttps: string
    microphonePermissionDenied: string
    microphoneStartFailed: string
    microphoneUnsupported: string
    noMicrophone: string
    noSpeechDetected: string
    playbackFailed: string
    recordingFailed: string
    sayStopToEnd: (phrase: string) => string
    transcriptionFailed: string
    transcriptionUnavailable: string
    tryRecordingAgain: string
    unavailable: string
    liveEnded: string
    liveEndedConnectionLost: string
    liveEndedClosed: string
    liveError: string
    liveDelegationFailed: string
    liveUnavailable: (reason: string) => string
}
