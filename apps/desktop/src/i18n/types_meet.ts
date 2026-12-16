/** Meet menu: bot-free, consent-first in-person meeting notes. */
export interface MeetCopy {
  menuItem: string
  title: string
  description: string
  modesHeading: string
  modes: {
    typedNotes: string
    localMic: string
    localCall: string
    cloudTranscription: string
    joiningBot: string
  }
  destination: {
    thisDevice: string
    externalService: string
    meetingParticipants: string
  }
  permission: {
    microphone: string
    systemAudio: string
    meetingAdmission: string
    externalAccount: string
  }
  permissionsNone: string
  providerLabel: (name: string) => string
  reason: {
    noLocalRecorder: string
    noCallCapturePlugin: string
    callCaptureInPlugin: (name: string) => string
    cloudOffByDefault: string
    botOffByDefault: string
  }
  settingHeading: string
  settingInRoom: string
  settingRemote: string
  settingUnsure: string
  consentLabel: string
  recordingConsentLabel: string
  refusal: {
    notInRoom: string
    noConsent: string
    modeUnavailable: string
    ownerChanged: string
    providerChanged: string
    audioNotReady: string
  }
  testMic: string
  micWorksRecordingOff: (reason: string) => string
  start: string
  notesHeading: string
  notesPlaceholder: string
  notesUnsent: string
  copyNotes: string
  discardNotes: string
  ownerLocked: (owner: string) => string
  /** The composer's chat belongs to another agent/connection than the window's: fail closed. */
  routeMismatch: (agent: string) => string
  /** Start label when the in-memory mic recording starts alongside notes. */
  startRecording: string
  /** In-memory mic recording card (never transcribed, never uploaded). */
  recording: {
    heading: string
    destination: string
    state: { starting: string; recording: string; paused: string; stopped: string; failed: string }
    pause: string
    resume: string
    stop: string
    discard: string
    playback: string
    receipt: (duration: string, size: string) => string
    stopCause: {
      user: string
      hidden: string
      sleep: string
      ownerChanged: string
      disconnected: string
      deviceEnded: string
      limit: string
      silence: string
      failed: string
    }
    dismissWarning: string
    discardedNotice: string
    ownerLocked: (profile: string) => string
    /** Opt-in quiet warning + auto-stop (chosen before Start, off by default). */
    quiet: {
      /** Checkbox label; the stop time is picked next to it. */
      toggle: string
      stopAfterLabel: string
      minutes: (minutes: number) => string
      /** Only this microphone's level; never claims anything about other people or call audio. */
      explain: string
      /** Card line for a take started with it on. */
      active: (stopMinutes: number) => string
      warning: (stopIn: string) => string
      keepRecording: string
      unavailable: string
      stopped: (stopMinutes: number) => string
    }
  }
  /** Opt-in local reminder when a meeting/calendar plugin reports a call starting (WORK-039). */
  reminder: {
    optIn: string
    optInDetail: string
    titled: (title: string) => string
    untitled: string
    detail: (source: string) => string
    openNotes: string
    decline: string
    /** Opted in, but the gateway lacks the delivery subscription (older Hermes). */
    unsupported: string
    /** Opted in, but the gateway refused the subscription; retried on reconnect. */
    failed: string
  }
}
