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
    localTranscriptionUnverified: string
    noLocalRecorder: string
    transcriptionOnGateway: string
    transcriptionHosted: string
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
}
