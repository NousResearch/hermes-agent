// Meeting audio readiness card (`app/meet/audio-readiness-panel.tsx`): mic level
// check, remote (system) audio route and the overall go/no-go line.
export interface MeetingAudioReadinessCopy {
  /** Card heading. */
  title: string
  /** Mode labels shown in the summary line. */
  modeOnline: string
  modeInPerson: string

  /** Source row labels. */
  micLabel: string
  systemLabel: string

  /** Mic row states. */
  micIdle: string
  micRequesting: string
  micMeasuring: string
  micHeard: string
  micSilent: string
  micDenied: string
  micNoDevice: string
  micInUse: string
  micUnsupported: string
  micPermissionTimeout: string
  micInterrupted: string
  micError: string

  /** System (remote participant) audio row states. */
  systemUnknown: string
  systemUnavailable: string
  systemDenied: string
  systemVerified: string

  /** Overall verdicts. */
  overallReady: string
  overallChecking: string
  overallNeedsMicCheck: string
  overallMicUnavailable: string
  overallRemoteAudioUnavailable: string
  overallNeedsConfirmation: string

  /** Actions. */
  testMic: string
  retestMic: string
  cancelTest: string
  dismiss: string

  /** In-person mic-only confirmation checkbox. */
  confirmMicOnly: string

  /** Privacy note under the test button. */
  privacyNote: string
  /** Accessible label for the live level bar. */
  levelLabel: string
}
