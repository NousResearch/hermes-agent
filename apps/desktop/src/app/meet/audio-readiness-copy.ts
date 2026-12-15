// English copy for the meeting audio readiness card. The card takes a typed
// `copy` prop so the Meet UI that mounts it localizes from its own catalog;
// these strings are the fallback and the reference for translators. Every key
// is listed in AUDIO_READINESS_COPY_KEYS so a parent catalog can be checked
// for completeness without importing React.

export interface AudioReadinessCopy {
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

export const AUDIO_READINESS_COPY_EN: AudioReadinessCopy = {
  title: 'Meeting audio check',
  modeOnline: 'Online call',
  modeInPerson: 'In-person notes',

  micLabel: 'Your microphone',
  systemLabel: 'Other participants (system audio)',

  micIdle: 'Not tested yet',
  micRequesting: 'Waiting for microphone permission…',
  micMeasuring: 'Listening for a few seconds — say something',
  micHeard: 'Microphone is picking up sound',
  micSilent: 'No sound detected. Check the input device or mute switch.',
  micDenied: 'Microphone permission was denied',
  micNoDevice: 'No microphone found',
  micInUse: 'Another app is using the microphone',
  micUnsupported: 'Microphone access is not available here',
  micPermissionTimeout: 'No answer to the permission prompt. Test again when ready.',
  micInterrupted: 'Test stopped before it finished',
  micError: 'Microphone test failed',

  systemUnknown: 'No capture route can confirm remote audio',
  systemUnavailable: 'Remote audio unavailable',
  systemDenied: 'System audio permission was denied',
  systemVerified: 'Remote audio confirmed by the capture route',

  overallReady: 'Ready to capture',
  overallChecking: 'Checking…',
  overallNeedsMicCheck: 'Test your microphone before capturing',
  overallMicUnavailable: 'Microphone unavailable',
  overallRemoteAudioUnavailable:
    'Not ready: only your side would be captured. Remote participants cannot be heard by any available route.',
  overallNeedsConfirmation: 'Confirm microphone-only capture to continue',

  testMic: 'Test microphone',
  retestMic: 'Test again',
  cancelTest: 'Stop test',
  dismiss: 'Close',

  confirmMicOnly: 'Capture from my microphone only (everyone is in the room)',

  privacyNote: 'The test only measures volume for a few seconds. Nothing is recorded, saved or uploaded.',
  levelLabel: 'Microphone level'
}

export const AUDIO_READINESS_COPY_KEYS = Object.keys(AUDIO_READINESS_COPY_EN) as (keyof AudioReadinessCopy)[]

export function resolveAudioReadinessCopy(copy?: Partial<AudioReadinessCopy>): AudioReadinessCopy {
  return copy ? { ...AUDIO_READINESS_COPY_EN, ...copy } : AUDIO_READINESS_COPY_EN
}
