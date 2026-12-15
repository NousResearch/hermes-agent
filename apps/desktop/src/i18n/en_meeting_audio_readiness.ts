import type { MeetingAudioReadinessCopy } from './types_meeting_audio_readiness'

export const enMeetingAudioReadiness: MeetingAudioReadinessCopy = {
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
