import type { MeetCopy } from './types_meet'

export const enMeet: MeetCopy = {
  menuItem: 'Meeting notes…',
  title: 'Meeting notes',
  description:
    'Bot-free notes for a conversation in the room. Nothing is captured, installed or sent until you start, and notes are never sent automatically.',
  modesHeading: 'Ways to take notes',
  modes: {
    typedNotes: 'Typed notes',
    localMic: 'Microphone recording, kept in memory on this device',
    localCall: 'Online call audio',
    cloudTranscription: 'Cloud transcription',
    joiningBot: 'Meeting bot'
  },
  destination: {
    thisDevice: 'Stays on this device',
    externalService: 'Sent to an external service',
    meetingParticipants: 'Joins the meeting as a visible participant'
  },
  permission: {
    microphone: 'Microphone',
    systemAudio: 'System audio',
    meetingAdmission: 'Admission to the meeting',
    externalAccount: 'External account'
  },
  permissionsNone: 'No permissions needed',
  providerLabel: name => `Uses ${name}`,
  reason: {
    noLocalRecorder: 'Off: Hermes has no on-device meeting recorder yet',
    noCallCapturePlugin: 'Off: no installed plugin captures call audio',
    callCaptureInPlugin: name => `Start it from ${name}`,
    cloudOffByDefault: 'Off: cloud transcription is never started from here',
    botOffByDefault: 'Off: no bot joins your meetings from here'
  },
  settingHeading: 'Where is everyone?',
  settingInRoom: 'Everyone is here in the room',
  settingRemote: 'Someone joins remotely',
  settingUnsure: 'Not sure',
  consentLabel: 'Everyone present has agreed to notes being taken',
  recordingConsentLabel: 'Everyone present has agreed to audio recording and note-taking',
  refusal: {
    notInRoom: 'Only in-person notes start here. Nothing starts for remote or unclear setups.',
    noConsent: 'Confirm that everyone agreed before starting.',
    modeUnavailable: 'This way of taking notes is unavailable.',
    ownerChanged: 'The agent changed since you confirmed. Confirm again.',
    providerChanged: 'The transcription provider changed since you confirmed. Confirm again.',
    audioNotReady: 'Finish the audio check before recording.'
  },
  testMic: 'Test microphone',
  micWorksRecordingOff: reason => `Your microphone works. Recording stays off — ${reason}`,
  start: 'Start notes',
  notesHeading: 'Notes',
  notesPlaceholder: 'Type notes here. They stay on this device.',
  notesUnsent: 'Not sent anywhere. Copy them when you are ready.',
  copyNotes: 'Copy notes',
  discardNotes: 'Discard notes',
  ownerLocked: owner => `These notes belong to the ${owner} agent. Switch back to it to see them.`,
  routeMismatch: agent =>
    `This chat belongs to the ${agent} agent, which is not this window's active agent. Meeting notes stay off here: open them from a chat with the active agent, or switch to ${agent} first.`,
  startRecording: 'Start recording and notes',
  recording: {
    heading: 'Microphone recording',
    destination: 'Destination: memory on this device only. Not transcribed, not uploaded, not sent to any model.',
    state: {
      starting: 'Starting…',
      recording: 'Recording',
      paused: 'Paused',
      stopped: 'Stopped',
      failed: 'Failed'
    },
    pause: 'Pause',
    resume: 'Resume',
    stop: 'Stop',
    discard: 'Discard recording',
    playback: 'Recording playback',
    receipt: (duration, size) => `Recorded ${duration} of microphone audio (${size}), held in memory on this device. Not transcribed. Pending uploads: 0.`,
    stopCause: {
      user: 'Stopped by you.',
      hidden: 'Stopped because the window was hidden.',
      sleep: 'Stopped because the computer slept or locked.',
      ownerChanged: 'Stopped because the agent or connection changed.',
      disconnected: 'Stopped because the connection to Hermes dropped.',
      deviceEnded: 'Stopped because the microphone was disconnected.',
      limit: 'Stopped at the in-memory size or length limit.',
      silence: 'Stopped after a long silence.',
      failed: 'Recording failed. Nothing was kept.'
    },
    dismissWarning: 'Closing Meeting notes discards this recording. Nothing is saved.',
    discardedNotice: 'The recording was discarded when Meeting notes closed. Nothing was saved or sent.',
    ownerLocked: profile => `This recording belongs to the ${profile} agent on another connection. Switch back to it to see it.`
  }
}
