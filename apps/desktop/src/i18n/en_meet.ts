import type { MeetCopy } from './types_meet'

export const enMeet: MeetCopy = {
  menuItem: 'Meeting notes…',
  title: 'Meeting notes',
  description:
    'Bot-free notes for a conversation in the room. Nothing is captured, installed or sent until you start, and notes are never sent automatically.',
  modesHeading: 'Ways to take notes',
  modes: {
    typedNotes: 'Typed notes',
    localMic: 'Microphone, transcribed on this device',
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
    localTranscriptionUnverified: "Off: can't confirm transcription stays on this device",
    noLocalRecorder: 'Off: Hermes has no on-device meeting recorder yet',
    transcriptionOnGateway: 'Off: transcription runs on the computer hosting Hermes, not this device',
    transcriptionHosted: 'Off: transcription uses a hosted provider',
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
  ownerLocked: owner => `These notes belong to the ${owner} agent. Switch back to it to see them.`
}
