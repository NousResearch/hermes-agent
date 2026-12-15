import type { MeetCopy } from './types_meet'

export const deMeet = {
  menuItem: 'Besprechungsnotizen…',
  title: 'Besprechungsnotizen',
  description:
    'Notizen ohne Bot für ein Gespräch im Raum. Nichts wird aufgenommen, installiert oder gesendet, bevor du startest, und Notizen werden nie automatisch gesendet.',
  modesHeading: 'Arten, Notizen zu machen',
  modes: {
    typedNotes: 'Getippte Notizen',
    localMic: 'Mikrofon, auf diesem Gerät transkribiert',
    localCall: 'Audio aus Online-Anrufen',
    cloudTranscription: 'Cloud-Transkription',
    joiningBot: 'Besprechungs-Bot'
  },
  destination: {
    thisDevice: 'Bleibt auf diesem Gerät',
    externalService: 'Wird an einen externen Dienst gesendet',
    meetingParticipants: 'Tritt der Besprechung als sichtbarer Teilnehmer bei'
  },
  permission: {
    microphone: 'Mikrofon',
    systemAudio: 'Systemaudio',
    meetingAdmission: 'Zulassung zur Besprechung',
    externalAccount: 'Externes Konto'
  },
  permissionsNone: 'Keine Berechtigungen nötig',
  providerLabel: (name: string) => `Nutzt ${name}`,
  reason: {
    localTranscriptionUnverified: 'Aus: Es lässt sich nicht bestätigen, dass die Transkription auf diesem Gerät bleibt',
    noLocalRecorder: 'Aus: Hermes hat noch keinen Besprechungsrekorder auf dem Gerät',
    transcriptionOnGateway: 'Aus: Die Transkription läuft auf dem Hermes-Gateway, nicht auf diesem Gerät',
    transcriptionHosted: 'Aus: Die Transkription nutzt einen gehosteten Anbieter',
    noCallCapturePlugin: 'Aus: Kein installiertes Plugin nimmt Anrufaudio auf',
    callCaptureInPlugin: (name: string) => `Starte es über ${name}`,
    cloudOffByDefault: 'Aus: Cloud-Transkription wird hier nie gestartet',
    botOffByDefault: 'Aus: Von hier tritt kein Bot deinen Besprechungen bei'
  },
  settingHeading: 'Wo sind alle?',
  settingInRoom: 'Alle sind hier im Raum',
  settingRemote: 'Jemand ist remote dabei',
  settingUnsure: 'Nicht sicher',
  consentLabel: 'Alle Anwesenden sind mit Notizen einverstanden',
  refusal: {
    notInRoom: 'Hier starten nur Notizen vor Ort. Bei Remote- oder unklaren Situationen startet nichts.',
    noConsent: 'Bestätige vor dem Start, dass alle zugestimmt haben.',
    modeUnavailable: 'Diese Art, Notizen zu machen, ist nicht verfügbar.',
    ownerChanged: 'Das Profil hat sich seit deiner Bestätigung geändert. Bitte erneut bestätigen.',
    providerChanged: 'Der Transkriptionsanbieter hat sich seit deiner Bestätigung geändert. Bitte erneut bestätigen.',
    audioNotReady: 'Schließe vor der Aufnahme den Audiotest ab.'
  },
  testMic: 'Mikrofon testen',
  micWorksRecordingOff: (reason: string) => `Dein Mikrofon funktioniert. Die Aufnahme bleibt aus — ${reason}`,
  start: 'Notizen starten',
  notesHeading: 'Notizen',
  notesPlaceholder: 'Notizen hier eintippen. Sie bleiben auf diesem Gerät.',
  notesUnsent: 'Nirgendwohin gesendet. Kopiere sie, wenn du so weit bist.',
  copyNotes: 'Notizen kopieren',
  discardNotes: 'Notizen verwerfen',
  ownerLocked: (owner: string) => `Diese Notizen gehören zum Profil ${owner}. Wechsle zurück, um sie zu sehen.`
} satisfies MeetCopy
