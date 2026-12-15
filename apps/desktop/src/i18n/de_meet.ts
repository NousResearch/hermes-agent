import type { MeetCopy } from './types_meet'

export const deMeet = {
  menuItem: 'Besprechungsnotizen…',
  title: 'Besprechungsnotizen',
  description:
    'Notizen ohne Bot für ein Gespräch im Raum. Nichts wird aufgenommen, installiert oder gesendet, bevor du startest, und Notizen werden nie automatisch gesendet.',
  modesHeading: 'Arten, Notizen zu machen',
  modes: {
    typedNotes: 'Getippte Notizen',
    localMic: 'Mikrofonaufnahme, im Speicher dieses Geräts',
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
    noLocalRecorder: 'Aus: Hermes hat noch keinen Besprechungsrekorder auf dem Gerät',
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
  recordingConsentLabel: 'Alle Anwesenden haben der Tonaufnahme und dem Mitschreiben zugestimmt',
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
  ownerLocked: (owner: string) => `Diese Notizen gehören zum Profil ${owner}. Wechsle zurück, um sie zu sehen.`,
  routeMismatch: (agent: string) =>
    `Dieser Chat gehört zum Profil ${agent}, nicht zum aktiven Profil dieses Fensters. Besprechungsnotizen bleiben hier aus: Öffne sie in einem Chat des aktiven Profils oder wechsle zuerst zu ${agent}.`,
  startRecording: 'Aufnahme und Notizen starten',
  recording: {
    heading: 'Mikrofonaufnahme',
    destination: 'Ziel: nur der Speicher dieses Geräts. Nicht transkribiert, nicht hochgeladen, an kein Modell gesendet.',
    state: {
      starting: 'Startet…',
      recording: 'Aufnahme läuft',
      paused: 'Pausiert',
      stopped: 'Beendet',
      failed: 'Fehlgeschlagen'
    },
    pause: 'Pausieren',
    resume: 'Fortsetzen',
    stop: 'Beenden',
    discard: 'Aufnahme verwerfen',
    playback: 'Aufnahme abspielen',
    receipt: (duration: string, size: string) => `${duration} Mikrofonaudio aufgenommen (${size}), im Speicher dieses Geräts. Nicht transkribiert. Ausstehende Uploads: 0.`,
    stopCause: {
      user: 'Von dir beendet.',
      hidden: 'Beendet, weil das Fenster ausgeblendet wurde.',
      sleep: 'Beendet, weil der Computer im Ruhezustand oder gesperrt war.',
      ownerChanged: 'Beendet, weil sich Agent oder Gateway geändert haben.',
      disconnected: 'Beendet, weil die Gateway-Verbindung getrennt wurde.',
      deviceEnded: 'Beendet, weil das Mikrofon getrennt wurde.',
      limit: 'Beim Speicher- oder Längenlimit beendet.',
      silence: 'Nach langer Stille beendet.',
      failed: 'Aufnahme fehlgeschlagen. Nichts wurde behalten.'
    },
    dismissWarning: 'Schließen der Besprechungsnotizen verwirft diese Aufnahme. Nichts wird gespeichert.',
    discardedNotice: 'Die Aufnahme wurde beim Schließen der Besprechungsnotizen verworfen. Nichts wurde gespeichert oder gesendet.',
    ownerLocked: (profile: string) => `Diese Aufnahme gehört zum Profil ${profile} über eine andere Verbindung. Wechsle zurück, um sie zu sehen.`
  }
} satisfies MeetCopy
