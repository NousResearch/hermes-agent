import type { MeetCopy } from './types_meet'

export const frMeet = {
  menuItem: 'Notes de réunion…',
  title: 'Notes de réunion',
  description:
    'Des notes sans bot pour une conversation dans la pièce. Rien n’est capturé, installé ni envoyé avant que vous ne commenciez, et les notes ne sont jamais envoyées automatiquement.',
  modesHeading: 'Façons de prendre des notes',
  modes: {
    typedNotes: 'Notes tapées',
    localMic: 'Micro, transcrit sur cet appareil',
    localCall: 'Audio des appels en ligne',
    cloudTranscription: 'Transcription dans le cloud',
    joiningBot: 'Bot de réunion'
  },
  destination: {
    thisDevice: 'Reste sur cet appareil',
    externalService: 'Envoyé à un service externe',
    meetingParticipants: 'Rejoint la réunion comme participant visible'
  },
  permission: {
    microphone: 'Micro',
    systemAudio: 'Audio système',
    meetingAdmission: 'Admission à la réunion',
    externalAccount: 'Compte externe'
  },
  permissionsNone: 'Aucune autorisation nécessaire',
  providerLabel: (name: string) => `Utilise ${name}`,
  reason: {
    localTranscriptionUnverified: 'Désactivé : impossible de confirmer que la transcription reste sur cet appareil',
    noLocalRecorder: 'Désactivé : Hermes n’a pas encore d’enregistreur de réunion sur l’appareil',
    transcriptionOnGateway: 'Désactivé : la transcription s’exécute sur la passerelle Hermes, pas sur cet appareil',
    transcriptionHosted: 'Désactivé : la transcription utilise un fournisseur hébergé',
    noCallCapturePlugin: 'Désactivé : aucun plugin installé ne capture l’audio des appels',
    callCaptureInPlugin: (name: string) => `Lancez-le depuis ${name}`,
    cloudOffByDefault: 'Désactivé : la transcription cloud n’est jamais lancée d’ici',
    botOffByDefault: 'Désactivé : aucun bot ne rejoint vos réunions d’ici'
  },
  settingHeading: 'Où sont les participants ?',
  settingInRoom: 'Tout le monde est ici dans la pièce',
  settingRemote: 'Quelqu’un participe à distance',
  settingUnsure: 'Pas sûr',
  consentLabel: 'Toutes les personnes présentes ont accepté la prise de notes',
  refusal: {
    notInRoom: 'Seules les notes en présentiel démarrent ici. Rien ne démarre à distance ou en cas de doute.',
    noConsent: 'Confirmez que tout le monde a accepté avant de commencer.',
    modeUnavailable: 'Cette façon de prendre des notes n’est pas disponible.',
    ownerChanged: 'Le profil a changé depuis votre confirmation. Confirmez à nouveau.',
    providerChanged: 'Le fournisseur de transcription a changé depuis votre confirmation. Confirmez à nouveau.',
    audioNotReady: 'Terminez le test audio avant d’enregistrer.'
  },
  testMic: 'Tester le micro',
  micWorksRecordingOff: (reason: string) => `Votre micro fonctionne. L’enregistrement reste désactivé — ${reason}`,
  start: 'Commencer les notes',
  notesHeading: 'Notes',
  notesPlaceholder: 'Tapez vos notes ici. Elles restent sur cet appareil.',
  notesUnsent: 'Envoyées nulle part. Copiez-les quand vous êtes prêt.',
  copyNotes: 'Copier les notes',
  discardNotes: 'Supprimer les notes',
  ownerLocked: (owner: string) => `Ces notes appartiennent au profil ${owner}. Revenez-y pour les voir.`
} satisfies MeetCopy
