import type { MeetCopy } from './types_meet'

export const frMeet = {
  menuItem: 'Notes de réunion…',
  title: 'Notes de réunion',
  description:
    'Des notes sans bot pour une conversation dans la pièce. Rien n’est capturé, installé ni envoyé avant que vous ne commenciez, et les notes ne sont jamais envoyées automatiquement.',
  modesHeading: 'Façons de prendre des notes',
  modes: {
    typedNotes: 'Notes tapées',
    localMic: 'Enregistrement du micro, en mémoire sur cet appareil',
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
    noLocalRecorder: 'Désactivé : Hermes n’a pas encore d’enregistreur de réunion sur l’appareil',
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
  recordingConsentLabel: 'Toutes les personnes présentes ont accepté l’enregistrement audio et la prise de notes',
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
  ownerLocked: (owner: string) => `Ces notes appartiennent au profil ${owner}. Revenez-y pour les voir.`,
  routeMismatch: (agent: string) =>
    `Cette discussion appartient au profil ${agent}, qui n’est pas le profil actif de cette fenêtre. Les notes de réunion restent désactivées ici : ouvrez-les depuis une discussion du profil actif, ou passez d’abord à ${agent}.`,
  startRecording: 'Commencer l’enregistrement et les notes',
  recording: {
    heading: 'Enregistrement du micro',
    destination: 'Destination : mémoire de cet appareil uniquement. Non transcrit, non envoyé, transmis à aucun modèle.',
    state: {
      starting: 'Démarrage…',
      recording: 'Enregistrement',
      paused: 'En pause',
      stopped: 'Arrêté',
      failed: 'Échec'
    },
    pause: 'Pause',
    resume: 'Reprendre',
    stop: 'Arrêter',
    discard: 'Supprimer l’enregistrement',
    playback: 'Lecture de l’enregistrement',
    receipt: (duration: string, size: string) => `${duration} d’audio du micro enregistrés (${size}), en mémoire sur cet appareil. Non transcrit. Envois en attente : 0.`,
    stopCause: {
      user: 'Arrêté par vous.',
      hidden: 'Arrêté car la fenêtre a été masquée.',
      sleep: 'Arrêté car l’ordinateur s’est mis en veille ou verrouillé.',
      ownerChanged: 'Arrêté car l’agent ou la passerelle a changé.',
      disconnected: 'Arrêté car la passerelle s’est déconnectée.',
      deviceEnded: 'Arrêté car le micro a été déconnecté.',
      limit: 'Arrêté à la limite de taille ou de durée en mémoire.',
      silence: 'Arrêté après un long silence.',
      failed: 'L’enregistrement a échoué. Rien n’a été conservé.'
    },
    dismissWarning: 'Fermer Notes de réunion supprime cet enregistrement. Rien n’est sauvegardé.',
    discardedNotice: 'L’enregistrement a été supprimé à la fermeture de Notes de réunion. Rien n’a été sauvegardé ni envoyé.',
    ownerLocked: (profile: string) => `Cet enregistrement appartient au profil ${profile} sur une autre connexion. Revenez-y pour le voir.`
  }
} satisfies MeetCopy
