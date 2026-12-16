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
    ownerLocked: (profile: string) => `Pour consulter cet enregistrement, revenez au profil ${profile} sur la connexion d’origine.`,
    quiet: {
      toggle: 'M’avertir, puis arrêter l’enregistrement, si mon micro reste silencieux',
      stopAfterLabel: 'Arrêter après',
      minutes: minutes => `${minutes} min`,
      explain: 'Désactivé sauf si vous l’activez. Hermes vérifie seulement le volume du son qui arrive à ce micro, dans cet enregistrement. Il ne peut pas savoir si quelqu’un d’autre parle. Un avertissement arrive 1 minute avant l’arrêt, et la pause met le minuteur de silence en pause.',
      active: minutes => `Arrêt sur silence activé : avertit après ${minutes - 1} min de silence sur ce micro, arrête après ${minutes} min.`,
      warning: stopIn => `Ce micro est silencieux depuis un moment. L’enregistrement s’arrête dans ${stopIn} sauf si vous continuez.`,
      keepRecording: 'Continuer l’enregistrement',
      unavailable: 'L’arrêt sur silence est désactivé pour cet enregistrement : le niveau du micro n’a pas pu être mesuré.',
      stopped: minutes => `Arrêté après ${minutes} min de silence sur ce micro, comme choisi avant le début.`
    }
  },
  reminder: {
    optIn: 'Me prévenir quand un appel commence',
    optInDetail: 'Quand un plugin de réunion ou d’agenda de cet agent signale qu’un appel commence, une invite propose d’ouvrir les notes de réunion. Rien n’est enregistré et personne ne rejoint l’appel.',
    titled: (title: string) => `${title} commence`,
    untitled: 'Un appel commence',
    detail: (source: string) => `Signalé par ${source}. Ouvrir les notes de réunion ?`,
    openNotes: 'Ouvrir les notes',
    decline: 'Pas maintenant',
    unsupported: 'Cette passerelle ne peut pas envoyer de rappels d\'appel. Mettez Hermes à jour sur celle-ci pour les utiliser.',
    failed: 'Impossible d\'activer les rappels d\'appel. Hermes réessaiera à la reconnexion de la passerelle.'
  }
} satisfies MeetCopy
