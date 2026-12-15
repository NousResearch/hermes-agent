import type { TranslationOverride } from '@hermes/shared/i18n'

import type { Translations } from './types'

export const frMeetingAudioReadiness: TranslationOverride<Translations['meetingAudioReadiness']> = {
  title: 'Vérification audio de la réunion',
  modeOnline: 'Appel en ligne',
  modeInPerson: 'Notes en présentiel',
  micLabel: 'Votre micro',
  systemLabel: 'Autres participants (audio système)',
  micIdle: 'Pas encore testé',
  micRequesting: 'En attente de l’autorisation du micro…',
  micMeasuring: 'Écoute pendant quelques secondes : dites quelque chose',
  micHeard: 'Le micro capte du son',
  micSilent: 'Aucun son détecté. Vérifiez le périphérique d’entrée ou le bouton de sourdine.',
  micDenied: 'L’autorisation du micro a été refusée',
  micNoDevice: 'Aucun micro trouvé',
  micInUse: 'Une autre application utilise le micro',
  micUnsupported: 'L’accès au micro n’est pas disponible ici',
  micPermissionTimeout: 'Pas de réponse à la demande d’autorisation. Relancez le test quand vous êtes prêt.',
  micInterrupted: 'Le test s’est arrêté avant la fin',
  micError: 'Échec du test du micro',
  systemUnknown: 'Aucune voie de capture ne peut confirmer l’audio distant',
  systemUnavailable: 'Audio distant indisponible',
  systemDenied: 'L’autorisation de l’audio système a été refusée',
  systemVerified: 'Audio distant confirmé par la voie de capture',
  overallReady: 'Prêt à capturer',
  overallChecking: 'Vérification…',
  overallNeedsMicCheck: 'Testez votre micro avant de capturer',
  overallMicUnavailable: 'Micro indisponible',
  overallRemoteAudioUnavailable:
    'Pas prêt : seul votre côté serait capturé. Aucune voie disponible ne permet d’entendre les autres participants.',
  overallNeedsConfirmation: 'Confirmez la capture au micro uniquement pour continuer',
  testMic: 'Tester le micro',
  retestMic: 'Tester à nouveau',
  cancelTest: 'Arrêter le test',
  dismiss: 'Fermer',
  confirmMicOnly: 'Capturer uniquement avec mon micro (tout le monde est dans la salle)',
  privacyNote:
    'Le test mesure seulement le volume pendant quelques secondes. Rien n’est enregistré, conservé ni envoyé.',
  levelLabel: 'Niveau du micro'
}
