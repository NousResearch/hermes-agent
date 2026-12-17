import type { TranslationOverride } from '@hermes/shared/i18n'

import type { Translations } from './types'

export const deMeetingAudioReadiness: TranslationOverride<Translations['meetingAudioReadiness']> = {
  title: 'Audio-Check für das Meeting',
  modeOnline: 'Online-Anruf',
  modeInPerson: 'Notizen vor Ort',
  micLabel: 'Dein Mikrofon',
  systemLabel: 'Andere Teilnehmende (Systemaudio)',
  micIdle: 'Noch nicht getestet',
  micRequesting: 'Warte auf die Mikrofonberechtigung…',
  micMeasuring: 'Hört ein paar Sekunden zu – sag etwas',
  micHeard: 'Das Mikrofon nimmt Ton auf',
  micSilent: 'Kein Ton erkannt. Prüfe das Eingabegerät oder den Stummschalter.',
  micDenied: 'Die Mikrofonberechtigung wurde verweigert',
  micNoDevice: 'Kein Mikrofon gefunden',
  micInUse: 'Eine andere App verwendet das Mikrofon',
  micUnsupported: 'Mikrofonzugriff ist hier nicht verfügbar',
  micPermissionTimeout: 'Keine Antwort auf die Berechtigungsabfrage. Teste erneut, wenn du bereit bist.',
  micInterrupted: 'Test wurde vor dem Ende gestoppt',
  micError: 'Mikrofontest fehlgeschlagen',
  systemUnknown: 'Kein Aufnahmeweg kann Remote-Audio bestätigen',
  systemUnavailable: 'Remote-Audio nicht verfügbar',
  systemDenied: 'Die Berechtigung für Systemaudio wurde verweigert',
  systemVerified: 'Remote-Audio vom Aufnahmeweg bestätigt',
  overallReady: 'Bereit zur Aufnahme',
  overallChecking: 'Wird geprüft…',
  overallNeedsMicCheck: 'Teste dein Mikrofon vor der Aufnahme',
  overallMicUnavailable: 'Mikrofon nicht verfügbar',
  overallRemoteAudioUnavailable:
    'Nicht bereit: Nur deine Seite würde aufgenommen. Andere Teilnehmende sind über keinen verfügbaren Weg zu hören.',
  overallNeedsConfirmation: 'Bestätige die reine Mikrofonaufnahme, um fortzufahren',
  testMic: 'Mikrofon testen',
  retestMic: 'Erneut testen',
  cancelTest: 'Test stoppen',
  dismiss: 'Schließen',
  confirmMicOnly: 'Nur mit meinem Mikrofon aufnehmen (alle sind im Raum)',
  privacyNote:
    'Der Test misst nur ein paar Sekunden lang die Lautstärke. Nichts wird aufgezeichnet, gespeichert oder hochgeladen.',
  levelLabel: 'Mikrofonpegel'
}
