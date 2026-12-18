import { deRecallSources } from './de_recall_sources'
import type { Translations } from './types'
import type { DataPolicyErrorCopy } from './types_data_policy'

type ThreadCopy = Translations['assistant']['thread']

// Error-card copy outside the per-code entries (lib/error-surface-copy.ts): the layer fallbacks used when a
// failure code has no own entry, and the data_policy_denied free-model card with its action labels.
export const deErrorCard: Pick<ThreadCopy, 'errorLayerBodies' | 'errorLayers' | keyof DataPolicyErrorCopy | 'recallSources'> = {
  recallSources: deRecallSources,
  errorUpgradePlan: 'Tarif upgraden',
  errorChooseCompressionModel: 'Komprimierungsmodell wählen',
  errorDataPolicyFreeModel: {
    title: 'Kostenlose Modelle können diesen Chat nicht lesen',
    body: 'Dieser Chat enthält ein Ergebnis aus einer verbundenen App, und kostenlose Modelle trainieren möglicherweise mit Ihren Daten. Upgraden Sie Ihren Tarif, um ein Modell zu nutzen, das das nicht tut, oder starten Sie einen neuen Chat ohne dieses Ergebnis.'
  },
  errorLayers: {
    auth: 'Problem bei der Anmeldung',
    billing: 'Kein Guthaben mehr',
    disk: 'Festplatte voll',
    endpoint: 'Modellserver nicht erreichbar',
    gateway: 'Nachricht konnte nicht gesendet werden',
    generic: 'Antwort konnte nicht fertiggestellt werden',
    provider: 'KI-Dienst meldet einen Fehler',
    runtime: 'Problem in Hermes aufgetreten',
    streaming: 'Die Antwort wurde abgebrochen'
  },
  errorLayerBodies: {
    auth: 'Der KI-Dienst hat Ihre Anmeldung abgelehnt. Prüfen Sie die Zugangsdaten für diesen Anbieter und senden Sie Ihre Nachricht erneut.',
    billing:
      'Ihr Konto hat bei diesem Anbieter kein Guthaben mehr. Laden Sie Guthaben auf oder wechseln Sie den Anbieter und senden Sie erneut.',
    disk: 'Ihre Festplatte ist voll, daher konnte Hermes dieses Gespräch nicht speichern. Geben Sie Speicherplatz frei und versuchen Sie es erneut.',
    endpoint:
      'Hermes erreicht Ihren eigenen Modellserver nicht. Prüfen Sie, ob er läuft, und senden Sie Ihre Nachricht erneut.',
    gateway:
      'Beim Starten dieser Antwort ist in Hermes ein internes Problem aufgetreten. Senden Sie Ihre Nachricht erneut; wenn es bestehen bleibt, senden Sie Diagnosedaten.',
    generic:
      'Beim Antworten ist etwas schiefgelaufen. Versuchen Sie es erneut oder kopieren Sie die Details, wenn es bestehen bleibt.',
    provider:
      'Der KI-Dienst konnte diese Anfrage nicht abschließen. Versuchen Sie es gleich erneut oder wechseln Sie den Anbieter.',
    runtime:
      'Beim Starten dieser Antwort ist in Hermes ein internes Problem aufgetreten. Senden Sie Ihre Nachricht erneut; wenn es bestehen bleibt, senden Sie Diagnosedaten.',
    streaming:
      'Die Verbindung ist abgebrochen, bevor die Antwort fertig war. Versuchen Sie es erneut, um sie noch einmal zu senden.'
  }
}
