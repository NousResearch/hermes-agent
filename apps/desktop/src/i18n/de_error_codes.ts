import type { Translations } from './types'

type ThreadCopy = Translations['assistant']['thread']

// The error card's per-code title and body (lib/error-surface-copy.ts), keyed by error_surface.code.
export const deErrorCodes: Partial<ThreadCopy['errorCodes']> = {
  compression_deferred: {
    title: 'Dieser Chat muss zuerst zusammengefasst werden',
    body: 'Hermes kürzt einen langen Chat, bevor es antworten kann. Es geht nichts verloren. Senden Sie Ihre Nachricht gleich noch einmal.',
    bodyNoRetry: 'Einige Tools wurden möglicherweise schon ausgeführt. Prüfen Sie die Ergebnisse, bevor Sie fortfahren.'
  },
  cron_session_read_only: {
    title: 'Dieser Chat gehört zu einer geplanten Aufgabe',
    body: 'Er führt nur diese Aufgabe aus, daher wurde Ihre Nachricht nicht ausgeführt. Starten Sie einen neuen Chat, um sie zu senden.'
  },
  session_read_only: {
    title: 'Dieser Chat ist schreibgeschützt',
    body: 'Er ist gespeicherter Verlauf, den Hermes anzeigen, aber nicht fortsetzen kann, daher wurde Ihre Nachricht nicht ausgeführt. Starten Sie einen neuen Chat, um sie zu senden.'
  },
  workspace_unavailable: {
    title: 'Der Ordner dieses Chats fehlt',
    body: 'Der Ordner, in dem dieser Chat arbeitet, wurde verschoben oder gelöscht, daher wurde Ihre Nachricht nicht ausgeführt. Legen Sie den Ordner neu an oder geben Sie dem Chat mit „In Projekt verschieben“ einen anderen, und versuchen Sie es dann erneut.'
  },
  launch_credentials_unavailable: {
    title: 'Der API-Schlüssel dieses Chats hat sich geändert',
    body: 'Dieser Chat wurde mit einem API-Schlüssel gestartet, der inzwischen geändert oder entfernt wurde, daher wurde Ihre Nachricht nicht gesendet. Ein offener Chat wechselt nie von selbst zu einem anderen Schlüssel. Wählen Sie „Neue Session starten“, um Ihren aktuellen Schlüssel zu verwenden.'
  },
  local_model_not_found: {
    title: (_provider, model) => `${model || 'Dieses lokale Modell'} wurde auf diesem Computer nicht gefunden`,
    body: 'Es wurde möglicherweise gelöscht, oder der Name ist falsch geschrieben. Ihre Nachricht wurde an kein Modell gesendet. Wählen Sie ein anderes Modell.'
  },
  local_pick_pending: {
    title: 'Der Wechsel zum lokalen Modell ist nicht abgeschlossen',
    body: 'Ihre Nachricht wurde an kein Modell gesendet. Versuchen Sie es erneut, um den Wechsel abzuschließen, und bestätigen Sie ihn bei Nachfrage, oder wählen Sie ein anderes Modell.'
  },
  local_runtime_unavailable: {
    title: 'Lokaler Modellserver nicht erreichbar',
    body: 'Der lokale Modellserver läuft noch nicht: Er startet möglicherweise noch. Versuchen Sie es gleich noch einmal oder wechseln Sie zu einem anderen Modell.',
    bodyNoRetry:
      'Wählen Sie in der Hermes-Desktop-App „Laufzeit installieren“ oder, falls sie bereits installiert ist, „Einschalten“. Sie können auch `hermes model` im Terminal ausführen oder das Modell wechseln.'
  },
  data_policy_denied: {
    title: 'Dieser Chat braucht ein Modell, das nicht mit Ihren Daten trainiert',
    body: (provider, model) =>
      `Dieser Chat enthält ein Ergebnis aus einer verbundenen App. ${model || 'Dieses Modell'} bei ${provider} trainiert möglicherweise mit Ihren Daten, daher hat Hermes den Chat nicht gesendet. Wählen Sie ein Modell, das das nicht tut, oder starten Sie einen neuen Chat.`
  }
}
