import type { SpendWindowCopy } from './types_spend_window'

export const deSpendWindow: SpendWindowCopy = {
  custom: 'Benutzerdefiniert',
  from: 'Von',
  to: 'Bis',
  provider: 'Anbieter',
  source: 'Quelle',
  allProviders: 'Alle Anbieter',
  allSources: 'Alle Quellen',
  export: 'Exportieren',
  exported: 'Nutzungszeitraum exportiert',
  loading: 'Anfragen werden geladen…',
  retry: 'Erneut versuchen',
  empty: 'Keine erfassten Anfragen in diesem Zeitraum.',
  invalidRange: 'Wähle ein Ende nach dem Start, höchstens 366 Tage später.',
  unsupported:
    'Diese Hermes-Version erfasst noch keine einzelnen Anfragen. Aktualisiere Hermes, um eigene Zeiträume zu nutzen.',
  kind: 'Arbeit',
  requests: 'Anfragen',
  input: 'Eingabe',
  cacheRead: 'Cache gelesen',
  cacheWrite: 'Cache geschrieben',
  output: 'Ausgabe',
  observed: 'Abgerechnet',
  estimated: 'Geschätzt',
  kinds: { main: 'Chats', child: 'Subagenten', auxiliary: 'Hintergrundaufgaben', total: 'Gesamt' },
  observedHint:
    'Abgerechnet ist, was der Anbieter gemeldet hat; Geschätzt nutzt die Preisliste von Hermes. Jede Anfrage zählt einmal.',
  attributionOff:
    'Welche Tool-Ergebnisse eine Anfrage enthielt, wird nicht aufgezeichnet (standardmäßig aus; es bliebe auf diesem Computer). Zum Aufzeichnen im Terminal `hermes config set privacy.local_request_attribution true` ausführen, dann `hermes insights` ansehen.',
  unrecorded: (replies, chats) =>
    `${replies} ${replies === 1 ? 'Antwort' : 'Antworten'} in ${chats} ${chats === 1 ? 'Chat' : 'Chats'} in diesem Zeitraum haben keine erfasste Anfrage (Aktivität aus der Zeit, bevor Hermes Anfragen erfasste) und sind oben nicht enthalten.`,
  unpriced: requests => `${requests} ${requests === 1 ? 'Anfrage hat' : 'Anfragen haben'} keinen Preis für ihr Modell.`,
  partial: message => `Einige Agenten konnten nicht antworten: ${message}`
}
