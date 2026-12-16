import type { WebhookFiltersCopy } from './types_webhook_filters'

export const deWebhookFilters: WebhookFiltersCopy = {
  title: 'Filter',
  hint: 'Nur Ereignisse, die alle Filter erfüllen, starten einen Lauf. Leer lassen, um alle anzunehmen.',
  slackStarter: 'Slack-Hauptnachrichten eines Autors',
  add: 'Filter hinzufügen',
  remove: 'Filter entfernen',
  field: 'Feld',
  check: 'Prüfung',
  value: 'Wert',
  sample: 'Beispielereignis',
  preview: 'Mit Beispiel testen',
  previewHint: 'Führt den Gateway-Abgleich an einem geschwärzten Beispiel aus. Kein Skript, Agent oder Werkzeug läuft, und nichts wird gespeichert.',
  previewFailed: 'Filtervorschau fehlgeschlagen',
  previewTimeout: 'Die Prüfung dauerte zu lange. Versuche einen einfacheren regulären Ausdruck.',
  previewBusy: 'Andere Vorschauen laufen noch. Versuche es gleich noch einmal.',
  updateRequired: 'Aktualisiere Hermes auf diesem Backend, um Filter zu speichern. Das Abonnement wurde nicht erstellt.',
  wouldRun: 'Filter erfüllt',
  wouldIgnore: 'Filter nicht erfüllt',
  count: (n: number) => `${n} Filter`,
  fields: {
    author: 'Autor (Benutzer-ID)',
    channel: 'Kanal',
    thread: 'Übergeordneter Thread',
    type: 'Ereignistyp'
  },
  ops: {
    contains: 'enthält',
    equals: 'ist',
    exists: 'ist vorhanden',
    missing: 'fehlt',
    not_equals: 'ist nicht',
    regex: 'passt zu Regex'
  },
  samples: {
    noAuthor: 'Nachricht ohne Autor',
    reply: 'Thread-Antwort',
    root: 'Hauptnachricht'
  },
  reasons: {
    field_present: 'Kein Treffer: Das Beispiel hat dieses Feld, es muss aber fehlen',
    group_failed: 'Kein Treffer: Die Gruppe ist nicht erfüllt',
    invalid: 'Kein Treffer: unvollständiger Filter',
    matched: 'Trifft zu',
    missing_field: 'Kein Treffer: Das Beispiel hat keinen Wert für dieses Feld',
    not_previewable: 'Keine Vorschau: liest eine Datei auf dem Gateway',
    value_mismatch: 'Kein Treffer: Der Wert weicht ab'
  }
}
