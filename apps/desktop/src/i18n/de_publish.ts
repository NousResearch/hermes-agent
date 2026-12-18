import type { TranslationOverride } from '@hermes/shared/i18n'

import type { Translations } from './types'

// The rendered HTML preview's Publish dialog (`preview.publish`).
export const dePublish: TranslationOverride<Translations['preview']['publish']> = {
  button: 'Veröffentlichen',
  tip: 'Diese App für ein gewähltes Publikum veröffentlichen',
  title: 'Diese App veröffentlichen',
  description:
    'Wähle, wer sie öffnen kann. Nur Zielgruppen, die ein installierter Host durchsetzt, sind wählbar; sonst bleibt sie eine private Vorschau auf diesem Computer.',
  loading: 'Installierte Veröffentlichungs-Hosts werden geprüft…',
  loadFailed: r => `Veröffentlichung konnte nicht geprüft werden: ${r}`,
  noHost:
    'Kein Veröffentlichungs-Host installiert, daher verlässt nichts diesen Computer. Sie bleibt hier eine private Vorschau.',
  audienceLegend: 'Wer sie öffnen kann',
  audiences: {
    only_me: 'Nur ich',
    named_people: 'Bestimmte Personen',
    organization: 'Meine Organisation',
    public: 'Alle mit dem Link'
  },
  enforcedBy: h => `Durchgesetzt von ${h}`,
  notEnforced: 'Kein installierter Host setzt diese Zielgruppe durch',
  hostLegend: 'Host',
  viewersLabel: 'Personen, die sie öffnen können',
  viewersPlaceholder: 'name@example.com, andere@example.com',
  disclosure: (f, s, d, h) => `Lädt ${f} Datei(en), ${s}, aus ${d} zu ${h} hoch.`,
  publish: 'Veröffentlichen',
  releaseUpdate: 'Update unter demselben Link veröffentlichen',
  working: 'Wird ausgeführt…',
  checkStatus: 'Status prüfen',
  withdraw: 'Zurückziehen',
  liveBadge: 'Live',
  draftBadge: 'Entwurfsänderungen',
  withdrawnBadge: 'Zurückgezogen',
  recordLine: (h, r, a) => `${h} · Revision ${r} · ${a}`,
  viewersLine: v => `Geteilt mit ${v}`,
  draftNote: r => `Seit der Veröffentlichung bearbeitet: Der Link liefert noch Revision ${r}.`,
  withdrawnNote: 'Der Host hat bestätigt, dass sie nicht mehr ausgeliefert wird. Deine Dateien sind unverändert.',
  lastError: m => `Letzter Versuch fehlgeschlagen: ${m}`
}
