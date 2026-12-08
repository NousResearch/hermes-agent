import type { AwarenessCopy } from './types_awareness'

export const deAwareness: AwarenessCopy = {
  watch: {
    title: 'Hermes dies beobachten lassen',
    body: 'Hermes liest hier neue E-Mails, Termine und Nachrichten, um dir zu sagen, was deine Aufmerksamkeit braucht. Es sendet nie etwas.',
    learnMore: 'So funktioniert das Beobachten',
    switchLabel: (name: string) => `Hermes ${name} beobachten lassen`,
    failed: 'Beobachten konnte nicht geändert werden',
    statusOff: 'Aus',
    statusWatching: (detail: string) => `Wird beobachtet · ${detail}`,
    lastChecked: (when: string) => `zuletzt geprüft ${when}`,
    couldntCheck: (when: string) => `konnte ${when} nicht prüfen`,
    lastWorked: (when: string) => `zuletzt erfolgreich ${when}`,
    notCheckedYet: 'noch nicht geprüft',
    paused: 'pausiert',
    broken: (name: string) =>
      `Hermes konnte ${name} nicht prüfen. Es versucht es erneut; wenn das öfter passiert, verbinde es neu.`,
    details: 'Details',
    inUseForWatching: 'Für das Beobachten in Gebrauch'
  },
  panel: {
    title: 'Aufmerksamkeit',
    subtitle: 'Was Hermes in den beobachteten Konten bemerkt hat.',
    empty: 'Hermes beobachtet kein Konto. Öffne eine verbundene App und schalte „Hermes dies beobachten lassen“ ein.',
    loadFailed: 'Konnte nicht geladen werden.',
    retry: 'Erneut versuchen',
    today: 'Heute',
    settings: 'Einstellungen',
    steppedIn: 'So oft hat sich Hermes gemeldet',
    steppedInValue: (used: number, cap: number) => `${used} von ${cap} heute`,
    itemsSorted: 'Sortierte Einträge',
    costToday: 'Kosten heute',
    costUnderCent: 'unter 0,01 $',
    savedForDigest: 'Für deine Zusammenfassung aufgehoben',
    items: (count: number) => (count === 1 ? '1 Eintrag' : `${count} Einträge`),
    quietHours: 'Ruhezeiten',
    quietFrom: 'Von',
    quietTo: 'Bis',
    quietHint: 'Hermes meldet sich nur bei wichtigen Absendern',
    quietNow: 'Gerade Ruhezeit',
    dailyCap: 'Höchstens pro Tag',
    dailyCapHint: 'Alles darüber hebt Hermes für deine Zusammenfassung auf',
    digestAt: 'Tägliche Zusammenfassung',
    nextDigest: (when: string) => `Nächste ${when}`,
    accounts: 'Beobachtete Konten',
    saved: 'Gespeichert',
    saveFailed: 'Speichern fehlgeschlagen'
  }
}
