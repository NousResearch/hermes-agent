import type { AwarenessCopy } from './types_awareness'

export const deAwareness: AwarenessCopy = {
  watch: {
    title: 'Hermes dies beobachten lassen',
    body: 'Hermes liest hier neue E-Mails, Termine und Nachrichten, um dir zu sagen, was dich braucht. Es sendet nie etwas.',
    learnMore: 'So funktioniert das Beobachten',
    switchLabel: (name: string) => `Hermes ${name} beobachten lassen`,
    turnedOn: (name: string) => `Hermes beobachtet ${name}`,
    turnedOff: (name: string) => `Hermes beobachtet ${name} nicht mehr`,
    failed: 'Beobachten konnte nicht geändert werden',
    broken: (error: string) => `Hermes konnte dieses Konto nicht prüfen: ${error}`,
    lastChecked: (when: string) => `Zuletzt geprüft ${when}`,
    notCheckedYet: 'Noch nicht geprüft',
    paused: 'Pausiert'
  },
  panel: {
    title: 'Aufmerksamkeit',
    subtitle: 'Was das Beobachten deiner Konten in den letzten 24 Stunden getan hat.',
    empty: 'Hermes beobachtet kein Konto. Öffne eine verbundene App und schalte „Hermes dies beobachten lassen“ ein.',
    loadFailed: 'Status konnte nicht geladen werden.',
    retry: 'Erneut versuchen',
    wakes: 'Weckrufe heute',
    wakesValue: (used: number, cap: number) => `${used} von ${cap}`,
    triage: 'Sortieraufrufe',
    cost: 'Kosten',
    waiting: 'Wartet auf die Zusammenfassung',
    quietHours: 'Ruhezeiten',
    quietFrom: 'Von',
    quietTo: 'Bis',
    quietNow: 'Gerade Ruhezeit',
    dailyCap: 'Weckrufe pro Tag',
    digestAt: 'Tägliche Zusammenfassung',
    nextDigest: (when: string) => `Nächste ${when}`,
    accounts: 'Beobachtete Konten',
    saved: 'Gespeichert',
    saveFailed: 'Speichern fehlgeschlagen'
  }
}
