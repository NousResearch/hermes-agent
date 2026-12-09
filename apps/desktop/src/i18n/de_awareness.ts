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
    settings: 'Wann Hermes sich meldet',
    steppedIn: 'So oft hat sich Hermes gemeldet',
    steppedInValue: (used: number, cap: number) => `${used} von ${cap} heute`,
    itemsSorted: 'Sortierte Einträge',
    costToday: 'Kosten heute',
    costUnderCent: 'unter 0,01 $',
    savedForDigest: 'Für deine Zusammenfassung aufgehoben',
    items: (count: number) => (count === 1 ? '1 Eintrag' : `${count} Einträge`),
    quietHours: 'Ruhezeiten',
    quietWindow: (from: string, to: string, source: string) => `${from}–${to} (${source})`,
    quietSource: {
      activity: 'nach deinen üblichen aktiven Zeiten',
      config: 'wie in deiner Konfiguration festgelegt',
      default: 'die üblichen Nachtstunden'
    },
    quietHint: 'Hermes meldet sich nur bei wichtigen Absendern',
    quietNow: 'Gerade Ruhezeit',
    dailyCap: 'Höchstens pro Tag',
    digestAt: 'Tägliche Zusammenfassung',
    nextDigest: (when: string) => `Nächste ${when}`,
    accounts: 'Beobachtete Konten',
    sortedBy: (model: string) => `sortiert von ${model}`,
    importantPeople: 'Diese Personen sind für Hermes wichtig',
    importantPeopleEmpty: 'Noch niemand. Hermes lernt das daraus, wem du schreibst und antwortest.',
    reasons: {
      acted: (_sent: number) => 'du hast schnell auf Hermes’ Hinweise zu ihnen reagiert',
      always: (_sent: number) => 'du hast Hermes gebeten, sie immer durchzulassen',
      emailed: (_sent: number) => 'du hast ihnen gemailt',
      emailed_often: (sent: number) => `du hast ihnen in 90 Tagen ${sent}-mal gemailt`,
      never: (_sent: number) => 'du hast Hermes gebeten, dich ihretwegen nicht zu stören',
      one_on_ones: (_sent: number) => 'du hast 1:1-Termine mit ihnen',
      recurring: (_sent: number) => 'ihr habt gemeinsame Serientermine',
      reply_hour: (_sent: number) => 'du antwortest innerhalb einer Stunde',
      reply_hours: (_sent: number) => 'du antwortest innerhalb weniger Stunden',
      slack: (_sent: number) => 'du beantwortest ihre Slack-Nachrichten',
      starred: (_sent: number) => 'du markierst ihre Mails mit Stern'
    },
    joinReasons: (first: string, second?: string) => (second ? `${first} und ${second}` : first),
    wakeCap: (n: number) => `Bis zu ${n}-mal am Tag`,
    digestWindow: (at: string, source: string) => `${at} (${source})`,
    digestSource: {
      activity: 'kurz nachdem dein Tag meist beginnt',
      config: 'wie in deiner Konfiguration festgelegt',
      default: 'bis Hermes weiß, wann dein Tag beginnt'
    }
  }
}
