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
    inUseForWatching: 'Für das Beobachten in Gebrauch',
    checkedEvery: (minutes: number) => `alle ${minutes} Min.`,
    checkedFewTimesADay: 'ein paar Mal am Tag, wenn du meist aktiv bist',
    inactive: 'läuft nicht: sein Beobachter ist aus oder fehlt',
    unmatchedGrant: (app: string, label: string) =>
      `Hermes hat eine gespeicherte Beobachtung „${label}“, die kein einzelnes ${app}-Konto hier benennt, daher liest es keines davon. Beende sie und schalte das Beobachten dann für das gewünschte Konto ein.`,
    stopThisWatch: 'Diese Beobachtung beenden',
    lastNeededYou: (reason: string) => `Zuletzt wichtig für dich: ${reason}`,
    lastForDigest: (reason: string) => `Zuletzt für deine Zusammenfassung aufgehoben: ${reason}`,
    nameFirst: (app: string) =>
      `Gib diesem Konto zuerst einen Namen (Umbenennen, in seinem Menü), damit Hermes es von deinen anderen ${app}-Konten unterscheiden kann.`,
    pushArrived: (when: string) => `gesendete Änderung empfangen ${when}`,
    noLongerConnected: 'nicht mehr verbunden',
    staleSignIn: (name: string) =>
      `Hermes hat eine frühere Anmeldung bei ${name} beobachtet, die nicht mehr verbunden ist, und kann sie nicht prüfen. Schalte das Beobachten für das neu verbundene Konto ein, damit es weiter beobachtet wird.`,
    stopOld: 'Alte Anmeldung nicht mehr beobachten',
    stoppingUnconfirmed:
      'Beendet. Nous Portal hat es noch nicht bestätigt; Hermes fragt weiter nach und ignoriert alles, was noch ankommt.',
    stoppingVendorCleanup: (app: string) =>
      `Beendet. Nous Portal hat das Beobachten beendet; die Bereinigung bei ${app} läuft noch und wird stündlich wiederholt. Hermes ignoriert alles, was noch ankommt.`
  },
  panel: {
    title: 'Aufmerksamkeit',
    subtitle: 'Was Hermes in den beobachteten Konten bemerkt hat.',
    empty: 'Hermes beobachtet kein Konto. Öffne eine verbundene App und schalte „Hermes dies beobachten lassen“ ein.',
    loadFailed: 'Konnte nicht geladen werden.',
    retry: 'Erneut versuchen',
    today: 'Heute',
    settings: 'Wann Hermes sich meldet',
    steppedIn: (n: number) => `Hermes hat sich heute ${n}-mal gemeldet`,
    dailyLimitReached: (n: number) =>
      `Tageslimit erreicht: Hermes hat ${n} weitere für deine Zusammenfassung aufgehoben`,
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
    digestWindow: (at: string, source: string) => `${at} (${source})`,
    digestSource: {
      activity: 'kurz nachdem dein Tag meist beginnt',
      config: 'wie in deiner Konfiguration festgelegt',
      default: 'bis Hermes weiß, wann dein Tag beginnt'
    }
  }
}
