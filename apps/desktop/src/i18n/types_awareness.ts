export type PersonReason =
  | 'acted'
  | 'always'
  | 'emailed'
  | 'emailed_often'
  | 'never'
  | 'one_on_ones'
  | 'recurring'
  | 'reply_hour'
  | 'reply_hours'
  | 'slack'
  | 'starred'

/** Copy for awareness: the per-account "Let Hermes watch this" switch and the Awareness panel. */
export interface AwarenessCopy {
  watch: {
    title: string
    body: string
    learnMore: string
    switchLabel: (name: string) => string
    failed: string
    statusOff: string
    statusWatching: (detail: string) => string
    lastChecked: (when: string) => string
    couldntCheck: (when: string) => string
    lastWorked: (when: string) => string
    notCheckedYet: string
    paused: string
    broken: (name: string) => string
    details: string
    /** A watched local server's state, instead of "On, unused": watching reads it. */
    inUseForWatching: string
  }
  panel: {
    title: string
    subtitle: string
    empty: string
    loadFailed: string
    retry: string
    today: string
    settings: string
    steppedIn: string
    steppedInValue: (used: number, cap: number) => string
    itemsSorted: string
    costToday: string
    costUnderCent: string
    savedForDigest: string
    items: (count: number) => string
    quietHours: string
    /** "11pm–7am (from when you’re usually active)": the window and how Hermes decided it. */
    quietWindow: (from: string, to: string, source: string) => string
    quietSource: { activity: string; config: string; default: string }
    quietHint: string
    quietNow: string
    dailyCap: string
    digestAt: string
    nextDigest: (when: string) => string
    accounts: string
    /** Next to today's cost: the model the last sorting call ran on. */
    sortedBy: (model: string) => string
    importantPeople: string
    importantPeopleEmpty: string
    /** Why a person counts, by awareness.people.REASON_TEXT code; ``sent`` is mails sent in 90 days. */
    reasons: Record<PersonReason, (sent: number) => string>
    joinReasons: (first: string, second?: string) => string
    wakeCap: (n: number) => string
    digestWindow: (at: string, source: string) => string
    digestSource: { activity: string; config: string; default: string }
  }
}
