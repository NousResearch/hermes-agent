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
    /** How the account reaches Hermes: the watcher's real interval, plus a push only once one arrived. */
    checkedEvery: (minutes: number) => string
    /** An account with no change feed: the check-in looks a few times a day. */
    checkedFewTimesADay: string
    /** Watched, but its watcher job is missing or disabled (not paused): nothing reads it now. */
    inactive: string
    /** A stored grant that names no single account of this app: offered only to stop. */
    unmatchedGrant: (app: string, label: string) => string
    stopThisWatch: string
    /** The newest change that needed the user, with triage's own reason. */
    lastNeededYou: (reason: string) => string
    /** The newest change saved for the digest, with triage's own reason. */
    lastForDigest: (reason: string) => string
    /** An unnamed account among several: the watcher cannot address it until it has a name. */
    nameFirst: (app: string) => string
    pushArrived: (when: string) => string
    /** A watched sign-in of this app that is no longer among its connected accounts. */
    noLongerConnected: string
    staleSignIn: (name: string) => string
    stopOld: string
    /** A stopped hosted watch the Portal has not finished removing (never shown as watching). */
    stoppingUnconfirmed: string
    stoppingVendorCleanup: (app: string) => string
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
    steppedIn: (n: number) => string
    dailyLimitReached: (n: number) => string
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
    digestWindow: (at: string, source: string) => string
    digestSource: { activity: string; config: string; default: string }
  }
}
