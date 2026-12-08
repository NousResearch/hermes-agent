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
    quietFrom: string
    quietTo: string
    quietHint: string
    quietNow: string
    dailyCap: string
    dailyCapHint: string
    digestAt: string
    nextDigest: (when: string) => string
    accounts: string
    saved: string
    saveFailed: string
  }
}
