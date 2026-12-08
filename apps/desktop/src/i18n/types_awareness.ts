/** Copy for awareness: the per-account "Let Hermes watch this" switch and the Awareness panel. */
export interface AwarenessCopy {
  watch: {
    title: string
    body: string
    learnMore: string
    switchLabel: (name: string) => string
    turnedOn: (name: string) => string
    turnedOff: (name: string) => string
    failed: string
    broken: (error: string) => string
    lastChecked: (when: string) => string
    notCheckedYet: string
    paused: string
  }
  panel: {
    title: string
    subtitle: string
    empty: string
    loadFailed: string
    retry: string
    wakes: string
    wakesValue: (used: number, cap: number) => string
    triage: string
    cost: string
    waiting: string
    quietHours: string
    quietFrom: string
    quietTo: string
    quietNow: string
    dailyCap: string
    digestAt: string
    nextDigest: (when: string) => string
    accounts: string
    saved: string
    saveFailed: string
  }
}
