import type { AwarenessCopy } from './types_awareness'

export const enAwareness: AwarenessCopy = {
  watch: {
    title: 'Let Hermes watch this',
    body: 'Hermes reads new mail, events and messages here to tell you what needs your attention. It never sends anything.',
    learnMore: 'How watching works',
    switchLabel: (name: string) => `Let Hermes watch ${name}`,
    failed: 'Could not change watching',
    statusOff: 'Off',
    statusWatching: (detail: string) => `Watching · ${detail}`,
    lastChecked: (when: string) => `last checked ${when}`,
    couldntCheck: (when: string) => `couldn’t check ${when}`,
    lastWorked: (when: string) => `last worked ${when}`,
    notCheckedYet: 'not checked yet',
    paused: 'paused',
    broken: (name: string) =>
      `Hermes couldn’t check ${name}. It will try again; if this keeps happening, reconnect it.`,
    details: 'Details',
    inUseForWatching: 'In use for watching'
  },
  panel: {
    title: 'Awareness',
    subtitle: 'What Hermes noticed in the accounts it watches.',
    empty: 'Hermes is not watching any account. Open a connected app and turn on “Let Hermes watch this”.',
    loadFailed: 'Could not load awareness.',
    retry: 'Try again',
    today: 'Today',
    settings: 'Settings',
    steppedIn: 'Times Hermes stepped in',
    steppedInValue: (used: number, cap: number) => `${used} of ${cap} today`,
    itemsSorted: 'Items sorted',
    costToday: 'Cost today',
    costUnderCent: 'under $0.01',
    savedForDigest: 'Saved for your digest',
    items: (count: number) => (count === 1 ? '1 item' : `${count} items`),
    quietHours: 'Quiet hours',
    quietFrom: 'From',
    quietTo: 'To',
    quietHint: 'Hermes only steps in for important senders',
    quietNow: 'Quiet now',
    dailyCap: 'Most times per day',
    dailyCapHint: 'Hermes holds anything past this for your digest',
    digestAt: 'Daily digest',
    nextDigest: (when: string) => `Next ${when}`,
    accounts: 'Watched accounts',
    saved: 'Saved',
    saveFailed: 'Could not save'
  }
}
