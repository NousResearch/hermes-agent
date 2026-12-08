import type { AwarenessCopy } from './types_awareness'

export const enAwareness: AwarenessCopy = {
  watch: {
    title: 'Let Hermes watch this',
    body: 'Hermes reads new mail, events and messages here to tell you what needs you. It never sends anything.',
    learnMore: 'How watching works',
    switchLabel: (name: string) => `Let Hermes watch ${name}`,
    turnedOn: (name: string) => `Hermes is watching ${name}`,
    turnedOff: (name: string) => `Hermes stopped watching ${name}`,
    failed: 'Could not change watching',
    broken: (error: string) => `Hermes could not check this account: ${error}`,
    lastChecked: (when: string) => `Last checked ${when}`,
    notCheckedYet: 'Not checked yet',
    paused: 'Paused'
  },
  panel: {
    title: 'Awareness',
    subtitle: 'What watching your accounts did in the last 24 hours.',
    empty: 'Hermes is not watching any account. Open a connected app and turn on “Let Hermes watch this”.',
    loadFailed: 'Could not load awareness status.',
    retry: 'Try again',
    wakes: 'Wakes today',
    wakesValue: (used: number, cap: number) => `${used} of ${cap}`,
    triage: 'Sorting calls',
    cost: 'Cost',
    waiting: 'Waiting for the digest',
    quietHours: 'Quiet hours',
    quietFrom: 'From',
    quietTo: 'To',
    quietNow: 'Quiet now',
    dailyCap: 'Wakes per day',
    digestAt: 'Daily digest',
    nextDigest: (when: string) => `Next ${when}`,
    accounts: 'Watched accounts',
    saved: 'Saved',
    saveFailed: 'Could not save'
  }
}
