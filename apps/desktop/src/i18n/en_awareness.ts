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
    settings: 'How Hermes steps in',
    steppedIn: 'Times Hermes stepped in',
    steppedInValue: (used: number, cap: number) => `${used} of ${cap} today`,
    itemsSorted: 'Items sorted',
    costToday: 'Cost today',
    costUnderCent: 'under $0.01',
    savedForDigest: 'Saved for your digest',
    items: (count: number) => (count === 1 ? '1 item' : `${count} items`),
    quietHours: 'Quiet hours',
    quietWindow: (from: string, to: string, source: string) => `${from}–${to} (${source})`,
    quietSource: {
      activity: 'from when you’re usually active',
      config: 'as set in your config',
      default: 'the usual night hours'
    },
    quietHint: 'Hermes only steps in for important senders',
    quietNow: 'Quiet now',
    dailyCap: 'Most times per day',
    digestAt: 'Daily digest',
    nextDigest: (when: string) => `Next ${when}`,
    accounts: 'Watched accounts',
    sortedBy: (model: string) => `sorted by ${model}`,
    importantPeople: 'Hermes treats these people as important',
    importantPeopleEmpty: 'No one yet. Hermes learns this from who you write to and answer.',
    reasons: {
      acted: (_sent: number) => 'you acted quickly on Hermes’s alerts about them',
      always: (_sent: number) => 'you asked Hermes to always let them through',
      emailed: (_sent: number) => 'you’ve emailed them',
      emailed_often: (sent: number) => `you’ve emailed them ${sent} times in 90 days`,
      never: (_sent: number) => 'you asked Hermes not to interrupt you for them',
      one_on_ones: (_sent: number) => 'you have 1:1s with them',
      recurring: (_sent: number) => 'you share recurring meetings',
      reply_hour: (_sent: number) => 'you reply within an hour',
      reply_hours: (_sent: number) => 'you reply within a few hours',
      slack: (_sent: number) => 'you answer their Slack messages',
      starred: (_sent: number) => 'you star their mail'
    },
    joinReasons: (first: string, second?: string) => (second ? `${first} and ${second}` : first),
    wakeCap: (n: number) => `Up to ${n} times a day`,
    digestWindow: (at: string, source: string) => `${at} (${source})`,
    digestSource: {
      activity: 'shortly after your day usually starts',
      config: 'as set in your config',
      default: 'until Hermes learns when your day starts'
    }
  }
}
