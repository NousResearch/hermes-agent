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
    inUseForWatching: 'In use for watching',
    checkedEvery: (minutes: number) => `every ${minutes} min`,
    checkedFewTimesADay: 'a few times a day, when you’re usually active',
    inactive: 'not running: its watcher is off or missing',
    unmatchedGrant: (app: string, label: string) =>
      `Hermes has a saved watch “${label}” that names no single ${app} account here, so it reads none of them. Stop it, then turn watching on for the account you want.`,
    stopThisWatch: 'Stop this watch',
    lastNeededYou: (reason: string) => `Latest that needed you: ${reason}`,
    lastForDigest: (reason: string) => `Latest saved for your digest: ${reason}`,
    nameFirst: (app: string) =>
      `Name this account first (Rename, in its menu) so Hermes can tell it apart from your other ${app} accounts.`,
    pushArrived: (when: string) => `pushed update received ${when}`,
    noLongerConnected: 'no longer connected',
    staleSignIn: (name: string) =>
      `Hermes was watching an earlier ${name} sign-in that is no longer connected, so it can’t check it. Turn watching on for the account you reconnected to keep it watched.`,
    stopOld: 'Stop watching the old sign-in',
    stoppingUnconfirmed:
      'Stopped. Nous Portal hasn’t confirmed it yet; Hermes keeps asking and ignores anything it still sends.',
    stoppingVendorCleanup: (app: string) =>
      `Stopped. Nous Portal ended the watch; ${app}’s own cleanup is still finishing and is retried hourly. Hermes ignores anything it still sends.`
  },
  panel: {
    title: 'Awareness',
    subtitle: 'What Hermes noticed in the accounts it watches.',
    empty: 'Hermes is not watching any account. Open a connected app and turn on “Let Hermes watch this”.',
    loadFailed: 'Could not load awareness.',
    retry: 'Try again',
    today: 'Today',
    settings: 'How Hermes steps in',
    steppedIn: (n: number) => `Hermes stepped in ${n} ${n === 1 ? 'time' : 'times'} today`,
    dailyLimitReached: (n: number) => `Daily limit reached: Hermes saved ${n} more for your digest`,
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
    digestWindow: (at: string, source: string) => `${at} (${source})`,
    digestSource: {
      activity: 'shortly after your day usually starts',
      config: 'as set in your config',
      default: 'until Hermes learns when your day starts'
    }
  }
}
