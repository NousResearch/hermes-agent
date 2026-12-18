import { useI18n } from '@/i18n'
import { redesignCopyLazy } from '@/i18n/redesign-copy'
import type { BundledLocale } from '@/i18n/types'

/** The redesigned Routines page's own words (Figma "Routines final rev" 1081:29252). The redesign
 *  renders every one of them, so they hold the redesign terms directly; shared nouns (the page title,
 *  New routine, Pause routine, the missed-run choices) come from the catalog's redesign overlay. */
/** One run, said by its day: today's, yesterday's, a dated one, or (no date known) the last. */
export interface RunDayWords {
  today: (date: string) => string
  yesterday: (date: string) => string
  date: (date: string) => string
  last: string
}

export interface RoutinesCopy {
  groups: { attention: string; scheduled: string; paused: string; finished: string }
  search: string
  status: {
    failed: string
    delivery: string
    overdue: string
    running: string
    on: string
    paused: string
    finished: string
  }
  notRunYet: string
  runningNow: string
  noMatchesDescription: string
  emptyDescription: string
  banner: {
    failed: RunDayWords
    notDelivered: RunDayWords
    failedStreak: (runs: number) => string
    overdue: string
    overdueHint: string
    retryAt: (when: string) => string
    /** A run refused because the routine's agent has no gateway running here. */
    agentNotRunning: (agent: string) => string
    /** Discloses the backend's full error text under the plain sentence. */
    details: string
  }
  actions: {
    runNow: string
    retry: string
    change: string
    view: string
    delete: string
    /** Run now's label while the routine is paused. */
    runRoutine: string
    runNowHint: string
    viewError: string
    undo: string
  }
  sendResultsTo: string
  keptInRuns: string
  scriptRoutine: string
  advanced: string
  model: string
  modelDefault: string
  runLimit: string
  runLimitHint: string
  stopAfter: string
  runsUnit: string
  rememberLastRun: string
  rememberHint: string
  routineId: string
  runs: string
  noRuns: string
  startingRun: string
  runChips: { running: string; failed: string; delivery: string; stopped: string; succeeded: string; missed: string }
  deleteRoutine: string
  agent: string
  name: string
  namePlaceholder: string
  instruction: string
  instructionPlaceholder: string
  frequencies: {
    once: string
    hourly: string
    daily: string
    weekdays: string
    weekly: string
    monthly: string
    custom: string
  }
  at: string
  onDay: string
  customPlaceholder: string
  customHint: string
  customHintDeveloper: string
  everyRunKept: string
  nothingSelected: string
  agentChat: (agent: string) => string
  needsHomeChannel: string
  noChannels: string
  instructionRequired: string
  scheduleRequired: string
  schedule: {
    once: (date: string, time: string) => string
    hourly: string
    hourlyAt: (minute: string) => string
    daily: (time: string) => string
    weekdays: (time: string) => string
    weekly: (day: string, time: string) => string
    monthly: (day: string, time: string) => string
    everyMinutes: (count: number) => string
    everyHours: (count: number) => string
    everyDays: (count: number) => string
    custom: string
  }
  askInChatPrompt: string
  railAttention: (count: number) => string
  frequency: string
  selectFrequency: string
  lastRan: string
  nextRunLabel: string
  notScheduled: string
  missedRunsHint: string
  /** The accessible name of a field's info button, whose tooltip holds its description. */
  aboutField: (label: string) => string
  runColumns: { when: string; duration: string; outcome: string }
  loadingMoreRuns: string
  newestRuns: (count: number) => string
  deleteConfirm: string
  deleteConfirmHint: string
  keepIt: string
  deleted: (name: string) => string
  deleteFailed: (name: string) => string
  undoFailed: (name: string) => string
  createTitle: string
  editTitle: (name: string) => string
  startFrom: string
  blank: string
  blankHint: string
  template: string
  templateHint: string
  searchTemplates: string
  noTemplates: string
  templatesFailed: string
  /** The catalog's own categories; a plugin's category shows as it names it. */
  templateCategories: { daily: string; weekly: string; email: string; general: string }
  fromTemplate: (title: string) => string
  agentLocked: string
  optional: string
  firstRun: (when: string) => string
  runsOnce: (when: string) => string
  createInChat: string
  /** Create a new routine already paused, in its one create request. */
  savePaused: string
  savePausedHint: string
  pauseUnconfirmed: string
  pausedTargetChanged: string
  /** The created toast's line for a routine saved paused. */
  savedPaused: string
  saveRoutine: string
  agentRoutinesHint: string
  openRoutines: string
}

export const plural = (count: number, one: string, other: string) => (count === 1 ? one : other)

const en: RoutinesCopy = {
  groups: { attention: 'Needs attention', scheduled: 'Scheduled', paused: 'Paused', finished: 'Finished' },
  search: 'Search routines',
  status: {
    failed: 'Failed',
    delivery: 'Not delivered',
    overdue: 'Overdue',
    running: 'Running',
    on: 'On',
    paused: 'Paused',
    finished: 'Finished'
  },
  notRunYet: 'Not run yet',
  runningNow: 'Running now',
  noMatchesDescription: 'No routine matches this search.',
  emptyDescription: 'Let an agent do something on its own at the times you choose, and send you the results.',
  banner: {
    failed: {
      today: () => 'Today’s run failed',
      yesterday: () => 'Yesterday’s run failed',
      date: date => `The run on ${date} failed`,
      last: 'The last run failed'
    },
    notDelivered: {
      today: () => 'Today’s run wasn’t delivered',
      yesterday: () => 'Yesterday’s run wasn’t delivered',
      date: date => `The run on ${date} wasn’t delivered`,
      last: 'The last run wasn’t delivered'
    },
    failedStreak: runs => `The last ${runs} runs failed`,
    overdue: 'It hasn’t run since it was due',
    overdueHint: 'Hermes may not be running on this machine.',
    retryAt: when => `It will try again ${when}.`,
    agentNotRunning: agent => `${agent} isn’t running on this machine right now.`,
    details: 'Details'
  },
  actions: {
    runNow: 'Run now',
    retry: 'Retry',
    change: 'Change',
    view: 'View',
    delete: 'Delete',
    runRoutine: 'Run routine',
    runNowHint: 'Run once now. Your schedule stays the same.',
    viewError: 'View error',
    undo: 'Undo'
  },
  sendResultsTo: 'Send results to',
  keptInRuns: 'Kept in Runs only',
  scriptRoutine: 'Runs a script on its own, without the agent.',
  advanced: 'Advanced',
  model: 'Model',
  modelDefault: 'Default model',
  runLimit: 'Run limit',
  runLimitHint: 'Stops the routine for good after this many runs in total, over its whole life — not retries within a single run.',
  stopAfter: 'Stop after',
  runsUnit: 'runs',
  rememberLastRun: 'Remember last run',
  rememberHint: 'Each run sees what the previous run reported. It can continue where it left off.',
  routineId: 'Routine ID',
  runs: 'Run history',
  noRuns: 'No runs yet',
  startingRun: 'Starting a run…',
  runChips: { running: 'Running', failed: 'Failed', delivery: 'Not delivered', stopped: 'Stopped', succeeded: 'Succeeded', missed: 'Missed' },
  deleteRoutine: 'Delete routine',
  agent: 'Agent',
  name: 'Name',
  namePlaceholder: 'Morning brief',
  instruction: 'Instruction',
  instructionPlaceholder: 'What should the agent do each time? For example: summarize my unread email and list anything urgent.',
  frequencies: {
    once: 'Once',
    hourly: 'Every hour',
    daily: 'Every day',
    weekdays: 'Weekdays',
    weekly: 'Every week',
    monthly: 'Every month',
    custom: 'Custom'
  },
  at: 'at',
  onDay: 'on day',
  customPlaceholder: 'every 2 hours',
  customHint: 'Say it in plain words, like “every 2 hours” or “every monday 9am”.',
  customHintDeveloper: 'Plain words like “every 2 hours”, or a cron expression like “0 9 * * 1-5”.',
  everyRunKept: 'Every run is also kept in Runs',
  nothingSelected: 'Nothing selected? Results are still saved in Runs.',
  agentChat: agent => `Chat with ${agent}`,
  needsHomeChannel: 'Set a home channel first',
  noChannels: 'No messaging channel is connected to this agent yet.',
  instructionRequired: 'Tell the agent what to do.',
  scheduleRequired: 'Choose when it runs.',
  schedule: {
    once: (date, time) => `Once, on ${date} at ${time}`,
    hourly: 'Every hour',
    hourlyAt: minute => `Every hour at :${minute}`,
    daily: time => `Every day at ${time}`,
    weekdays: time => `Monday to Friday at ${time}`,
    weekly: (day, time) => `Every ${day} at ${time}`,
    monthly: (day, time) => `Day ${day} of every month at ${time}`,
    everyMinutes: count => `Every ${count} ${plural(count, 'minute', 'minutes')}`,
    everyHours: count => `Every ${count} ${plural(count, 'hour', 'hours')}`,
    everyDays: count => `Every ${count} ${plural(count, 'day', 'days')}`,
    custom: 'On a custom schedule'
  },
  askInChatPrompt: 'Set up a routine that ',
  railAttention: count => `${count} ${plural(count, 'routine needs', 'routines need')} attention`,
  frequency: 'Frequency',
  selectFrequency: 'Select frequency',
  lastRan: 'Last ran',
  nextRunLabel: 'Next run',
  notScheduled: 'Not scheduled',
  missedRunsHint: 'What to do with runs missed while Hermes was not running.',
  aboutField: label => `About ${label}`,
  runColumns: { when: 'When', duration: 'Duration', outcome: 'Outcome' },
  loadingMoreRuns: 'Loading more runs…',
  newestRuns: count => `Showing the newest ${count} runs.`,
  deleteConfirm: 'Delete this routine?',
  deleteConfirmHint: 'Its run history will also be deleted.',
  keepIt: 'Keep it',
  deleted: name => `${name} deleted.`,
  deleteFailed: name => `Couldn’t delete ${name}. It’s paused and still listed.`,
  undoFailed: name => `${name} is back, but couldn’t be resumed. It’s paused.`,
  createTitle: 'Create a new routine',
  editTitle: name => `Edit “${name}”`,
  startFrom: 'Start from',
  blank: 'Blank',
  blankHint: 'Create your own routine',
  template: 'Template',
  templateHint: 'Pick from templates',
  searchTemplates: 'Search templates',
  noTemplates: 'No template matches.',
  templatesFailed: 'Templates couldn’t be loaded.',
  templateCategories: { daily: 'Daily', weekly: 'Weekly', email: 'Email', general: 'General' },
  fromTemplate: title => `From template: ${title}`,
  agentLocked: 'An agent can’t be changed after a routine is created.',
  optional: '(optional)',
  firstRun: when => `First run: ${when}`,
  runsOnce: when => `Runs once: ${when}`,
  createInChat: 'Create in chat',
  savePaused: 'Save paused',
  savePausedHint: 'Create it without arming it, then check it before it runs',
  pauseUnconfirmed: 'Could not confirm the paused save. Check Routines before making changes.',
  pausedTargetChanged: 'Switch back to the original machine to retry this save.',
  savedPaused: 'Paused until you resume it',
  saveRoutine: 'Save & update routine',
  agentRoutinesHint: 'Routines are created and changed on the Routines page.',
  openRoutines: 'Open Routines'
}
async function loadRoutinesCopyLocale(locale: Exclude<BundledLocale, 'en'>): Promise<RoutinesCopy> {
  const mod = await import('./routines-copy-locales')

  return locale === 'zh-hant' ? mod.zhHant : mod[locale]
}

export const routinesCopy = redesignCopyLazy('routines', en, loadRoutinesCopyLocale)

export function useRoutinesCopy(): RoutinesCopy {
  return routinesCopy(useI18n().locale)
}
