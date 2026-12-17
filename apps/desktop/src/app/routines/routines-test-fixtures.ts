import type { AutomationBlueprint, CronJob } from '@/hermes'

export const brief = {
  deliver: 'local',
  enabled: true,
  id: 'job-brief',
  name: 'Daily brief',
  next_run_at: '2099-01-01T07:00:00Z',
  profile: 'default',
  prompt: 'Brief me',
  schedule: { expr: '0 7 * * *', kind: 'cron' },
  state: 'scheduled'
} as CronJob

export const review = { ...brief, id: 'job-review', name: 'Weekly review' } as CronJob

export const failing = {
  ...brief,
  failure_streak: 1,
  id: 'job-flights',
  last_error: 'RuntimeError: The request timed out. Retry later.',
  last_run_at: new Date(Date.now() - 86_400_000).toISOString(),
  latest_execution: { id: 'e1', status: 'failed' },
  name: 'Flight price monitor',
  profile: 'ops'
} as CronJob

export const paused = { ...brief, enabled: false, id: 'job-follow', name: 'Candidate follow-ups', state: 'paused' } as CronJob

export const workday: AutomationBlueprint = {
  appUrl: '',
  category: 'daily',
  command: '/blueprint workday-start',
  description: 'A weekday nudge with your agenda.',
  fields: [],
  key: 'workday-start',
  prefill: {
    deliver: 'origin',
    name: 'Workday start reminder',
    prompt: 'Give the user a brief weekday start-of-day nudge.',
    schedule: '0 9 * * 1-5',
    skills: ['google-workspace']
  },
  tags: [],
  title: 'Workday start reminder'
}

export const inbox: AutomationBlueprint = {
  ...workday,
  category: 'email',
  description: 'Ping only about mail that needs attention.',
  key: 'important-mail',
  prefill: null,
  title: 'Important-mail monitor'
}
