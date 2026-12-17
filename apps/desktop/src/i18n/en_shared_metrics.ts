import type { Translations } from './types'

export const enSharedMetrics: Translations['sharedMetrics'] = {
  consentTitle: 'Share usage stats?',
  dialogTitle: 'Usage stats',
  consentBody:
    'Hermes can count how you use it: session length, which models and tools run, and when something fails. It never records your messages, files, paths or error text.',
  whatIsCollected: 'What is counted',
  collectedActivity: 'Sessions: length, outcome, error type, active time per day',
  collectedModels: 'Models, token totals, Welcome or Portal routes, retries and fallbacks. Also: what triggered installs, interrupted tasks and metrics delivery status',
  collectedNames: 'Features: built-in tools, commands and app areas used, settings changed or turned off',
  collectedMilestones: 'Setup: which steps finished, provider connections, how many skills, plugins and jobs',
  collectedReliability: 'App health: crashes, startup and reply speed, updates, messaging connections, how many gateways of each type you connect to, how they sign in and start up, and whether connecting works',
  collectedUsage: 'Agent quality: missed edits, broken tool calls, stuck loops, cost per task',
  collectedMachine: 'Machine: OS, RAM range, GPU type, Hermes version, local model use',
  sending:
    'If you share, Hermes sends stats to Nous once a day with a random ID for this profile. Apart from a one-time note that Hermes was installed, stats from before you opt in are never sent. Change this anytime in Settings.',
  readDocs: 'Read the full details',
  share: 'Share with Nous',
  off: 'No thanks',
  saveFailed: 'Couldn’t save your choice',
  sendLabel: 'Share usage stats with Nous',
  sendDesc:
    'Counts only, sent once a day with a random ID for this profile. Never your messages, files, paths or error text.',
  unavailable: 'Update the Hermes backend to change this setting.',
  stripBody: 'Counts only. Never your messages or files.',
  stripReaskBody: 'Asking once more: an earlier version could save “No thanks” before you saw this.',
  stripChoices: { share: 'Share with Nous', off: 'No thanks' },
  stripDetails: 'Details',
  dataUse: {
    title: 'Model provider data use',
    intro:
      'Usage stats cover Hermes only. Turning them off does not change what your model provider does with your chats.',
    chats: 'Chats and files in usage stats',
    chatsValue: 'Never included',
    training: 'Model training',
    retention: 'Retention',
    notByDefault: 'Not used for training by default',
    trains: 'Used to train the provider’s models',
    depends: 'Depends on the upstream provider and your account settings',
    unknown: 'Unknown: not verified for this route',
    days: (days: number) => `Kept up to ${days} days by default`,
    source: 'Provider policy',
    controls: 'Account privacy settings',
    noRoute: 'No model is set up for this agent.',
    unverified: 'No verified policy for this endpoint.'
  }
}
