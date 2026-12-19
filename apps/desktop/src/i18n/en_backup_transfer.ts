import type { BackupTransferTranslations } from './types_backup_transfer'

// Settings ▸ Backup & Transfer, composed by en.ts as `settings.backup`.
export const enBackupTransfer: BackupTransferTranslations = {
  intro: 'Save this agent to a file, or carry it over to a Hermes Cloud agent.',
  backupCommand: 'Back up this agent',
  transferCommand: 'Transfer to Hermes Cloud',
  backupTitle: 'Back up this agent',
  backupHelp:
    'One file with everything: every profile, settings, memory, skills, schedules, chat history and keys. Keep it private.',
  unavailableHere:
    'Not available for this agent: its settings live in remote configuration instead of a settings file on its machine, and backup and transfer copy that file.',
  backup: 'Back up',
  backupRunning: 'Backing up…',
  backupSaved: 'Saved.',
  backupKept: path => `Kept on the agent at ${path}`,
  backupFailed: 'The backup did not finish',
  transferTitle: 'Transfer to Hermes Cloud',
  transferHelp: 'Replace a Hermes Cloud agent with this one. Nothing on this computer changes.',
  signInTitle: 'Sign in to Hermes Cloud',
  signInHelp: 'Use the Nous account your cloud agents belong to.',
  signIn: 'Sign in',
  signInWebappHelp: 'Sign in to Nous Portal under Settings ▸ Providers, then come back here.',
  openProviders: 'Open Providers',
  pickOrg: 'Choose a team',
  chooseAgent: 'Choose the cloud agent to replace',
  provisioning: 'Setting up…',
  down: 'Offline',
  noAgentsTitle: 'No cloud agents yet',
  noAgentsHelp: 'Create one in the Nous Portal, then come back here.',
  openPortal: 'Open portal',
  newAgentTitle: 'New cloud agent',
  newAgentHelp: 'Create one in the Nous Portal, then come back here.',
  confirmTitle: agent => `Replace ${agent} with this agent?`,
  replacesTitle: 'Replaced on the cloud agent',
  replaces: ['Memory', 'Persona', 'Skills', 'Conversations', 'Scheduled jobs', 'Settings', 'API keys and logins'],
  keepsTitle: 'The cloud agent keeps',
  keeps: ['Its Nous Portal sign-in', 'Its model and provider', 'Hermes Cloud tools', 'Its scheduler settings'],
  botNote: agent =>
    `Messaging bots (Telegram, Discord…) come over switched off on ${agent}, so this computer keeps answering. Switch them over on the Messaging page when you're ready.`,
  undoNote: agent => `A backup of ${agent} is taken first, so you can undo.`,
  acknowledge: agent => `I understand this replaces ${agent}`,
  replace: agent => `Replace ${agent}`,
  cancel: 'Cancel',
  stepBackup: 'Backing up this agent',
  stepUpload: 'Uploading',
  stepRestore: agent => `Restoring on ${agent}`,
  doneTitle: 'Transferred',
  doneHelp: agent => `${agent} is now this agent.`,
  botsOff: (bots, agent) =>
    `${bots} came over switched off on ${agent}. When you're ready, switch them over on the Messaging page: off here, on there.`,
  routinesPaused: (count, agent) =>
    `${count} ${count === 1 ? 'scheduled job' : 'scheduled jobs'} came over paused on ${agent}, so each still runs only here. When you're ready, move them on the Scheduled jobs page: pause here, resume there.`,
  gatewayDown: agent =>
    `The files arrived, but ${agent} did not start again, so its bots and scheduled jobs are not running. Restart it from the Hermes Cloud portal, or run \`hermes gateway start\` on it.`,
  undo: 'Undo',
  undoing: 'Undoing…',
  openAgent: 'Open agent',
  undoneTitle: 'Undone',
  undoneHelp: agent => `${agent} is back the way it was.`,
  startAgain: 'Start again',
  errorTitle: 'The transfer stopped',
  restoreUnknown:
    'We couldn’t verify whether the restore finished. The agent stays reserved. Select “Check again” to check its status without restarting the restore.',
  sourceChanged:
    'The source address changed or could not be verified. Start again to confirm the source before transferring.',
  partialHelp: agent => `${agent} may be partly replaced. Undo puts it back the way it was before the transfer.`,
  retry: 'Retry'
}
