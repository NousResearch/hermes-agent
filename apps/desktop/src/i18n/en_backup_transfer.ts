import type { BackupTransferTranslations } from './types_backup_transfer'

// Settings ▸ Backup & Transfer, composed by en.ts as `settings.backup`.
export const enBackupTransfer: BackupTransferTranslations = {
  intro: 'Save this agent to a file, or copy your agents into your Hermes Cloud machine.',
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
  transferHelp:
    'Copy your agents into your Hermes Cloud machine. They join the agents already there; nothing there is replaced, and nothing on this computer changes.',
  signInTitle: 'Sign in to Hermes Cloud',
  signInHelp: 'Use the Nous account your cloud agents belong to.',
  signIn: 'Sign in',
  allowAccessTitle: 'Allow access to your Hermes Cloud machines',
  allowAccessHelp: 'You are signed in to Nous Portal. Allow this Hermes to open your Hermes Cloud machines once, and they show here.',
  allowAccess: 'Allow access to your Hermes Cloud machines',
  signInWebappHelp: 'Sign in to Nous Portal under Settings ▸ Providers, then come back here.',
  openProviders: 'Open Providers',
  pickOrg: 'Choose a team',
  chooseAgent: 'Choose the cloud machine',
  provisioning: 'Setting up…',
  down: 'Offline',
  noAgentsTitle: 'No cloud machines yet',
  noAgentsHelp: 'Create one in the Nous Portal, then come back here.',
  openPortal: 'Open portal',
  newAgentTitle: 'New cloud machine',
  machinesNotListed: 'Your cloud machines could not be listed yet.',
  newAgentHelp: 'Create one in the Nous Portal, then come back here.',
  pitchTitle: 'Why move to Hermes Cloud?',
  pitchPoints: [
    'Always on: your agents keep working, answering and running scheduled jobs when this computer is asleep or off.',
    'Seamless on your phone: chat with the same agents, history included, from the Hermes mobile app.',
    'Same agents everywhere: Desktop, web and mobile all talk to one place.',
    "Your computer stays as it is: this copies your agents, it doesn't move them away."
  ],
  agentsTitle: 'Agents to copy',
  collision: (cloud, name) => `${cloud} already has an agent called ${name}. Pick a new name for this one.`,
  invalidName: 'Use lowercase letters, digits, - and _ (not “default”).',
  duplicateName: 'Another agent here already gets this name.',
  renameLabel: agent => `New name for ${agent}`,
  copyAgents: (count, cloud) => `Copy ${count} ${count === 1 ? 'agent' : 'agents'} to ${cloud}`,
  botNote: agent =>
    `Messaging bots (Telegram, Discord…) arrive switched off on ${agent} and scheduled jobs arrive paused, so this computer keeps answering. Sign-ins stay here: sign in again there.`,
  cancel: 'Cancel',
  stepBackup: 'Packing your agents',
  stepUpload: 'Uploading',
  stepRestore: agent => `Adding them on ${agent}`,
  doneTitle: 'Copied',
  doneAgents: (count, cloud) =>
    `${count} ${count === 1 ? 'agent is' : 'agents are'} now on ${cloud}, beside the ones already there.`,
  signInsAgain: (providers, cloud) => `Sign in again on ${cloud} to ${providers}: sign-ins never leave this computer.`,
  notAdded: (name, error) => `Not added: ${name}. ${error}`,
  botsOff: (bots, agent) =>
    `${bots} came over switched off on ${agent}. When you're ready, switch them over on the Messaging page: off here, on there.`,
  routinesPaused: (count, agent) =>
    `${count} ${count === 1 ? 'scheduled job' : 'scheduled jobs'} arrived paused on ${agent}, so each still runs only here. When you're ready, move them on the Scheduled jobs page: pause here, resume there.`,
  undo: 'Undo',
  undoing: 'Undoing…',
  openAgent: 'Open agent',
  undoneTitle: 'Undone',
  undoneHelp: agent => `The agents this transfer added to ${agent} are removed. Nothing else there changed.`,
  startAgain: 'Start again',
  errorTitle: 'The transfer stopped',
  restoreUnknown:
    'We couldn’t verify whether the restore finished. The agent stays reserved. Select “Check again” to check its status without restarting the restore.',
  sourceChanged: 'The source address changed or could not be verified. Start again to confirm the source before transferring.',
  partialHelp: agent => `Some agents may already be on ${agent}. Undo removes the ones this transfer added.`,
  retry: 'Retry'
}
