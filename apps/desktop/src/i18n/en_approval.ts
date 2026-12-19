import type { ApprovalCopy } from './types_approval'

export const enApproval: ApprovalCopy = {
  gatewayDisconnected:
    'Hermes is offline right now. The command is still waiting for your answer (until the approval timeout). Reconnect, then send it again.',
  sendFailed: 'Could not send your answer',
  reconnect: 'Reconnect',
  timedOutSystemLine:
    'Approval timed out — the command was not run. Ask Hermes to try again, or raise the limit in Settings → Safety → Approval timeout.',
  openSafetySettings: 'Open Safety settings',
  run: 'Run',
  command: 'Command',
  commandDetails: 'Command details',
  moreOptions: 'More approval options',
  allowSession: 'Allow this session',
  alwaysAllowMenu: 'Always allow…',
  jumpToApproval: 'Approval needed',
  reject: 'Reject',
  alwaysTitle: 'Always allow this command?',
  alwaysDescription: pattern =>
    `This adds the “${pattern}” pattern to your permanent allowlist (~/.hermes/config.yaml). Hermes won’t ask again for commands like this — in this session or any future one.`,
  alwaysAllow: 'Always allow',
  deny: 'Deny',
  allow: 'Allow',
  allowHint: 'Until the sandbox is switched off',
  denyReason: 'Reason for denying',
  denyReasonPlaceholder: 'Tell Hermes why (optional)',
  access: {
    title: 'Folder access',
    readOnly: 'Read only',
    readWrite: 'Read and write',
    timedOut: folder =>
      `The request timed out — access to the folder ${folder} was not granted. Ask Hermes to try again.`,
    alwaysTitle: 'Always allow this folder?',
    alwaysDescription: 'The folder is added to this profile’s sandbox. Hermes won’t ask again for it in any chat.'
  },
  network: {
    title: 'Website access',
    timedOut: site => `The request timed out — access to ${site} was not granted. Ask Hermes to try again.`,
    alwaysTitle: 'Always allow this site?',
    alwaysDescription: 'The site is added to this profile’s allowed sites. Hermes won’t ask again for it in any chat.'
  },
  device: {
    badge: 'Your computer',
    badgeHint: 'This ran on your computer, not where the agent runs.',
    askTitle: (agent, machine) => `Let ${agent} on ${machine} use this computer?`,
    askBody:
      'It can run commands, edit files and use apps here, through your usual command approvals. Don’t allow turns this off for that agent; you can turn it back on from its page.',
    allow: 'Allow',
    deny: 'Don’t allow',
    askFailed: 'Could not save your answer'
  },
  schedule: {
    title: 'Schedule this job?',
    allowSession: 'Allow for this chat',
    alwaysAllowMenu: 'Always allow new jobs…',
    alwaysTitle: 'Always allow new jobs?',
    alwaysDescription:
      'Jobs Hermes suggests that only message you will save without asking first. Jobs that post anywhere else, and every change to a job, still ask. To be asked again, remove cron_create from command_allowlist in config.yaml.',
    timedOutSystemLine:
      'Approval timed out — the job was not created. Ask Hermes to try again, or raise the limit in Settings → Safety → Approval timeout.',
    editTitle: 'Change this job?',
    editTimedOutSystemLine:
      'Approval timed out — the job was not changed. Ask Hermes to try again, or raise the limit in Settings → Safety → Approval timeout.',
    batchTitle: 'Schedule these jobs?',
    batchSelected: (kept: number, total: number) => `${kept} of ${total} selected`,
    batchNone: 'Select at least one job to allow',
    savedJob: (name: string) => `Saved “${name}”`,
    undo: 'Undo',
    undone: 'Removed',
    undoFailed: 'Could not remove'
  }
}
