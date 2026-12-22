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
  effect: {
    sendsTo: 'Sends to',
    draftFor: 'Draft for',
    draftNotSent: 'Saved as a draft. Nothing is sent.',
    deletesIn: 'Deletes in',
    actsAs: 'Acts as',
    accountUnknown: 'the signed-in account (not known until a call on this app runs)',
    undoable: 'Can be undone.',
    notUndoable: 'Can’t be undone.',
    recipientsUnread: 'recipients not read by Hermes',
    undoUnknown: 'Hermes can’t tell whether this can be undone.',
    unread: 'Not read by Hermes'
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
  runsOn: {
    device: 'Runs on your computer',
    deviceHint: 'Through this app, outside the computer or sandbox the agent runs in. Approve only what you want done on this computer.',
    ssh: 'Runs on the agent’s SSH host',
    docker: 'Runs in the agent’s Docker container',
    sandbox: 'Runs in the agent’s cloud sandbox',
    other: name => `Runs in the agent’s ${name} environment`,
    agentHint: 'Mounted files may be affected.'
  },
  boundary: {
    hostLabel: 'Where',
    toolHost: 'The agent’s tool host',
    device: 'Your computer',
    availabilityLabel: 'Available',
    availability: { verified: 'Verified now', configured: 'Configured, not checked yet', unavailable: 'Unavailable', unknown: 'Unknown' },
    unavailableNotice: 'Unavailable right now. This command will not run, and Hermes will not run it anywhere else instead.',
    filesLabel: 'Files',
    files: { host: 'That entire host', device: 'Your whole computer', unknown: 'Not reported' },
    filesNone: 'No folders mounted',
    filesMore: count => `+${count} more`,
    filesMoreReadOnly: count => `+${count} more read-only (automatic)`,
    hostAccess: 'host access enabled',
    networkLabel: 'Network',
    network: { unrestricted: 'No sandbox limit', on: 'On', off: 'Off', unknown: 'Not reported' },
    source: { verified: 'verified', configured: 'configured', unknown: 'unknown' }
  }
}
