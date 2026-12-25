import type { ApprovalCopy } from './types_approval'

export const enApproval: ApprovalCopy = {
  gatewayDisconnected:
    'Hermes is offline right now. The command is still waiting for your answer (until the approval timeout). Reconnect, then send it again.',
  sendFailed: 'Could not send your answer',
  alreadyAnswered: 'Already answered. Your choice was not confirmed.',
  permanentUnconfirmed: 'Already answered. Permanent access was not confirmed.',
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
  spoken: {
    asksCommand: who => `${who} asks to run a command`,
    asksAccess: who => `${who} asks for folder access`,
    asksNetwork: who => `${who} asks for website access`,
    position: (index, total) => `${index} of ${total}`,
    needed: card => `Approval needed: ${card}`,
    runLasts: run => `${run} allows it this time only.`,
    allowLasts: (allow, until) => `${allow}: ${until}.`,
    approvedOnce: target => `Approved once: ${target}`,
    allowed: target => `Allowed: ${target}`,
    allowedSession: target => `Allowed for this session: ${target}`,
    alwaysAllowed: target => `Always allowed: ${target}`,
    rejected: target => `Rejected: ${target}`,
    denied: target => `Denied: ${target}`
  },
  device: {
    badge: 'Your computer',
    badgeHint: 'This ran on your computer, not where the agent runs.',
    askTitle: (agent, machine) => `Let ${agent} on ${machine} use this computer?`,
    askBody:
      'It can run commands, edit files and use apps here, through your usual command approvals. Don’t allow turns this off for that agent; you can turn it back on from its page.',
    askBodyUnsaved:
      'It can run commands, edit files and use apps here, through your usual command approvals. Your answer isn’t saved: Allow covers this chat, Don’t allow covers this request only.',
    allow: 'Allow',
    deny: 'Don’t allow',
    askFailed: 'Could not save your answer'
  },
  fileEdit: {
    title: 'Allow this file change?',
    partial: 'This change is too long to show in full: its middle is left out.'
  },
  spend: {
    title: 'Start this paid video?',
    timedOutSystemLine:
      'Approval timed out — the video was not started and nothing was charged. Ask Hermes to try again if you still want it.'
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
  },
  requestedBy: name => `Asked by subagent: ${name}`,
  requestedByMore: (name, more) => `${name} (+${more} more)`,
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
    hostAccess: 'host access enabled',
    networkLabel: 'Network',
    network: { unrestricted: 'No sandbox limit', on: 'On', off: 'Off', unknown: 'Not reported' },
    source: { verified: 'verified', configured: 'configured', unknown: 'unknown' }
  }
}
