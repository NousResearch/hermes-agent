export interface ApprovalCopy {
  gatewayDisconnected: string
  sendFailed: string
  reconnect: string
  timedOutSystemLine: string
  openSafetySettings: string
  run: string
  command: string
  commandDetails: string
  moreOptions: string
  allowSession: string
  alwaysAllowMenu: string
  jumpToApproval: string
  reject: string
  alwaysTitle: string
  alwaysDescription: (pattern: string) => string
  alwaysAllow: string
  deny: string
  allow: string
  allowHint: string
  denyReason: string
  denyReasonPlaceholder: string
  access: {
    title: string
    readOnly: string
    readWrite: string
    timedOut: (folder: string) => string
    alwaysTitle: string
    alwaysDescription: string
  }
  network: {
    title: string
    timedOut: (site: string) => string
    alwaysTitle: string
    alwaysDescription: string
  }
  /** The tool row badge for a call that ran on the user's computer, and the first-use card. */
  device: UserDeviceBadgeCopy
  schedule: {
    title: string
    allowSession: string
    alwaysAllowMenu: string
    alwaysTitle: string
    alwaysDescription: string
    timedOutSystemLine: string
    editTitle: string
    editTimedOutSystemLine: string
    batchTitle: string
    batchSelected: (kept: number, total: number) => string
    batchNone: string
    /** Beside the Undo under a reply: the job that was saved. */
    savedJob: (name: string) => string
    undo: string
    undone: string
    undoFailed: string
  }
}

export interface UserDeviceBadgeCopy {
  /** On a tool row whose call ran on the user's computer (`device: "user"`). */
  badge: string
  badgeHint: string
  /** The card a remote agent's first reach for this computer raises (it has not been asked yet). */
  /** *agent* is its name, *machine* the saved connection it runs on. */
  askTitle: (agent: string, machine: string) => string
  askBody: string
  allow: string
  deny: string
  askFailed: string
}
