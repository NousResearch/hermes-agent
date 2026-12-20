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
  /** A connector call's effect on its card (`ApprovalRequest.effect`). */
  effect: ApprovalEffectCopy
  /** The tool row badge for a call that ran on the user's computer, and the first-use card. */
  device: UserDeviceBadgeCopy
  /** On a command card: the machine the command will run on (`runs_on`). */
  runsOn: ApprovalRunsOnCopy
}

export interface ApprovalRunsOnCopy {
  /** `device`: the user's own computer, through this app. */
  device: string
  deviceHint: string
  /** Any other backend that is not the agent's own machine. */
  ssh: string
  docker: string
  sandbox: string
  other: (name: string) => string
  agentHint: string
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

export interface ApprovalEffectCopy {
  sendsTo: string
  draftFor: string
  draftNotSent: string
  deletesIn: string
  actsAs: string
  accountUnknown: string
  undoable: string
  notUndoable: string
  recipientsUnread: string
  undoUnknown: string
  unread: string
}
