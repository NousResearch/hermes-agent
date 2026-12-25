export interface ApprovalCopy {
  gatewayDisconnected: string
  sendFailed: string
  alreadyAnswered: string
  permanentUnconfirmed: string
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
  /** Heard, not seen: a card's spoken name and description, and the one live line per arrival / answer. */
  spoken: {
    asksCommand: (requester: string) => string
    asksAccess: (requester: string) => string
    asksNetwork: (requester: string) => string
    position: (index: number, total: number) => string
    needed: (card: string) => string
    runLasts: (run: string) => string
    allowLasts: (allow: string, until: string) => string
    approvedOnce: (target: string) => string
    allowed: (target: string) => string
    allowedSession: (target: string) => string
    alwaysAllowed: (target: string) => string
    rejected: (target: string) => string
    denied: (target: string) => string
  }
  /** The tool row badge for a call that ran on the user's computer, and the first-use card. */
  device: UserDeviceBadgeCopy
  /** A write to a guarded file (`ApprovalRequest.fileDiff`): the card shows the diff. */
  fileEdit: {
    title: string
    partial: string
  }
  spend: {
    title: string
    timedOutSystemLine: string
  }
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
  /** The subagent a card comes from: *name* is its task text. */
  requestedBy: (name: string) => string
  /** The same name when *more* other askers wait on this one answer. */
  requestedByMore: (name: string, more: number) => string
  /** On a command card: the machine the command will run on (`runs_on`). */
  runsOn: ApprovalRunsOnCopy
  boundary: ApprovalBoundaryCopy
}

/** The facts under the runs-on line (approval/boundary.py), each labelled by how Hermes knows it. */
export interface ApprovalBoundaryCopy {
  hostLabel: string
  toolHost: string
  device: string
  availabilityLabel: string
  availability: Record<'verified' | 'configured' | 'unavailable' | 'unknown', string>
  unavailableNotice: string
  filesLabel: string
  files: Record<'host' | 'device' | 'unknown', string>
  filesNone: string
  /** The listed mounts past the ones the card draws. */
  filesMore: (count: number) => string
  hostAccess: string
  networkLabel: string
  network: Record<'unrestricted' | 'on' | 'off' | 'unknown', string>
  source: Record<'verified' | 'configured' | 'unknown', string>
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
  /** Where the answer is not kept (`savesUserDeviceAnswer`), so there is no setting to turn back on. */
  askBodyUnsaved: string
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
