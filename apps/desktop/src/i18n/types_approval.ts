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
  /** The card a remote agent's `device.authorize` raises in Ask every time mode, and the tool row badge. */
  device: DeviceConsentCopy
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

export interface DeviceConsentCopy {
  title: string
  allowOnce: string
  allowSession: string
  deny: string
  /** On a tool row whose call ran on the user's computer (`device: "user"`). */
  badge: string
  badgeHint: string
  sendFailed: string
}
