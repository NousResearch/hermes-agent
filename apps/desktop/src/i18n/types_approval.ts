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
  /** On a tool row whose call ran on the user's computer (`device: "user"`). */
  device: UserDeviceBadgeCopy
}

export interface UserDeviceBadgeCopy {
  badge: string
  badgeHint: string
}

export interface ApprovalEffectCopy {
  sendsTo: string
  draftFor: string
  draftNotSent: string
  deletesIn: string
  nobodyNamed: string
  actsAs: string
  accountUnknown: string
  undoable: string
  notUndoable: string
  undoUnknown: string
  unread: string
}
