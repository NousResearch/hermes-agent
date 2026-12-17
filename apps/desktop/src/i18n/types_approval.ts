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
  /** On a tool row whose call ran on the user's computer (`device: "user"`). */
  device: UserDeviceBadgeCopy
}

export interface UserDeviceBadgeCopy {
  badge: string
  badgeHint: string
}
