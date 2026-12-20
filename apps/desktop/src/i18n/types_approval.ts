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
  /** On a tool row whose call ran on the user's computer (`device: "user"`). */
  device: UserDeviceBadgeCopy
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
  badge: string
  badgeHint: string
}
