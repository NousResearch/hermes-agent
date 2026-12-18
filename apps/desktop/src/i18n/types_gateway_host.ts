// Settings → Gateways copy for a renderer that cannot change its connection: a Desktop whose
// bridge exposes no gateway settings, and the Webapp, bound to the host that serves it. Plus
// Settings → Web Access, which turns on the Webapp this machine's gateway serves.
// `Translations['settings']['gateway']` spreads this in.
export interface GatewayHostTranslations {
  unavailableTitle: string
  unavailableDesc: string
  webappHostTitle: string
  webappHostDesc: string
  /** Finishing a saved gateway's sign-in from the address a browser on another machine landed on. */
  webappOauthPaste: { title: string; description: string; placeholder: string; finish: string; failed: string }
  webAccess: WebAccessTranslations
  userDevice: UserDeviceSettingsTranslations
}

/** Agent settings ▸ Safety ▸ This computer: whether this agent, on another machine, may act on this one. */
export interface UserDeviceSettingsTranslations {
  section: string
  title: string
  description: string
  /** The Overview row's second line, under the section title. */
  overviewDescription: string
  /** The detected OS and the shell commands run with. */
  status: (os: string, shell: string) => string
  noGitBash: string
  computerUseOn: string
  computerUseOff: string
  /** Under the switch while the user has not answered for this agent (it reads Off until then). */
  notAsked: string
  failed: string
}

export interface WebAccessTranslations {
  title: string
  intro: string
  failed: string
  running: string
  stopped: string
  starting: string
  stopping: string
  restartNeeded: string
  unavailable: string
  notRunningDetail: string
  needsNous: string
  runningLan: string
  runningPublic: string
  runningLocal: string
  pendingOn: string
  pendingOff: string
  unavailableDetail: (reason: string) => string
  restartBusy: string
  restartFailed: string
  /** A restart that exited without replacing the gateway, with the last line it wrote. */
  restartFailedBecause: (reason: string) => string
  startTimedOut: string
  stopTimedOut: string
  /** What a Start in flight is doing: `preparing` until the backend names a step. */
  startStages: Record<'building' | 'preparing' | 'registering' | 'restarting', string>
  /** How long the Start has run, already formatted (`45s`, `1:23`). */
  startElapsed: (time: string) => string
  start: string
  stop: string
  restartGateway: string
  modeLan: string
  modeLanDetail: (url: string) => string
  lanUnencrypted: string
  noLan: string
  modePublic: string
  modePublicDetail: (port: number) => string
  /** The served sign-in can admit more than one account (`providers`: their names, comma-joined). */
  multiAccount: (providers: string) => string
  /** Label of the docs link on that warning. */
  multiAccountDocs: string
  viewers: WebAccessViewersTranslations
}

/** Settings ▸ Web access ▸ Signed-in devices: each device signed in to this machine, signed out one at a time. */
export interface WebAccessViewersTranslations {
  title: string
  intro: string
  empty: string
  failed: string
  /** `user` is the signed-in account, `provider` the sign-in method. */
  account: (user: string, provider: string) => string
  /** `time` is already formatted for the locale. */
  lastContact: (time: string) => string
  openConnections: (count: number) => string
  /** What a signed-in device may do. */
  fullAccess: string
  signedOut: string
  signOut: string
  /** A sign-in method whose devices share one credential, so none can be signed out alone. */
  sharedLimit: (provider: string) => string
  confirmTitle: (device: string) => string
  confirmDescription: (device: string, user: string) => string
  /** Why the sign-out failed; `reason` is the backend's text. */
  revokeFailed: (reason: string) => string
  revoked: (device: string) => string
}
