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
  /** A chat's "Continue on another device" item and the dialog with its QR code and link. */
  handoff: SessionHandoffTranslations
}

export interface SessionHandoffTranslations {
  title: string
  description: string
  loading: string
  qrAlt: string
  /** How long the link still works, already formatted (`9:58`). */
  expiresIn: (time: string) => string
  expired: string
  newLink: string
  copyLink: string
  copyFailed: string
  failed: string
  /** Why there is no link: the Webapp is off, served to this computer only, or not served now. */
  reasons: Record<'local_only' | 'off' | 'unavailable', string>
  openSettings: string
}
