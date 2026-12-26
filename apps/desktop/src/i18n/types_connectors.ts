export interface ConnectorCardTranslations {
  title: string
  connect: string
  skip: string
  skipRemaining: string
  cancel: string
  retry: string
  grant: string
  connected: string
  checking: string
  notConnected: string
  skipped: string
  disabled: string
  failed: string
  needsAuth: string
  opening: string
  waiting: string
  timeout: string
  refresh: string
  connectError: string
  signInTabBlocked: string
  connectErrorFor: (app: string) => string
  unavailable: string
  ownerMissing: string
  search: string
  empty: string
  disclaimer: string
  execution: string
  setup: (server: string) => string
  openInBrowser: string
  setupCancel: string
  authorizedToolsUnavailable: string
  required: string
  namedAccount: (app: string, alias: string) => string
  renameAccount: string
  directory: ConnectorDirectoryTranslations
  access: {
    readOnly: string
    portal: string
    appsDescription: string
    addApp: string
    connectApp: string
    allApps: string
    noApps: string
    addAgent: string
    give: string
    all: string
    local: string
    other: string
    added: (date: string) => string
    cloud: string
    same: (name: string) => string
    follow: (name: string) => string
    read: string
    readWrite: string
    full: string
    turnedOff: string
    switchOff: string
    /** `cloud`: nobody can sign that agent in again from here. */
    switchOffConfirm: (name: string, cloud: boolean) => string
    tooMany: (seconds: string) => string
    watch: string
    write: string
    delete: string
    canDelete: string
    applying: string
    loadFailed: string
    none: string
    account: (name: string) => string
  }
  /** The Watch card (`manage_connections` watch). Its buttons and title come from the backend. */
  watchCard: {
    /** Another agent already watches the same thing. */
    alreadyOn: (agent: string) => string
    started: string
    failed: string
  }
  grantCard: GrantCardTranslations
}

/** The Agent Grant card (`manage_connections` request_access). */
export interface GrantCardTranslations {
  account: string
  allow: string
  /** Opens the Portal page, when this app is not signed in to answer here. */
  review: string
  /** The request was already answered in another window or on the web. */
  answered: string
  /** The request is on a Portal this app does not use, so it opened nothing. */
  otherPortal: (address: string) => string
  failed: string
}

/** The chat's directory card (`manage_connections` display) and the line it collapses to. */
export interface ConnectorDirectoryTranslations {
  suggested: string
  allApps: string
  receiptConnected: (apps: string) => string
  receiptNone: string
  receiptTimedOut: string
  /** A tile whose sign-in is open in the browser. */
  finishInBrowser: string
  /** A tile whose sign-in failed; clicking it starts the same sign-in again. */
  signInFailed: string
}

export interface ConnectorAccountsTranslations {
  heading: string
  count: (count: number) => string
  addAnother: string
  aliasLabel: string
  aliasHint: string
  aliasInvalid: string
  aliasTaken: string
  add: string
  rename: string
  renameLabel: (name: string) => string
  renameGone: string
  remove: string
  removeTitle: (app: string, name: string) => string
  removeBody: string
  retiredCount: (count: number) => string
  status: {
    expired: string
    failed: string
    inactive: string
    pending: string
    retired: string
    revoked: string
  }
}
