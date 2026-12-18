// Settings ▸ Backup & Transfer; `Translations.settings.backup`.
export interface BackupTransferTranslations {
  intro: string
  /** ⌘K rows that open this page. */
  backupCommand: string
  transferCommand: string
  backupTitle: string
  backupHelp: string
  /** Why backup and transfer are off on a machine whose settings live in remote configuration. */
  unavailableHere: string
  backup: string
  backupRunning: string
  backupSaved: string
  backupKept: (path: string) => string
  backupFailed: string
  transferTitle: string
  transferHelp: string
  signInTitle: string
  signInHelp: string
  signIn: string
  /** Signed in to Nous Portal, but the login predates the Hermes Cloud scope: one re-consent. */
  allowAccessTitle: string
  allowAccessHelp: string
  allowAccess: string
  /** The Webapp has no portal window: sign-in happens in Settings ▸ Providers. */
  signInWebappHelp: string
  openProviders: string
  pickOrg: string
  chooseAgent: string
  provisioning: string
  down: string
  noAgentsTitle: string
  noAgentsHelp: string
  openPortal: string
  newAgentTitle: string
  machinesNotListed: string
  newAgentHelp: string
  /** The card above the transfer: why move to Hermes Cloud. */
  pitchTitle: string
  pitchPoints: string[]
  /** The pick step: this computer's agents, each ticked, with a rename field on a collision. */
  agentsTitle: string
  /** A local agent whose name the cloud machine already uses. */
  collision: (cloud: string, name: string) => string
  invalidName: string
  duplicateName: string
  /** Label of an agent's rename field. */
  renameLabel: (agent: string) => string
  copyAgents: (count: number, cloud: string) => string
  botNote: (agent: string) => string
  cancel: string
  stepBackup: string
  stepUpload: string
  stepRestore: (agent: string) => string
  doneTitle: string
  doneAgents: (count: number, cloud: string) => string
  /** `providers`: the sign-ins the agents had here, already joined for the locale; they never travel. */
  signInsAgain: (providers: string, cloud: string) => string
  /** An agent the cloud machine refused (its name was taken meanwhile); nothing was written for it. */
  notAdded: (name: string, error: string) => string
  /** `bots`: the platforms the transfer switched off, already joined for the locale ("Telegram and Discord"). */
  botsOff: (bots: string, agent: string) => string
  /** `count`: how many scheduled jobs the transfer brought over paused (at least 1). */
  routinesPaused: (count: number, agent: string) => string
  undo: string
  undoing: string
  openAgent: string
  undoneTitle: string
  undoneHelp: (agent: string) => string
  startAgain: string
  errorTitle: string
  restoreUnknown: string
  sourceChanged: string
  partialHelp: (agent: string) => string
  retry: string
}
