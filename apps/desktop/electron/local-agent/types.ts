/** The local agent Hermes Light can add to this computer. The one contract shared by the main
 *  process, the preload bridge and the renderer. */

export type LocalAgentStatus =
  /** `install` downloads the agent. */
  | 'available'
  /** Another Hermes install is already here; `install` uses it instead of downloading. */
  | 'existing'
  | 'downloading'
  | 'installing'
  | 'ready'
  /** Installed, but its files are gone or broken. `install` downloads them again. */
  | 'damaged'
  | 'removing'
  /** This release has no agent to download. */
  | 'unavailable'

/** `busy`: the agent is working. `in-use`: another program runs from its files. `incompatible`: saved
 *  data needs a newer Hermes. `verify`: the download was damaged. */
export type LocalAgentError = 'busy' | 'failed' | 'in-use' | 'incompatible' | 'network' | 'space' | 'verify'

export interface LocalAgentState {
  status: LocalAgentStatus
  /** Download size in bytes, when known. */
  size: null | number
  /** Disk space in bytes the installed agent takes, when known. */
  installedSize: null | number
  /** Bytes downloaded so far. */
  received: number
  /** The agent belongs to another install: removing it here only disconnects it. */
  borrowed: boolean
  /** Installed version. */
  version: null | string
  error: LocalAgentError | null
  /** The main process's own words for `error`, for logs and untranslated detail. */
  detail: null | string
}

/** `install` resolves once the download has started; progress arrives through `onChanged`.
 *  `repair` replaces an agent that looks intact but does not start.
 *  `start` makes the installed agent the main one and leaves first-run setup. */
export type LocalAgentAction = 'cancel' | 'install' | 'remove' | 'repair' | 'start' | 'state'

export interface LocalAgentAutostart {
  available: boolean
  enabled: boolean
}

export interface LocalAgentBridge {
  act: (action: LocalAgentAction) => Promise<LocalAgentState>
  onChanged: (callback: (state: LocalAgentState) => void) => () => void
  /** Whether the installed agent starts at login. Works from a window on any machine. */
  autostart: () => Promise<LocalAgentAutostart>
  setAutostart: (enabled: boolean) => Promise<LocalAgentAutostart>
}
