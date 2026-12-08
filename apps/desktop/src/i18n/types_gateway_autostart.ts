/** Copy for this computer's gateway login service: the onboarding switch and the Settings row. */
export interface GatewayAutostartCopy {
  /** Group heading ("Startup") for the Settings section. */
  sectionTitle: string
  /** "Run Hermes in the background at login": the one visible line; the explanation lives in `tooltip`. */
  title: string
  /** The ⓘ tooltip: what keeps working, and what the user must do when it is off. Names routines and
   *  phone connections (never "scheduled tasks"). */
  tooltip: string
  /** Appended to the tooltip outside Settings, naming where the switch lives. The redesign overlay
   *  names its own Settings path. */
  changeLater: string
  /** Accessible name of the ⓘ button. */
  infoLabel: string
  /** Quiet monospace line in Settings naming the OS supervisor while the service is active. */
  status: {
    updating: string
    activeLaunchd: string
    activeSystemd: string
    activeWindows: string
    activeGeneric: string
  }
  /** Toast when onboarding could not apply the choice; onboarding still finishes. */
  applyFailed: string
  loadFailed: string
  saveFailed: string
  /** Why the switch cannot change here, keyed by the CLI's `reason`. */
  unavailable: {
    managed: string
    aliasUnavailable: string
    container: string
    unsupported: string
  }
}
