/** Copy for this computer's gateway login service: onboarding checkbox and the Settings row. */
export interface GatewayAutostartCopy {
  /** Group heading ("Startup") for the Settings section and SetupGuide. */
  sectionTitle: string
  /** "Start Hermes at login" */
  title: string
  /** Shown when enabled; names mobile, messaging and routines (never "scheduled tasks"). */
  description: string
  /** Shown when disabled so the user immediately sees what turning it off gives up. */
  descriptionOff: string
  /** Live monospace status line in Settings showing the OS supervisor backing this toggle. */
  status: {
    updating: string
    off: string
    activeLaunchd: string
    activeSystemd: string
    activeWindows: string
    activeGeneric: string
  }
  /** Toast when onboarding could not apply the choice; onboarding still finishes. */
  applyFailed: string
  loadFailed: string
  saveFailed: string
  /** Why the toggle cannot change here, keyed by the CLI's `reason`. */
  unavailable: {
    managed: string
    aliasUnavailable: string
    container: string
    unsupported: string
  }
}
