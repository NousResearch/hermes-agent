/** Terminal menu: a project's reviewed command presets (`.hermes/commands.json`). */
export interface ProjectCommandsCopy {
  /** The terminal menu's name when it holds only project commands. */
  menu: string
  /** Menu section heading; `project` is the worktree's folder name. */
  heading: (project: string) => string
  /** Menu item when the file has not been reviewed on this device. */
  review: string
  /** Menu item when the file changed since it was reviewed. */
  reviewChanged: string
  reviewTitle: string
  reviewIntro: (file: string) => string
  reviewChangedIntro: (file: string) => string
  /** Confirm button: trust exactly this version of the file. */
  trust: string
  folder: string
  environment: string
  platforms: string
  allPlatforms: string
  /** No environment variables. */
  none: string
  neverRun: string
  /** `when` is a short local time or date. */
  lastPassed: (when: string) => string
  lastFailed: (code: string, when: string) => string
  /** Entries in the file that were ignored because they break a rule. */
  skipped: (count: number) => string
  invalid: string
  tooLarge: string
  /** Toast when the picked command left the file before it could run. */
  missing: (label: string) => string
  /** Written in the terminal tab when the command ends. */
  exited: (label: string, code: string) => string
}
