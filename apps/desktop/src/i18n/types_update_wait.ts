/** Backend update pre-flight and active-work wait copy. */
export interface UpdateWaitCopy {
  preflightHeading: (count: number) => string
  preflightBody: string
  /** Windows app update: Hermes closes, waits up to 10 minutes for the work, then stops it. */
  windowsAppBody: string
  /** macOS and Linux app update: Hermes closes, and `hermes update` waits for the work (`agent.restart_after_turn_timeout`). */
  thisDeviceBody: string
  /** The same with `--force`: what happens to each kind of work. */
  thisDeviceForceBody: string
  preflightErrorHeading: string
  retryCheck: string
  updateWhenIdle: string
  waitingTitle: string
  waitingBody: string
  waitingCountdown: (remaining: string) => string
  waitingForAnswer: string
  openChat: string
  continueInBackground: string
  cancelUpdate: string
  cancelling: string
  cancelUnavailable: string
  forceAction: string
  forceConfirmTitle: string
  forceConfirmBody: (count: number) => string
  forceConfirmAction: string
  forcing: string
  keepWaiting: string
  pillHint: (count: number) => string
  pillTooltip: (count: number) => string
  kindChat: string
  kindRoutine: string
  kindSubagent: string
  kindProcess: string
  kindApi: string
  kindDeferred: string
  kindMutation: string
  kindNotice: string
  kindBackgroundPrompt: string
  kindSideQuestion: string
  kindPreviewRestart: string
  kindWork: string
}
