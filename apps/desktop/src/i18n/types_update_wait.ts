/** Backend update pre-flight and active-work wait copy. */
export interface UpdateWaitCopy {
  preflightHeading: (count: number) => string
  preflightBody: string
  /** Windows app update: Hermes closes, waits up to 10 minutes for the work, then stops it. */
  windowsAppBody: string
  /** macOS/Linux source update: Hermes closes and waits for the work. */
  sourceAppBody: string
  /** Follows sourceAppBody where the update can stop the work: what stopping costs. */
  sourceStopNote: string
  sourceConfirmBody: string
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
