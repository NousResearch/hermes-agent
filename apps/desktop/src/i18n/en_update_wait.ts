import type { UpdateWaitCopy } from './types_update_wait'

export const enUpdateWait: UpdateWaitCopy = {
  preflightHeading: count => (count === 1 ? '1 active task is running' : `${count} active tasks are running`),
  preflightBody:
    'Live work is never interrupted. Starting the update now waits for these to finish before restarting.',
  windowsAppBody:
    'Hermes closes while this finishes, for up to 10 minutes, then updates and reopens. Anything still running after that is stopped.',
  sourceAppBody:
    'Hermes closes and waits for this to finish, usually for up to 30 minutes, then updates and reopens.',
  sourceStopNote:
    'If you stop it instead, replies cut off in this app or a terminal do not continue on their own: send your message again.',
  sourceConfirmBody:
    'This stops everything Hermes is running on this computer, including anything started since this list appeared.',
  preflightErrorHeading: 'Could not check for active tasks',
  retryCheck: 'Retry check',
  updateWhenIdle: 'Update when idle',
  waitingTitle: 'Waiting for active work to finish',
  waitingBody: 'Live work is never interrupted. The update will continue automatically once these finish.',
  waitingCountdown: remaining => `Waiting window: ${remaining} left`,
  waitingForAnswer: 'Needs your answer',
  openChat: 'Open chat',
  continueInBackground: 'Continue in background',
  cancelUpdate: 'Cancel update',
  cancelling: 'Cancelling…',
  cancelUnavailable: 'The update has already started applying and can no longer be cancelled.',
  forceAction: 'Stop active work & update now',
  forceConfirmTitle: 'Stop active work and update now?',
  forceConfirmBody: count =>
    count === 1
      ? 'This interrupts 1 running task so the backend can restart immediately.'
      : `This interrupts ${count} running tasks so the backend can restart immediately.`,
  forceConfirmAction: 'Stop & update now',
  forcing: 'Stopping active work…',
  keepWaiting: 'Keep waiting',
  pillHint: count => (count > 0 ? `waiting · ${count}` : 'waiting'),
  pillTooltip: count =>
    count === 1
      ? 'Backend update waiting on 1 active task — click to view'
      : `Backend update waiting on ${count} active tasks — click to view`,
  kindChat: 'Active chat',
  kindRoutine: 'Scheduled task',
  kindSubagent: 'Subagent',
  kindProcess: 'Background command',
  kindApi: 'API request',
  kindDeferred: 'Work left from an earlier turn',
  kindMutation: 'Change to a chat',
  kindNotice: 'Subagent result to deliver',
  kindBackgroundPrompt: 'Background prompt',
  kindSideQuestion: 'Side question',
  kindPreviewRestart: 'Preview restart',
  kindWork: 'Active task'
}
