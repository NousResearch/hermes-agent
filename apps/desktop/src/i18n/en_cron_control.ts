import type { CronControlCopy } from './types_cron_control'

export const enCronControl: CronControlCopy = {
  stop: 'Stop',
  stopping: 'Stopping…',
  stopped: 'Run cancelled',
  finishedFirst: 'Run finished before it could stop',
  nothingToStop: 'No run in flight',
  failedStop: 'Could not stop the run',
  lastCancelled: (reason: string) => (reason ? `Last run cancelled: ${reason}` : 'Last run cancelled'),
  catchUpLabel: 'Missed runs',
  catchUpHint: 'What to do with runs missed while Hermes was not running.',
  allowVaultUnlock: 'Allow this job to request a vault unlock',
  allowVaultUnlockHint: 'Continue from Run History if the job needs Bitwarden or 1Password.',
  continueVaultUnlock: 'Continue',
  vaultUnlockWaiting: backend => `Waiting for ${backend} unlock`,
  catchUpChoices: {
    default: 'Use the default',
    run: 'Run once when back',
    skip: 'Skip them'
  }
}
