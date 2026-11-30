import type { CronControlCopy } from './types_cron_control'

export const deCronControl: CronControlCopy = {
  stop: 'Stoppen',
  stopping: 'Wird gestoppt…',
  stopped: 'Lauf abgebrochen',
  finishedFirst: 'Lauf war vor dem Stoppen fertig',
  nothingToStop: 'Kein Lauf aktiv',
  failedStop: 'Lauf konnte nicht gestoppt werden',
  lastCancelled: (reason: string) => (reason ? `Letzter Lauf abgebrochen: ${reason}` : 'Letzter Lauf abgebrochen'),
  catchUpLabel: 'Verpasste Läufe',
  catchUpHint: 'Was mit Läufen geschieht, die verpasst wurden, während Hermes nicht lief.',
  allowVaultUnlock: 'Dieser Aufgabe erlauben, eine Tresorentsperrung anzufordern',
  allowVaultUnlockHint: 'Setze den Lauf im Verlauf fort, wenn die Aufgabe Bitwarden oder 1Password benötigt.',
  continueVaultUnlock: 'Fortfahren',
  vaultUnlockWaiting: backend => `Warten auf das Entsperren von ${backend}`,
  catchUpChoices: {
    default: 'Standard verwenden',
    run: 'Einmal nachholen',
    skip: 'Überspringen'
  }
}
