import type { CronControlCopy } from './types_cron_control'

export const esCronControl: CronControlCopy = {
  stop: 'Detener',
  stopping: 'Deteniendo…',
  stopped: 'Ejecución cancelada',
  finishedFirst: 'La ejecución terminó antes de detenerse',
  nothingToStop: 'No hay ninguna ejecución en curso',
  failedStop: 'No se pudo detener la ejecución',
  lastCancelled: (reason: string) => (reason ? `Última ejecución cancelada: ${reason}` : 'Última ejecución cancelada'),
  catchUpLabel: 'Ejecuciones perdidas',
  catchUpHint: 'Qué hacer con las ejecuciones perdidas mientras Hermes no estaba en marcha.',
  allowVaultUnlock: 'Permitir que esta tarea solicite desbloquear una bóveda',
  allowVaultUnlockHint: 'Continúa desde el historial de ejecuciones si la tarea necesita Bitwarden o 1Password.',
  continueVaultUnlock: 'Continuar',
  vaultUnlockWaiting: backend => `Esperando el desbloqueo de ${backend}`,
  catchUpChoices: {
    default: 'Usar el valor predeterminado',
    run: 'Ejecutar una vez al volver',
    skip: 'Omitirlas'
  }
}
