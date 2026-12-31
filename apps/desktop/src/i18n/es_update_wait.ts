import type { UpdateWaitCopy } from './types_update_wait'

export const esUpdateWait: UpdateWaitCopy = {
  preflightHeading: count => (count === 1 ? '1 tarea activa en curso' : `${count} tareas activas en curso`),
  preflightBody:
    'El trabajo en curso nunca se interrumpe. Iniciar la actualización ahora espera a que terminen antes de reiniciar.',
  windowsAppBody:
    'Hermes se cierra mientras esto termina, durante un máximo de 10 minutos; después se actualiza y vuelve a abrirse. Lo que siga en curso pasado ese tiempo se detiene.',
  thisDeviceBody:
    'Hermes se cierra y deja que esto termine primero, durante unos 30 minutos como máximo de forma predeterminada; después se actualiza y vuelve a abrirse. La actualización no detiene nada de esto.',
  thisDeviceForceBody:
    'Las respuestas de chat de esta app y las ejecuciones programadas se cortan y no se repiten. Los comandos en segundo plano se terminan. Los subagentes en segundo plano continúan tras el reinicio solo si delegation.auto_resume está activado.',
  preflightErrorHeading: 'No se pudo comprobar si hay tareas activas',
  retryCheck: 'Reintentar comprobación',
  updateWhenIdle: 'Actualizar al quedar inactivo',
  waitingTitle: 'Esperando a que termine el trabajo activo',
  waitingBody: 'El trabajo en curso nunca se interrumpe. La actualización continuará automáticamente cuando termine.',
  waitingCountdown: remaining => `Ventana de espera: quedan ${remaining}`,
  waitingForAnswer: 'Necesita tu respuesta',
  openChat: 'Abrir chat',
  continueInBackground: 'Continuar en segundo plano',
  cancelUpdate: 'Cancelar actualización',
  cancelling: 'Cancelando…',
  cancelUnavailable: 'La actualización ya comenzó a aplicarse y ya no se puede cancelar.',
  forceAction: 'Detener trabajo activo y actualizar ahora',
  forceConfirmTitle: '¿Detener el trabajo activo y actualizar ahora?',
  forceConfirmBody: count =>
    count === 1
      ? 'Esto interrumpe 1 tarea en ejecución para que el backend se reinicie de inmediato.'
      : `Esto interrumpe ${count} tareas en ejecución para que el backend se reinicie de inmediato.`,
  forceConfirmAction: 'Detener y actualizar ahora',
  forcing: 'Deteniendo trabajo activo…',
  keepWaiting: 'Seguir esperando',
  pillHint: count => (count > 0 ? `esperando · ${count}` : 'esperando'),
  pillTooltip: count =>
    count === 1
      ? 'Actualización del backend esperando 1 tarea activa — haz clic para ver'
      : `Actualización del backend esperando ${count} tareas activas — haz clic para ver`,
  kindChat: 'Chat activo',
  kindRoutine: 'Rutina en ejecución',
  kindSubagent: 'Subagente',
  kindProcess: 'Comando en segundo plano',
  kindApi: 'Solicitud de API',
  kindDeferred: 'Trabajo pendiente de un turno anterior',
  kindMutation: 'Cambio en un chat',
  kindNotice: 'Resultado de un subagente por entregar',
  kindBackgroundPrompt: 'Prompt en segundo plano',
  kindSideQuestion: 'Pregunta aparte',
  kindPreviewRestart: 'Reinicio de la vista previa',
  kindWork: 'Tarea activa'
}
