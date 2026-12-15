import type { InboxCopy } from './types_inbox'

export const esInbox: InboxCopy = {
  title: 'Bandeja de entrada',
  unreadCount: (count: number) => `${count} sin leer`,
  loading: 'Cargando la bandeja de entrada…',
  loadFailed: 'No se pudo cargar la bandeja de entrada',
  emptyTitle: 'Aún no hay resultados',
  emptyDesc:
    'Esta bandeja de entrada muestra los resultados que las tareas programadas de este perfil envían aquí. Consulta la configuración de entrega y las ejecuciones recientes de una tarea en Tareas programadas.',
  running: 'En curso',
  unread: 'Sin leer',
  noPreview: 'Terminó sin respuesta.',
  refresh: 'Actualizar',
  refreshing: 'Actualizando…',
  markReadFailed: 'No se pudo marcar el resultado como leído',
  newResultsTitle: (count: number) => `${count} resultados nuevos de tareas programadas`,
  newResultsBody: 'Abre la bandeja de entrada para leerlos.',
  needsReview: 'Pendiente de revisar',
  markReviewed: 'Marcar como revisado',
  reopen: 'Reabrir',
  reviewFailed: 'No se pudo guardar la revisión',
  archived: 'Archivado',
  older: 'Mostrar resultados anteriores',
  olderFailed: 'No se pudieron cargar los resultados anteriores',
  summary: (unread: number, needsReview: number, kept: number) =>
    `${unread} sin leer · ${needsReview} por revisar · ${kept} guardados`,
  alertNotOpenedTitle: 'No se pudo abrir ese resultado',
  alertResultRemoved: 'Este resultado se eliminó. En su lugar se abrió la bandeja de entrada de su agente.',
  alertOtherOwner: (profile: string) => `Este resultado pertenece al agente ${profile}. Cambia a él para abrir el resultado.`,
  alertUnavailable: 'No se pudo comprobar el resultado ahora. En su lugar se abrió su bandeja de entrada.'
}
