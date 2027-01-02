import type { InboxCopy } from './types_inbox'

export const esInbox: InboxCopy = {
  title: 'Bandeja de entrada',
  unreadCount: (count: number) => `${count} sin leer`,
  loading: 'Cargando la bandeja de entrada…',
  loadFailed: 'No se pudo cargar la bandeja de entrada',
  unsupported:
    'El Hermes al que está conectada esta app no ofrece la bandeja de entrada. Si es una versión antigua, actualízalo y vuelve a intentarlo.',
  emptyTitle: 'Aún no hay resultados',
  emptyDesc:
    'Esta bandeja de entrada muestra los resultados que las tareas programadas envían aquí. Consulta la configuración de entrega y las ejecuciones recientes de una tarea en Tareas programadas.',
  running: 'En curso',
  all: 'Todos',
  unread: 'Sin leer',
  caughtUp: 'Estás al día',
  showAll: 'Mostrar todos los resultados',
  earlierResults: (count: number) => `${count} ${count === 1 ? 'resultado anterior' : 'resultados anteriores'}`,
  failedCount: (count: number) => `${count} con error`,
  runningCount: (count: number) => `${count} en curso`,
  noPreview: 'Terminó sin respuesta.',
  rowActions: (name: string) => `Acciones para ${name}`,
  refresh: 'Actualizar',
  refreshing: 'Actualizando…',
  markReadFailed: 'No se pudo marcar el resultado como leído',
  markAllReadFailed: 'No se pudieron marcar todos los resultados como leídos',
  newResultsTitle: (count: number) => `${count} resultados nuevos de tareas programadas`,
  newResultsBody: 'Abre la bandeja de entrada para leerlos.',
  resultGone: 'Este resultado ya no está en la bandeja de entrada.'
}
