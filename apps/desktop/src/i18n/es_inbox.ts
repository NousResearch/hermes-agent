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
  markAll: 'Marcar todo como leído',
  markedAllTitle: 'Todo marcado como leído',
  markedAllBody: 'Todos los resultados de esta carpeta están leídos.'
}
