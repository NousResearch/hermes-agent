import type { InboxCopy } from './types_inbox'

export const esInbox: InboxCopy = {
  fromChat: 'En tu chat',
  messageGone: 'Ese mensaje ya no está en el chat. Puede que se haya eliminado o resumido.',
  openFailed: 'No se pudo abrir ese chat',
  hermesEntry: 'Hermes',
  hermesEntryHint: 'Tu chat de siempre',
  title: 'Bandeja de entrada',
  unreadCount: (count: number) => `${count} sin leer`,
  loading: 'Cargando la bandeja de entrada…',
  loadFailed: 'No se pudo cargar la bandeja de entrada',
  emptyTitle: 'Aún no hay resultados',
  emptyDesc:
    'Mensajes de Hermes y de tus bots, y resultados que tus tareas programadas envían aquí. Revisa la entrega y las ejecuciones recientes de una tarea en Tareas programadas.',
  running: 'En curso',
  unread: 'Sin leer',
  noPreview: 'Terminó sin respuesta.',
  refresh: 'Actualizar',
  refreshing: 'Actualizando…',
  markReadFailed: 'No se pudo marcar el resultado como leído',
  newResultsTitle: (count: number) => `${count} resultados nuevos de tareas programadas`,
  newResultsBody: 'Abre la bandeja de entrada para leerlos.'
}
