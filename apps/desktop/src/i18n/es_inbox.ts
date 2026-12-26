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
  sidebarLayout: 'Diseño con barra lateral',
  results: 'Resultados de la bandeja',
  selectPrompt: 'Selecciona un resultado para leerlo.',
  openChat: 'Abrir chat',
  viewRun: 'Ver ejecución',
  runningNote: 'Aún en ejecución. Puedes verla y responder cuando termine.',
  searchResults: 'Buscar resultados',
  searchPlaceholder: 'Buscar resultados',
  unreadOnly: 'Solo no leídos',
  noMatches: 'Ningún resultado coincide con tu búsqueda.',
  clearSearch: 'Borrar búsqueda',
  noUnread: 'No hay resultados sin leer.',
  backToChats: 'Volver a los chats',
  openTable: 'Abrir la tabla de la bandeja de entrada'
}
