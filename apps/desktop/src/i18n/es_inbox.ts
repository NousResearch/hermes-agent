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
  resultGone: 'Este resultado ya no está en la bandeja de entrada.',
  waiting: {
    title: 'Esperan tu respuesta',
    count: (count: number) => `${count} esperan tu respuesta`,
    kinds: {
      approval: 'Aprobación',
      card: 'Tarjeta bloqueada',
      lost_turn: 'Turno interrumpido',
      question: 'Pregunta'
    },
    blocks: {
      chat: () => 'Este chat espera tu respuesta',
      nothing: () => 'El chat siguió con otro trabajo',
      queue: (held: number) => `Este chat está detenido. Mensajes en espera: ${held}`,
      task: (held: number) => `La tarjeta está detenida. Tarjetas en espera: ${held}`,
      turn: () => 'El turno en curso espera tu respuesta'
    },
    choices: {
      once: 'Permitir una vez',
      session: 'Permitir en este chat',
      deny: 'Denegar',
      discard: 'Soltar'
    },
    untitled: 'Chat sin título',
    answerLabel: 'Tu respuesta',
    openChat: 'Abrir chat',
    dismiss: 'Descartar pregunta',
    alreadyAnswered: (answer: string) => `Ya respondida: ${answer}`,
    inChat: 'Ya has escrito en este chat desde entonces y la pregunta está cerrada. Responde allí si aún importa.',
    seeChat: 'Esta solicitud tiene detalles que no caben aquí. Abre el chat para permitirla.',
    gone: 'Ya no espera tu respuesta: se respondió, caducó o el chat ya no existe.',
    answerFailed: 'No se pudo enviar la respuesta'
  }
}
