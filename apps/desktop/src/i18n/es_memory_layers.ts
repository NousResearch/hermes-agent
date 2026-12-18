import type { MemoryLayersTranslations } from './types_memory_layers'

export const esMemoryLayers: MemoryLayersTranslations = {
  activeProvider: 'Proveedor de memoria activo',
  selectedProvider: 'Proveedor de memoria seleccionado',
  selectedDesc: current =>
    `Aún no está activo: las sesiones siguen usando ${current} hasta que se guarde esta elección.`,
  builtinMemory: 'solo la memoria integrada',
  noProvider: 'Ninguno — solo memoria integrada',
  noProviderDesc:
    'Hermes usa solo la capa integrada de abajo. Elige un proveedor externo en Ajustes › Memoria y contexto para añadir uno.',
  providerDesc: name => `${name} añade su propio recuerdo a cada sesión, además de la capa integrada.`,
  providerNotReadyDesc: name =>
    `${name} es el proveedor guardado, pero no aporta recuerdos hasta que esté listo. La capa integrada funciona de todos modos.`,
  providerUnknownDesc: name => `${name} es el proveedor guardado; Hermes no pudo leer si está listo.`,
  statusUnavailable: 'Estado de la memoria no disponible',
  statusUnavailableDesc: 'No se pudo leer qué proveedor de memoria está activo ni si está listo.',
  retry: 'Reintentar',
  status: {
    ready: 'listo',
    needs_config: 'requiere configuración',
    unavailable: 'no disponible',
    missing: 'no instalado'
  },
  builtinLayer: 'Capa integrada',
  onByDefault: 'Activada por defecto',
  on: 'Activada',
  off: 'Desactivada',
  onlyFile: file => `solo ${file}`,
  builtinDesc:
    'MEMORY.md y USER.md son la memoria propia de Hermes, independiente de cualquier proveedor externo. Ambos se cargan en las sesiones por defecto; los interruptores de memoria y perfil de usuario en Ajustes › Memoria y contexto desactivan cada uno. Un proveedor se suma a esta capa; nunca la reemplaza.',
  reviewChat: {
    title: 'Revisar este chat',
    action: 'Revisar este chat',
    running: 'Revisando…',
    untitled: 'Chat sin título',
    noChatDesc: 'Abre primero un chat. Una revisión lee un chat; no reconstruye la memoria a partir de otros chats.',
    scopeDesc: title => `Lee solo «${title}» con el modelo de revisión configurado. Los demás chats no se leen.`,
    lastReview: 'Última revisión',
    readMessages: count => `Leídos ${count} mensajes de este chat`,
    pendingDesc: 'En curso en segundo plano. No se guarda nada hasta que termine.',
    notStartedDesc: 'La revisión no se inició.',
    failedDesc: error => `Error: ${error}. No se cambió nada.`,
    unknownError: 'el modelo de revisión devolvió un error',
    stoppedDesc: 'Detenida porque empezó un nuevo turno. No se cambió nada más.',
    unchangedDesc: 'Terminada: nada en este chat merecía guardarse. La memoria no cambió.',
    savedDesc: count =>
      `${count === 1 ? '1 cambio guardado' : `${count} cambios guardados`}. Los chats nuevos los cargan; los abiertos conservan la memoria con la que empezaron.`,
    stagedDesc: count =>
      `${count === 1 ? '1 cambio espera' : `${count} cambios esperan`} tu aprobación (/memory pending o /skills pending). No se aplican hasta aprobarlos.`,
    state: {
      pending: 'En curso',
      not_started: 'No iniciada',
      failed: 'Error',
      stopped: 'Detenida',
      unchanged: 'Sin cambios',
      saved: 'Guardado',
      staged: 'Requiere aprobación'
    }
  }
}
