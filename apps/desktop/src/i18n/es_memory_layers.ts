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
  pendingMemory: {
    title: 'Cambios de memoria pendientes',
    description: 'Revisa los cambios que Hermes quiere guardar en memoria antes de que se apliquen.',
    loading: 'Cargando los cambios de memoria pendientes…',
    emptyTitle: 'No hay cambios de memoria pendientes',
    emptyDescription:
      'Hermes no tiene nada pendiente de revisión. Las nuevas escrituras de memoria aparecen aquí cuando la aprobación está activa.',
    originBackground: 'Revisión en segundo plano',
    originForeground: 'Edición propuesta',
    originUnknown: 'Cambio de memoria',
    targetMemory: 'Memoria del agente (MEMORY.md)',
    targetUser: 'Tu perfil (USER.md)',
    actionAdd: 'Añadir',
    actionEdit: 'Editar',
    actionRemove: 'Eliminar',
    before: 'Antes',
    after: 'Después',
    stale: 'Desactualizado',
    unpinned: 'No se puede verificar',
    staleWhy:
      'La entrada cambió después de proponerse este cambio, así que no se puede aplicar tal cual. Descártalo y pide a Hermes que lo intente de nuevo.',
    unpinnedWhy:
      'Hermes no encuentra la entrada en la que se basa este cambio. Descártalo y pide a Hermes que lo intente de nuevo.',
    approve: 'Aprobar',
    discard: 'Descartar',
    approveAll: 'Aprobar todo',
    discardAll: 'Descartar todo',
    done: 'Listo',
    retry: 'Reintentar',
    approvalGateOn: 'Aprobación: Activada',
    approvalGateOff: 'Aprobación: Desactivada',
    loadFailed: 'No se pudieron cargar los cambios de memoria pendientes.',
    approveFailed: 'No se pudo aprobar este cambio.',
    discardFailed: 'No se pudo descartar este cambio.',
    partialFailure: count =>
      count === 1
        ? 'Un cambio no se pudo aplicar y sigue en la lista.'
        : `${count} cambios no se pudieron aplicar y siguen en la lista.`,
    pendingRowDesc: count => (count === 1 ? 'Un cambio espera revisión.' : `${count} cambios esperan revisión.`),
    pendingRowAction: 'Revisar',
    reviewChanges: 'Revisar cambios'
  }
}
