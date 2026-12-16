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
  details: {
    title: 'Detalles recordados',
    desc: n => `Busca entre los ${n} detalles guardados de Journey: datos del perfil, notas del entorno y entradas con fechas sin verificar.`,
    descEmpty: 'Busca lo que Hermes ha guardado sobre ti y tu entorno, las mismas entradas que muestra Journey.',
    open: 'Buscar',
    dialogTitle: 'Detalles recordados',
    dialogDesc: 'Datos del perfil (USER.md) y notas del entorno (MEMORY.md) de este perfil. La búsqueda abarca el texto completo de cada entrada, no solo su vista previa.',
    searchPlaceholder: 'Buscar detalles recordados',
    filters: {
      all: 'Todos',
      profile: 'Datos del perfil',
      environment: 'Notas del entorno',
      unverified: 'Fechas sin verificar',
    },
    loading: 'Cargando detalles recordados…',
    loadFailed: 'No se pudieron cargar los detalles recordados.',
    retry: 'Reintentar',
    empty: 'Todavía no hay nada guardado para este perfil.',
    noMatches: 'Ninguna entrada coincide.',
    clearSearch: 'Borrar búsqueda y filtro',
    matchFurther: 'Coincidencia más adelante:',
    sourceLabel: { profile: 'Dato del perfil', memory: 'Nota del entorno' },
    dateUnverified: 'Fecha sin verificar',
    dateUnverifiedDesc: 'Esta fecha es la del último guardado del archivo de memoria, no la de cuando Hermes aprendió esta entrada.',
    dateUnknown: 'Fecha desconocida',
    savedOn: date => `Archivo guardado el ${date}`,
    back: 'Volver a los resultados',
    edit: 'Editar',
    cancel: 'Cancelar',
    save: 'Guardar',
    saving: 'Guardando…',
    loadingEntry: 'Cargando entrada…',
    entryFailed: 'No se pudo cargar la entrada completa; se muestra la vista previa guardada.'
  }
}
