import type { VersionHistoryTranslations } from './types_version_history'

export const esVersionHistory: VersionHistoryTranslations = {
  title: 'Historial de versiones',
  previewFile: 'Vista previa del archivo',
  loading: 'Cargando versiones',
  loadFailed: reason => `No se pudieron cargar las versiones: ${reason}`,
  retry: 'Reintentar',
  emptyTitle: 'Aún no hay versiones guardadas',
  emptyBody: 'Hermes guarda una versión antes de cambiar un archivo. Ninguna incluye este archivo todavía.',
  disabledTitle: 'Los puntos de control están desactivados',
  disabledBody:
    'Activa Puntos de control en Ajustes → Seguridad y Hermes guardará una versión antes de cambiar un archivo.',
  openSettings: 'Abrir ajustes de puntos de control',
  unsupportedTitle: 'El historial de versiones no está disponible aquí',
  unsupportedBody:
    'Esta conversación se ejecuta en un Hermes más antiguo. Actualízalo para ver y restaurar versiones de archivos.',
  noSessionTitle: 'Abre primero la conversación',
  noSessionBody: 'Abre una conversación en la misma carpeta del proyecto para ver las versiones guardadas.',
  sandboxTitle: 'No hay versiones de esta carpeta',
  sandboxBody:
    'Esta conversación trabaja en un contenedor o por SSH. Hermes solo guarda versiones de carpetas del equipo donde se ejecuta.',
  current: 'Actual',
  beforeEdit: 'Antes de editar un archivo',
  beforeCommand: command => `Antes de ejecutar: ${command}`,
  beforeRestore: 'Antes de una restauración',
  changes: 'Cambios',
  changesHint: 'Lo que cambia al restaurar: las líneas verdes vuelven y las rojas desaparecen.',
  same: 'Igual que el archivo actual.',
  unavailable: 'Esta versión no se puede previsualizar.',
  restore: 'Restaurar esta versión',
  restoring: 'Restaurando…',
  confirmTitle: name => `¿Restaurar ${name}?`,
  confirmBody: when =>
    `El archivo vuelve a la versión del ${when}. Se reemplaza su contenido actual. Los demás archivos y esta conversación no cambian.`,
  restored: when => `Se restauró la versión del ${when}.`,
  conflict:
    'No se restauró nada porque el archivo cambió después de abrir esta comparación. La comparación ya está al día: revísala y vuelve a restaurar.',
  restoreFailed: reason => `El archivo no se restauró. ${reason}`,
  unsaved:
    'Este archivo tiene cambios sin guardar en su vista previa. Guárdalos o cancélalos antes de restaurar una versión.',
  saveCopy: 'Guardar una copia',
  copySaved: when => `Se guardó una copia de la versión del ${when}.`,
  copyFailed: reason => `La copia no se guardó. ${reason}`
}
