// The project instructions dialog's copy (es), composed into sidebar.projects.instructions.
import type { ProjectInstructionsTranslations } from './types_project_instructions'

export const esProjectInstructions: ProjectInstructionsTranslations = {
  menu: 'Instrucciones del proyecto…',
  title: 'Instrucciones del proyecto',
  description:
    'Las reglas que carga un chat nuevo en este proyecto, para cada carpeta. Guardar se aplica a los chats nuevos; los chats ya abiertos conservan sus instrucciones.',
  loading: 'Leyendo instrucciones…',
  loadFailed: 'No se pudieron leer las instrucciones del proyecto',
  conflict: 'Estas carpetas cargan reglas distintas. Un chat nuevo sigue la carpeta en la que empieza.',
  primary: 'Los chats nuevos empiezan aquí',
  missingFolder: 'Carpeta no encontrada',
  noRules: 'No hay archivos de instrucciones. Un chat nuevo aquí empieza sin reglas del proyecto.',
  status: {
    loaded: 'Cargado',
    truncated: 'Cargado, recortado al límite de tamaño',
    flagged: 'Cargado, marcado por el análisis de seguridad',
    shadowed: 'No cargado: gana un archivo de mayor prioridad',
    blocked: 'No cargado: bloqueado por el análisis de seguridad',
    empty: 'No cargado: vacío',
    unreadable: 'No cargado: no se pudo leer',
    skipped: 'No cargado: fuera del proyecto',
    suppressed: 'No cargado: carpeta de instalación de Hermes'
  },
  tokens: count => `~${count.toLocaleString()} tokens`,
  fileLabel: name => `${name} de esta carpeta`,
  editHint: 'Un .hermes.md aquí tiene prioridad sobre AGENTS.md, CLAUDE.md y .cursorrules.',
  editPlaceholder: 'Reglas que debe seguir cada chat nuevo en esta carpeta…',
  notCreated: 'Aún no existe. Al guardar se crea.',
  saved: 'Guardado. Los chats nuevos en esta carpeta lo usan.',
  saveFailed: 'No se pudieron guardar las instrucciones del proyecto',
  stale:
    'Este archivo cambió en el disco después de abrirlo, así que tu edición no se guardó. Recarga para ver el archivo actual.',
  reload: 'Recargar',
  linked: 'Este archivo es un enlace. Edita el archivo al que apunta.',
  managed: 'Las instrucciones del proyecto están gestionadas para este agente y no se pueden ver ni editar aquí.'
}
