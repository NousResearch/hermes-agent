import type { KeptAppsCopy } from './types_kept_apps'

export const esKeptApps: KeptAppsCopy = {
  keep: 'Guardar como app',
  keepTip: 'Guarda esta página como una app que puedes volver a abrir desde la Biblioteca',
  update: 'Actualizar app',
  updateTip: revision => `Guardar esta versión como revisión ${revision + 1} de la app guardada`,
  dialogTitle: 'Guardar como app',
  dialogUpdateTitle: 'Actualizar app guardada',
  dialogDescription: 'La app se abre desde Biblioteca → Apps, incluso tras reiniciar o si este chat ya no existe.',
  nameLabel: 'Nombre',
  upkeepLabel: 'Qué conserva',
  staticLabel: 'Estática',
  staticHint: 'Se abre siempre tal como se guardó. Lo que escribas se pierde al cerrarla.',
  statefulLabel: 'Guarda entradas',
  statefulHint: 'Las entradas que añadas se guardan en este equipo y sobreviven a las actualizaciones de la página.',
  networkLabel: 'Permitir acceso a internet',
  networkHint:
    'Permite que la página cargue scripts, fuentes y datos de la web. Déjalo desactivado salvo que los necesite.',
  costNote:
    'Una app guardada nunca llama a un modelo ni se ejecuta según un horario, así que guardarla no cuesta nada.',
  sourceNote: 'Su HTML sigue siendo un archivo editable en la carpeta de este agente.',
  confirm: 'Guardar app',
  confirmUpdate: 'Actualizar app',
  keeping: 'Guardando…',
  kept: 'App guardada',
  keptMessage: (title, path) => `${title} está en Biblioteca → Apps. Origen: ${path}`,
  failed: 'No se pudo guardar esta app',
  tab: 'Apps',
  search: 'Buscar apps',
  emptyTitle: 'Aún no hay apps guardadas',
  emptyDescription: 'Abre en la vista previa una página que hizo el agente y elige Guardar como app.',
  upkeep: { static: 'Estática', stateful: 'Guarda entradas' },
  networkOn: 'Internet activado',
  networkOff: 'Sin conexión',
  revision: revision => `Revisión ${revision}`,
  updated: 'Actualizada',
  sourcePath: 'Origen',
  copySourcePath: 'Copiar ruta del origen',
  remove: 'Quitar',
  removeTitle: title => `¿Quitar ${title}?`,
  removeDescription: 'Borra la app, sus revisiones y sus entradas guardadas de la carpeta de este agente.',
  listFailed: 'No se pudieron cargar las apps guardadas',
  loadFailed: 'No se pudo abrir esta app',
  saveFailed: 'No se pudieron guardar las entradas de esta app',
  actions: {
    approve: 'Añadir botón',
    approveTitle: 'Añadir un botón a esta app',
    approveDescription:
      'El botón está junto a la página, no dentro: la página no puede pulsarlo y cada pulsación te pregunta antes.',
    labelField: 'Texto del botón',
    targetField: 'Añade un elemento a',
    approveConfirm: 'Aprobar',
    runEffect: (target, app, agent) =>
      `Añade un elemento a ${target} en ${app}, como agente ${agent}. Nada más cambia.`,
    valueField: 'Elemento',
    valueRequired: 'Escribe el elemento',
    runConfirm: 'Proponer',
    proposed: target => `Propuesto en ${target}`,
    snapshot: 'Instantánea',
    snapshotTitle: 'Instantánea de solo lectura',
    snapshotDescription:
      'Un archivo sin conexión con las entradas actuales. No lleva datos en vivo ni botones, así que quien lo abra nunca actúa como tú.',
    snapshotPanel: (source, agent, when, entries) =>
      `${source} · del agente ${agent} · ${when} · ${entries} entradas guardadas`,
    snapshotSave: 'Guardar archivo'
  }
}
