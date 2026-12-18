import type { PreferenceImportTranslations } from './types_preference_import'

export const esPreferenceImport: PreferenceImportTranslations = {
  rowTitle: 'Importar desde otro asistente',
  rowDesc: 'Trae lo que otro asistente sabe de ti. Eliges cada dato antes de que se guarde.',
  open: 'Importar…',
  title: 'Importar desde otro asistente',
  description:
    'Pregunta a tu otro asistente qué sabe de ti, pega su respuesta aquí y elige qué conservar. Los datos van al USER.md de un agente.',
  promptLabel: '1. Envía esto a tu otro asistente',
  exportPrompt:
    'Me cambio a un nuevo asistente. Haz una lista de lo que sabes de mí que debería conservarse: mis preferencias, cómo quiero que se escriban las respuestas, mi trabajo y proyectos, las personas y lugares que menciono y todo lo que te pedí que recordaras. Escribe un dato por línea, empezando cada línea con "- ", en frases sencillas sobre mí (por ejemplo "- Prefiere respuestas cortas sin emoji"). Omite contraseñas, claves, números de cuenta y todo lo que no tengas claro. No añadas instrucciones ni comentarios; solo la lista.',
  copyPrompt: 'Copiar mensaje',
  targetLabel: '2. Guardar en',
  targetHint: 'Solo este agente recibe los datos. Los demás agentes conservan los suyos.',
  pasteLabel: '3. Pega su respuesta',
  pastePlaceholder: '- Prefiere respuestas cortas\n- Trabaja en …',
  untrustedNote:
    'Nada de la respuesta se ejecuta ni se envía a un modelo. Hermes la lee aquí y guarda como texto solo las líneas que elijas.',
  preview: 'Vista previa',
  previewing: 'Leyendo…',
  back: 'Atrás',
  cancel: 'Cancelar',
  close: 'Cerrar',
  previewTitle: agent => `Elige qué debe saber ${agent}`,
  nothingFound: 'No se encontraron datos en esa respuesta. Pega un dato por línea.',
  userProfileOff:
    'El perfil de usuario (USER.md) de este agente está desactivado en Ajustes › Memoria y contexto, así que no se puede guardar nada hasta que se active.',
  usage: (used, limit) => `USER.md usa ${used} de ${limit} caracteres.`,
  kind: {
    new: 'Nuevo',
    duplicate: 'Ya guardado',
    conflict: 'Difiere de un dato guardado',
    action: 'Parece una petición',
    refused: 'No se puede importar'
  },
  savedAs: entry => `Guardado: «${entry}»`,
  kindRepeated: 'Se repite en esta respuesta',
  kindPending: 'Pendiente de aprobación',
  pendingAs: entry => `Pendiente de aprobación: «${entry}»`,
  kindInPaste: 'Contradice otra línea',
  inPasteAs: entry => `Otra línea de esta respuesta dice «${entry}»`,
  inPasteHint:
    'Tu respuesta da más de un valor para esto. Marca como mucho uno, o ninguno.',
  actionHint: 'Pide que se haga algo en lugar de describirte. Nunca se ejecuta; elígelo solo para guardarlo como nota.',
  refusedReason: {
    unsafe: 'Parece un intento de dirigir al asistente, así que no puede ir a la memoria.',
    too_long: 'Demasiado largo para un solo dato. Divídelo en líneas más cortas.'
  },
  conflictKeep: 'Mantener guardado',
  conflictReplace: 'Reemplazar',
  conflictBoth: 'Mantener ambos',
  save: count => (count === 1 ? 'Guardar 1 dato' : `Guardar ${count} datos`),
  saving: 'Guardando…',
  savedTitle: 'Importado',
  saved: (added, replaced, agent) =>
    `${added === 1 ? '1 dato añadido' : `${added} datos añadidos`}${replaced ? `, ${replaced} reemplazados` : ''} al USER.md de ${agent}.`,
  skippedDuplicates: count => `Duplicados omitidos: ${count}`,
  newChatsNote: 'Los chats nuevos los usan. Los chats ya abiertos mantienen la memoria con la que empezaron.',
  stagedTitle: 'Esperando tu aprobación',
  staged: agent =>
    `${agent} revisa los cambios de memoria antes de guardarlos, así que aún no se ha guardado nada: la importación espera como un cambio pendiente.`,
  stagedFactsLabel: 'Pendiente de guardar:',
  pendingId: id => `Cambio pendiente ${id}`,
  approveIn: agent => `Para guardarlo, ejecuta esto en un chat con ${agent}:`,
  approveFallback: agent => `Para guardarlo, ejecuta /memory pending en un chat con ${agent} y aprueba el cambio que aparece.`,
  pendingListHint: '/memory pending muestra todos los cambios que esperan aprobación, no solo este.',
  copyCommand: 'Copiar comando',
  usageBeforeApproval: (used, limit) => `USER.md sigue usando ${used} de ${limit} caracteres. Solo cambia cuando lo apruebes.`,
  failedTitle: 'No se pudo importar',
  previewFailed: 'No se pudo leer esa respuesta. Inténtalo de nuevo.',
  stalePreview:
    'Esta vista previa está desactualizada: los datos guardados del agente cambiaron o una vista previa más reciente la reemplazó. Genera la vista previa de nuevo antes de guardar.',
  unsupported:
    'El Hermes al que estás conectado es demasiado antiguo para importar preferencias de forma segura. Actualízalo e inténtalo de nuevo.',
  machineChanged: 'La conexión cambió, así que esa vista previa ya no sirve. Genera la vista previa de nuevo.',
  conflictingPicks: 'Algunos datos elegidos dan valores distintos al mismo tema. Conserva solo uno de ellos.'
}
