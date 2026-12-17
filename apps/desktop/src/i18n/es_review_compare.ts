import type { ReviewCompareCopy } from './types_review_compare'

export const esReviewCompare: ReviewCompareCopy = {
  menu: 'Comparar…',
  pastTurns: 'Turnos anteriores',
  noTurns: 'Aún no hay turnos registrados en esta carpeta',
  turnNotRecorded: prompt => `${prompt} (no registrado)`,
  untitledTurn: 'Turno sin mensaje',
  chooseBase: 'Rama, etiqueta o commit…',
  refLabel: 'Comparar con',
  refPlaceholder: 'release/1.2, v2.0 o un commit',
  modeMergeBase: 'Donde esta rama se separó de ella',
  modeCommit: 'Ese commit exacto',
  compare: 'Comparar',
  cancel: 'Cancelar',
  errorInvalid: 'Escribe el nombre de una rama, etiqueta o commit.',
  errorUnknown: ref => `No hay ninguna rama, etiqueta o commit llamado ${ref}.`,
  errorUnrelated: ref => `${ref} no comparte historial con esta rama.`,
  pinnedTurn: prompt => `Turno: ${prompt}`,
  pinnedTarget: (ref, sha) => `Desde ${ref} (${sha})`,
  range: (base, head) => `${base} → ${head}`,
  readOnly: 'Solo lectura',
  committedDuringTurn: 'Incluye commits hechos durante este turno.',
  changedBeforeTurn: 'Se cambiaron archivos fuera del agente antes de este turno; esos cambios no se muestran.',
  movedSameBase: (ref, target) => `${ref} ahora apunta a ${target}; la base de comparación no cambia.`,
  movedNewBase: (ref, sha) => `${ref} se movió; su base sería ahora ${sha}. Se sigue mostrando la base fijada.`,
  baseMoved: (ref, sha) =>
    `La base de fusión de esta rama con ${ref} es ahora ${sha}. Se sigue mostrando la base fijada.`,
  tipMoved: head => `HEAD avanzó a ${head}. Se sigue mostrando el extremo fijado.`,
  refGone: ref => `${ref} ya no se resuelve. Se sigue mostrando la base fijada.`,
  useNewBase: 'Usar la nueva base',
  useNewTip: 'Incluir commits nuevos',
  unavailable: 'Este rango ya no está disponible: git eliminó su instantánea. No se muestra nada en su lugar.',
  clear: 'Quitar comparación',
  askReview: 'Pedir revisión al agente',
  askReviewPrompt: (repo, what, command, snapshot) =>
    `Revisa ${what} en ${repo}. Lee los cambios exactamente con este comando: \`${command}\`.${snapshot ? ' Uno o ambos extremos son instantáneas de turno de Hermes guardadas fuera del repositorio; el ajuste GIT_ALTERNATE_OBJECT_DIRECTORIES solo permite que git las lea en este comando. No las copies al repositorio ni escribas en esa carpeta.' : ''} Solo lectura: no modifiques ningún archivo. Criterios: `
}
