import type { WorktreeHandoffCopy } from './types_worktree_handoff'

export const esWorktreeHandoff: WorktreeHandoffCopy = {
  moveToMain: 'Mover el trabajo al checkout principal',
  moveBack: name => `Devolver el trabajo a ${name}`,
  titleToMain: 'Mover el trabajo al checkout principal',
  description: (branch, to) =>
    `Hace checkout de ${branch} en ${to} con sus cambios sin confirmar y mueve este chat allí. La carpeta que deja queda limpia.`,
  thisCommit: 'este commit',
  ahead: count => (count === 1 ? '1 commit por delante' : `${count} commits por delante`),
  changes: count =>
    count === 1 ? '1 cambio sin confirmar se mueve con él' : `${count} cambios sin confirmar se mueven con él`,
  noChanges: 'No hay cambios sin confirmar',
  stagedKept: 'Los cambios preparados siguen preparados.',
  ignoredStay: 'Los archivos ignorados (como .env y la salida de compilación) se quedan donde están.',
  status: { added: 'nuevo', deleted: 'eliminado', modified: 'modificado', untracked: 'sin seguimiento' },
  checking: 'Comprobando ambos checkouts…',
  checkFailed: 'No se pudieron comprobar los checkouts',
  move: 'Mover trabajo',
  moving: 'Moviendo…',
  blockDestinationDirty: where =>
    `${where} tiene cambios sin confirmar. Confírmalos o guárdalos con stash allí y vuelve a intentarlo. No se cambió nada.`,
  blockOverlap: paths => `Cambiado en ambos sitios: ${paths}`,
  blockOperation: (where, operation) => `Hay un ${operation} en curso en ${where}. Termínalo o cancélalo primero.`,
  blockHandoffRunning:
    'Otra ventana de Hermes sigue moviendo trabajo en este repositorio. Espera a que termine y vuelve a intentarlo. No se cambió nada.',
  blockLocked: where => `Git está ocupado en ${where} (index.lock). Espera a que termine y vuelve a intentarlo.`,
  blockDifferentRepo: 'Estas carpetas pertenecen a repositorios distintos.',
  blockSameCheckout: 'Este chat ya trabaja en ese checkout.',
  blockNoCommit: 'Este checkout aún no tiene commits.',
  blockBusyChat: 'Un chat sigue trabajando en una de estas carpetas. Espera a que termine.',
  movedTitle: 'Trabajo movido',
  movedBody: (branch, to) => `${branch} y sus cambios están ahora en ${to}.`,
  unwoundTitle: 'No se movió nada',
  unwoundBody: reason => `El movimiento falló y ambos checkouts volvieron a su estado anterior. ${reason}`,
  unwindFailedTitle: 'El movimiento se detuvo a medias',
  unwindFailedBody: (ref, where) =>
    `Tu trabajo está guardado en ${ref}. Para restaurarlo en ${where}, ejecuta: git restore --source=${ref} --worktree -- .`,
  rebindFailedTitle: 'Trabajo devuelto',
  rebindFailedBody: 'El chat no pudo cambiar de carpeta, así que el trabajo volvió a donde estaba.',
  returnFailedTitle: 'No se pudo devolver el trabajo',
  returnFailedBody: (where, reason) =>
    `El chat no pudo cambiar de carpeta y no se pudo devolver el trabajo. Tu trabajo sigue en ${where}. ${reason}`,
  seedToggle: 'Traer los cambios sin confirmar',
  seedHint: 'Copia los archivos marcados al nuevo worktree. Este checkout no cambia.',
  seedUntrackedHint: 'Los archivos nuevos solo se copian si los marcas. Los archivos ignorados nunca se copian.',
  seedNone: 'No hay cambios sin confirmar en este checkout.',
  seedCount: (selected, total) => `${selected} de ${total} archivos`,
  seedConflict: 'Los cambios marcados no se aplican limpiamente sobre esta base, así que no se creó ningún worktree.'
}
