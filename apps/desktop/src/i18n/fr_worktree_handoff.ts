import type { WorktreeHandoffCopy } from './types_worktree_handoff'

export const frWorktreeHandoff: WorktreeHandoffCopy = {
  moveToMain: 'Déplacer le travail vers le checkout principal',
  moveBack: name => `Renvoyer le travail vers ${name}`,
  titleToMain: 'Déplacer le travail vers le checkout principal',
  description: (branch, to) =>
    `Extrait ${branch} dans ${to} avec ses modifications non validées, puis y déplace cette conversation. Le dossier quitté reste propre.`,
  thisCommit: 'ce commit',
  ahead: count => (count === 1 ? '1 commit d’avance' : `${count} commits d’avance`),
  changes: count =>
    count === 1 ? '1 modification non validée part avec lui' : `${count} modifications non validées partent avec lui`,
  noChanges: 'Aucune modification non validée',
  stagedKept: 'Les modifications indexées restent indexées.',
  ignoredStay: 'Les fichiers ignorés (comme .env et les sorties de build) restent où ils sont.',
  status: { added: 'nouveau', deleted: 'supprimé', modified: 'modifié', untracked: 'non suivi' },
  checking: 'Vérification des deux checkouts…',
  checkFailed: 'Impossible de vérifier les checkouts',
  move: 'Déplacer le travail',
  moving: 'Déplacement…',
  blockDestinationDirty: where =>
    `${where} contient des modifications non validées. Validez-les ou mettez-les de côté (stash) là-bas, puis recommencez. Rien n’a été modifié.`,
  blockOverlap: paths => `Modifié aux deux endroits : ${paths}`,
  blockOperation: (where, operation) =>
    `Un ${operation} est en cours dans ${where}. Terminez-le ou annulez-le d’abord.`,
  blockHandoffRunning:
    'Une autre fenêtre Hermes déplace encore du travail dans ce dépôt. Attendez la fin, puis réessayez. Rien n’a été modifié.',
  blockLocked: where => `Git est occupé dans ${where} (index.lock). Attendez la fin, puis réessayez.`,
  blockDifferentRepo: 'Ces dossiers appartiennent à des dépôts différents.',
  blockSameCheckout: 'Cette conversation travaille déjà dans ce checkout.',
  blockNoCommit: 'Ce checkout n’a encore aucun commit.',
  blockBusyChat: 'Une conversation travaille encore dans l’un de ces dossiers. Attendez qu’elle ait fini.',
  movedTitle: 'Travail déplacé',
  movedBody: (branch, to) => `${branch} et ses modifications sont maintenant dans ${to}.`,
  unwoundTitle: 'Rien n’a été déplacé',
  unwoundBody: reason => `Le déplacement a échoué et les deux checkouts ont été remis en l’état. ${reason}`,
  unwindFailedTitle: 'Le déplacement s’est arrêté en cours de route',
  unwindFailedBody: (ref, where) =>
    `Votre travail est sauvegardé dans ${ref}. Pour le restaurer dans ${where}, exécutez : git restore --source=${ref} --worktree -- .`,
  rebindFailedTitle: 'Travail ramené',
  rebindFailedBody: 'La conversation n’a pas pu changer de dossier, le travail a donc été remis à sa place.',
  returnFailedTitle: 'Le travail n’a pas pu être ramené',
  returnFailedBody: (where, reason) =>
    `La conversation n’a pas pu changer de dossier et le travail n’a pas pu être ramené. Votre travail est toujours dans ${where}. ${reason}`,
  seedToggle: 'Emporter les modifications non validées',
  seedHint: 'Copie les fichiers cochés dans le nouveau worktree. Ce checkout n’est pas modifié.',
  seedUntrackedHint:
    'Les nouveaux fichiers ne sont copiés que si vous les cochez. Les fichiers ignorés ne le sont jamais.',
  seedNone: 'Aucune modification non validée dans ce checkout.',
  seedCount: (selected, total) => `${selected} fichier(s) sur ${total}`,
  seedConflict:
    'Les modifications cochées ne s’appliquent pas proprement sur cette base, aucun worktree n’a donc été créé.'
}
