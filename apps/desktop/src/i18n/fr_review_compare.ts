import type { ReviewCompareCopy } from './types_review_compare'

export const frReviewCompare: ReviewCompareCopy = {
  menu: 'Comparer…',
  pastTurns: 'Tours précédents',
  noTurns: 'Aucun tour enregistré dans ce dossier pour l’instant',
  turnNotRecorded: prompt => `${prompt} (non enregistré)`,
  untitledTurn: 'Tour sans message',
  chooseBase: 'Branche, tag ou commit…',
  refLabel: 'Comparer avec',
  refPlaceholder: 'release/1.2, v2.0 ou un commit',
  modeMergeBase: 'Là où cette branche s’en est séparée',
  modeCommit: 'Ce commit exact',
  compare: 'Comparer',
  cancel: 'Annuler',
  errorInvalid: 'Saisissez un nom de branche, de tag ou de commit.',
  errorUnknown: ref => `Aucune branche, aucun tag ni commit nommé ${ref}.`,
  errorUnrelated: ref => `${ref} ne partage aucun historique avec cette branche.`,
  pinnedTurn: prompt => `Tour : ${prompt}`,
  pinnedTarget: (ref, sha) => `Depuis ${ref} (${sha})`,
  range: (base, head) => `${base} → ${head}`,
  readOnly: 'Lecture seule',
  committedDuringTurn: 'Inclut les commits faits pendant ce tour.',
  changedBeforeTurn:
    'Des fichiers ont été modifiés hors de l’agent avant ce tour ; ces modifications ne sont pas affichées.',
  movedSameBase: (ref, target) => `${ref} pointe maintenant vers ${target} ; la base de comparaison ne change pas.`,
  movedNewBase: (ref, sha) => `${ref} a bougé ; sa base serait maintenant ${sha}. La base épinglée reste affichée.`,
  baseMoved: (ref, sha) =>
    `La base de fusion de cette branche avec ${ref} est maintenant ${sha}. La base épinglée reste affichée.`,
  tipMoved: head => `HEAD est maintenant sur ${head}. L'extrémité épinglée reste affichée.`,
  refGone: ref => `${ref} ne se résout plus. La base épinglée reste affichée.`,
  useNewBase: 'Utiliser la nouvelle base',
  useNewTip: 'Inclure les nouveaux commits',
  unavailable:
    'Cette plage n’est plus disponible : git a supprimé son instantané. Rien d’autre n’est affiché à sa place.',
  clear: 'Effacer la comparaison',
  askReview: 'Demander une revue à l’agent',
  askReviewPrompt: (repo, what, command, snapshot) =>
    `Relis ${what} dans ${repo}. Lis les modifications avec exactement cette commande : \`${command}\`.${snapshot ? ' L’une des extrémités au moins est un instantané de tour Hermes conservé hors du dépôt ; le réglage GIT_ALTERNATE_OBJECT_DIRECTORIES permet seulement à git de le lire pour cette commande. Ne le copie pas dans le dépôt et n’écris pas dans ce dossier.' : ''} Lecture seule : ne modifie aucun fichier. Critères : `
}
