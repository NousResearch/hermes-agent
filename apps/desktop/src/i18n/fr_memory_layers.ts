import type { MemoryLayersTranslations } from './types_memory_layers'

export const frMemoryLayers: MemoryLayersTranslations = {
  activeProvider: 'Fournisseur de mémoire actif',
  selectedProvider: 'Fournisseur de mémoire sélectionné',
  selectedDesc: current =>
    `Pas encore actif : les sessions continuent d’utiliser ${current} jusqu’à l’enregistrement de ce choix.`,
  builtinMemory: 'la mémoire intégrée seule',
  noProvider: 'Aucun — mémoire intégrée uniquement',
  noProviderDesc:
    'Hermes utilise uniquement la couche intégrée ci-dessous. Choisissez un fournisseur externe dans Réglages › Mémoire et contexte pour en ajouter un.',
  providerDesc: name => `${name} ajoute son propre rappel à chaque session, en plus de la couche intégrée.`,
  providerNotReadyDesc: name =>
    `${name} est le fournisseur enregistré, mais n’apporte aucun rappel tant qu’il n’est pas prêt. La couche intégrée fonctionne dans tous les cas.`,
  providerUnknownDesc: name => `${name} est le fournisseur enregistré ; Hermes n’a pas pu lire s’il est prêt.`,
  statusUnavailable: 'État de la mémoire indisponible',
  statusUnavailableDesc: 'Impossible de lire quel fournisseur de mémoire est actif ni s’il est prêt.',
  retry: 'Réessayer',
  status: {
    ready: 'prêt',
    needs_config: 'configuration requise',
    unavailable: 'indisponible',
    missing: 'non installé'
  },
  builtinLayer: 'Couche intégrée',
  onByDefault: 'Activée par défaut',
  on: 'Activée',
  off: 'Désactivée',
  onlyFile: file => `${file} uniquement`,
  builtinDesc:
    'MEMORY.md et USER.md sont la mémoire propre de Hermes, indépendante de tout fournisseur externe. Les deux sont chargés dans les sessions par défaut ; les interrupteurs mémoire et profil utilisateur dans Réglages › Mémoire et contexte désactivent chacun. Un fournisseur s’ajoute à cette couche ; il ne la remplace jamais.',
  reviewChat: {
    title: 'Revoir cette discussion',
    action: 'Revoir cette discussion',
    running: 'Revue en cours…',
    untitled: 'Discussion sans titre',
    noChatDesc:
      'Ouvrez d’abord une discussion. Une revue lit une discussion ; elle ne reconstruit pas la mémoire à partir des autres.',
    scopeDesc: title =>
      `Lit uniquement « ${title} » avec le modèle de revue configuré. Les autres discussions ne sont pas lues.`,
    lastReview: 'Dernière revue',
    readMessages: count => `${count} messages de cette discussion lus`,
    pendingDesc: 'En cours en arrière-plan. Rien n’est enregistré avant la fin.',
    notStartedDesc: 'La revue n’a pas démarré.',
    failedDesc: error => `Échec : ${error}. Rien n’a été modifié.`,
    unknownError: 'le modèle de revue a renvoyé une erreur',
    stoppedDesc: 'Arrêtée car un nouveau tour a commencé. Rien d’autre n’a été modifié.',
    unchangedDesc: 'Terminée : rien dans cette discussion ne méritait d’être enregistré. La mémoire est inchangée.',
    savedDesc: count =>
      `${count === 1 ? '1 modification enregistrée' : `${count} modifications enregistrées`}. Les nouvelles discussions les chargent ; celles ouvertes gardent leur mémoire de départ.`,
    stagedDesc: count =>
      `${count === 1 ? '1 modification attend' : `${count} modifications attendent`} votre approbation (/memory pending ou /skills pending). Inactive tant qu’elle n’est pas approuvée.`,
    state: {
      pending: 'En cours',
      not_started: 'Non démarrée',
      failed: 'Échec',
      stopped: 'Arrêtée',
      unchanged: 'Aucun changement',
      saved: 'Enregistré',
      staged: 'À approuver'
    }
  }
}
