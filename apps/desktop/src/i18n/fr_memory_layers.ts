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
  pendingMemory: {
    title: 'Modifications de mémoire en attente',
    description: 'Examinez les modifications qu’Hermes veut enregistrer en mémoire avant qu’elles prennent effet.',
    loading: 'Chargement des modifications de mémoire en attente…',
    emptyTitle: 'Aucune modification de mémoire en attente',
    emptyDescription:
      'Rien à examiner. Les nouvelles écritures de mémoire apparaissent ici lorsque l’approbation est active.',
    originBackground: 'Révision en arrière-plan',
    originForeground: 'Modification proposée',
    originUnknown: 'Modification de mémoire',
    targetMemory: 'Mémoire de l’agent (MEMORY.md)',
    targetUser: 'Votre profil (USER.md)',
    actionAdd: 'Ajouter',
    actionEdit: 'Modifier',
    actionRemove: 'Supprimer',
    before: 'Avant',
    after: 'Après',
    stale: 'Périmée',
    unpinned: 'Vérification impossible',
    staleWhy:
      'L’entrée a changé après cette proposition : la modification ne peut pas être appliquée telle quelle. Rejetez-la, puis redemandez à Hermes.',
    unpinnedWhy:
      'Hermes ne retrouve pas l’entrée sur laquelle repose cette modification. Rejetez-la, puis redemandez à Hermes.',
    approve: 'Approuver',
    discard: 'Rejeter',
    approveAll: 'Tout approuver',
    discardAll: 'Tout rejeter',
    done: 'Terminé',
    retry: 'Réessayer',
    approvalGateOn: 'Approbation : activée',
    approvalGateOff: 'Approbation : désactivée',
    loadFailed: 'Impossible de charger les modifications de mémoire en attente.',
    approveFailed: 'Impossible d’approuver cette modification.',
    discardFailed: 'Impossible de rejeter cette modification.',
    partialFailure: count =>
      count === 1
        ? 'Une modification n’a pas pu être appliquée et reste dans la liste.'
        : `${count} modifications n’ont pas pu être appliquées et restent dans la liste.`,
    pendingRowDesc: count =>
      count === 1 ? 'Une modification attend votre examen.' : `${count} modifications attendent votre examen.`,
    pendingRowAction: 'Examiner',
    reviewChanges: 'Examiner les modifications'
  }
}
