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
  details: {
    title: 'Détails mémorisés',
    desc: n => `Rechercher parmi les ${n} détails enregistrés dans Journey : faits de profil, notes d’environnement et entrées aux dates non vérifiées.`,
    descEmpty: 'Recherchez ce que Hermes a enregistré sur vous et votre environnement, les mêmes entrées que dans Journey.',
    open: 'Rechercher',
    dialogTitle: 'Détails mémorisés',
    dialogDesc: 'Faits de profil (USER.md) et notes d’environnement (MEMORY.md) de ce profil. La recherche porte sur le texte complet de chaque entrée, pas seulement l’aperçu.',
    searchPlaceholder: 'Rechercher dans les détails mémorisés',
    filters: {
      all: 'Tous',
      profile: 'Faits de profil',
      environment: 'Notes d’environnement',
      unverified: 'Dates non vérifiées',
    },
    loading: 'Chargement des détails mémorisés…',
    loadFailed: 'Impossible de charger les détails mémorisés.',
    retry: 'Réessayer',
    empty: 'Rien n’est encore enregistré pour ce profil.',
    noMatches: 'Aucune entrée ne correspond.',
    clearSearch: 'Effacer la recherche et le filtre',
    matchFurther: 'Correspondance plus loin :',
    sourceLabel: { profile: 'Fait de profil', memory: 'Note d’environnement' },
    dateUnverified: 'Date non vérifiée',
    dateUnverifiedDesc: 'Cette date est celle du dernier enregistrement du fichier de mémoire, pas celle où Hermes a appris cette entrée.',
    dateUnknown: 'Date inconnue',
    savedOn: date => `Fichier enregistré le ${date}`,
    back: 'Retour aux résultats',
    edit: 'Modifier',
    cancel: 'Annuler',
    save: 'Enregistrer',
    saving: 'Enregistrement…',
    loadingEntry: 'Chargement de l’entrée…',
    entryFailed: 'Impossible de charger l’entrée complète ; affichage de l’aperçu enregistré.'
  }
}
