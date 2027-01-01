export const frModelMenu = {
  pickDeferred: (model: string) => `${model} s’applique à partir de votre prochain message`,
  search: 'Rechercher des modèles',
  noModels: 'Aucun modèle trouvé',
  editModels: 'Modifier les modèles…',
  followDefault: 'Utiliser le modèle par défaut des Réglages',
  refreshModels: 'Actualiser les modèles',
  refreshModelsUpdated: 'Liste des modèles mise à jour.',
  refreshModelsUnchanged: 'Aucun changement dans la liste des modèles.',
  refreshModelsFailed: 'Impossible d’actualiser les modèles.',
  refreshModelsUnreachable: (names: string) => `Impossible de joindre : ${names}`,
  refreshModelsFallback: (names: string) => `Liste à jour indisponible : ${names}`,
  catalogStatus: {
    fallback: 'Impossible de charger la liste à jour. Certains modèles intégrés peuvent être indisponibles.',
    pending: 'Vérification des modèles disponibles. La liste peut changer.'
  },
  favorites: 'Favoris',
  addFavorite: 'Ajouter aux favoris',
  removeFavorite: 'Retirer des favoris',
  favoriteShortcut: '⇧ Clic',
  fast: 'Rapide',
  free: 'gratuit',
  cacheRead: 'lecture en cache',
  priceTitle: (input: string, output: string, cache: string) =>
    `Entrée ${input}/Mtok · Sortie ${output}/Mtok` + (cache ? ` · Lecture en cache ${cache}/Mtok` : ''),
  localSetup: {
    title: 'Exécuter en local · gratuit, privé',
    text: (model: string, size: string) => `${model} tient sur cette machine · téléchargement de ${size}`,
    action: 'Configurer'
  },
  limited: 'Limité',
  limitedUntil: (time: string) => `Limité jusqu’à ${time}`,
  limitedTip: (provider: string, time: null | string) =>
    time
      ? `${provider} a atteint sa limite d’utilisation. Elle se réinitialise à ${time} ; vous pouvez déjà choisir un modèle pour après.`
      : `${provider} a atteint sa limite d’utilisation. Vous pouvez déjà choisir un modèle pour après sa réinitialisation.`,
  modelResets: (time: string) => `de retour à ${time}`,
  modelLimitedTip: (time: string) =>
    `Ce modèle a atteint sa propre limite et revient à ${time}. Les autres modèles ici fonctionnent toujours.`,
  allowanceUsed: (percent: string) => `${percent} % utilisés`,
  allowanceRemaining: (percent: string) => `${percent} % restants`,
  modelShares: 'Part de consommation par modèle',
  usageUnavailable: 'Consommation temporairement indisponible',
  usageLastKnown: (percent: number, ago: string) => `${percent}% restant, relevé ${ago}`,
  usageLeft: (percent: number, time: null | string) =>
    time ? `${percent} % restant · réinit. ${time}` : `${percent} % restant`,
  poolAccounts: (count: number) => `${count} ${count === 1 ? 'compte' : 'comptes'}`,
  poolLimited: (limited: number, total: number) => `${limited}/${total} comptes limités`,
  poolAccount: (number: number) => `Compte ${number}`,
  poolUnknown: 'Utilisation indisponible',
  sessionExpired: 'Session expirée',
  sessionExpiredDetail: 'Votre session a expiré. Reconnectez-vous pour continuer.',
  signInExpired: (provider: string) => (provider ? `Connexion à ${provider} expirée` : 'Connexion expirée'),
  poolUnavailable: 'Reconnectez-vous',
  usageTip: (provider: string) => `${provider} approche de sa limite d’utilisation.`,
  usageWindow: (label: string, percent: number, time: null | string) =>
    time ? `${label} : ${percent} % restant, réinitialisation ${time}` : `${label} : ${percent} % restant`
}
