export const frUpdateChannel = {
  title: 'Canal de mise à jour',
  backendTitle: 'Canal de mise à jour du backend',
  description:
    'Stable installe uniquement les versions publiées. Canary suit les builds préliminaires nocturnes. Chaque commit suit la branche main au fil des changements.',
  stable: 'Versions stables',
  main: 'Chaque commit',
  stableConfirmTitle: 'Passer aux versions stables ?',
  stableConfirmBody:
    'Hermes passera à la dernière version publiée, qui peut être plus ancienne que le code que vous utilisez. Les données écrites par un code plus récent risquent de mal se lire : sauvegardez-les d’abord.',
  stableConfirm: 'Passer en stable',
  failed: 'Impossible de changer le canal de mise à jour',
  detailsLabel: 'Canal',
  branch: (b: string) => `Branche : ${b}`,
  change: 'Modifier',
  latestRelease: (v: string) => `Vous utilisez la dernière version stable (${v}).`,
  rollbackTitle: (v: string) => `Revenir à la version stable ${v}`,
  rollbackBody: (v: string) =>
    `Cette build est plus récente que la version stable ${v}. L’installer ramène Hermes à cette version.`,
  heldBody: (v: string) =>
    `Cette version est plus récente que la version stable ${v}, et vos sessions utilisent déjà son environnement de passerelle, que ${v} ne peut pas ouvrir. Hermes reste sur cette version jusqu’à la prochaine version stable.`,
  rollbackAction: (v: string) => `Revenir à ${v}`,
  allChanges: 'Voir toutes les modifications',
  packagedStableDescription:
    'Ce paquet suit les versions stables. Installez Canary en parallèle pour essayer les builds préliminaires nocturnes sans remplacer cette application.',
  packagedStoreDescription:
    'Microsoft Store gère les mises à jour de cette version Stable. Canary est une installation parallèle distincte pour essayer les builds préliminaires nocturnes.',
  packagedCanaryDescription:
    'Ce paquet suit les builds préliminaires nocturnes Canary. Installez Stable en parallèle si vous souhaitez aussi les versions publiées.',
  packagedChannelDescription: (c: string) =>
    `Ce paquet est compilé pour le canal ${c}. Installez Stable en parallèle si vous souhaitez aussi les versions publiées.`,
  aboutCanary: 'À propos de Canary',
  downloadCanary: 'Télécharger Canary',
  downloadStable: 'Télécharger Stable'
}
