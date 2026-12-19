import type { KeptAppsCopy } from './types_kept_apps'

export const frKeptApps: KeptAppsCopy = {
  keep: 'Garder comme app',
  keepTip: 'Garder cette page comme une app à rouvrir depuis la Bibliothèque',
  update: 'Mettre à jour l’app',
  updateTip: revision => `Enregistrer cette version comme révision ${revision + 1} de l’app gardée`,
  dialogTitle: 'Garder comme app',
  dialogUpdateTitle: 'Mettre à jour l’app gardée',
  dialogDescription:
    'L’app s’ouvre depuis Bibliothèque → Apps, même après un redémarrage ou si cette conversation a disparu.',
  nameLabel: 'Nom',
  upkeepLabel: 'Ce qu’elle conserve',
  staticLabel: 'Statique',
  staticHint: 'S’ouvre toujours telle que gardée. Ce que vous saisissez disparaît à la fermeture.',
  statefulLabel: 'Enregistre les saisies',
  statefulHint: 'Vos saisies sont enregistrées sur cet ordinateur et survivent aux mises à jour de la page.',
  networkLabel: 'Autoriser l’accès à internet',
  networkHint:
    'Permet à la page de charger des scripts, polices et données depuis le web. Laissez désactivé sauf besoin.',
  offlineLimit:
    'Désactivé bloque les requêtes web et les fichiers externes de la page. Cela n’empêche pas la page de naviguer dans son propre cadre ni d’ouvrir une connexion WebRTC : ne gardez que des pages fiables.',
  costNote:
    'Une app gardée n’appelle jamais de modèle et ne s’exécute jamais selon un calendrier : la garder ne coûte rien.',
  sourceNote: 'Son HTML reste un fichier modifiable dans le dossier de cet agent.',
  confirm: 'Garder l’app',
  confirmUpdate: 'Mettre à jour l’app',
  keeping: 'Enregistrement…',
  kept: 'App gardée',
  keptMessage: (title, path) => `${title} est dans Bibliothèque → Apps. Source : ${path}`,
  failed: 'Impossible de garder cette app',
  tab: 'Apps',
  search: 'Rechercher des apps',
  emptyTitle: 'Aucune app gardée',
  emptyDescription: 'Ouvrez dans l’aperçu une page créée par l’agent et choisissez Garder comme app.',
  upkeep: { static: 'Statique', stateful: 'Enregistre les saisies' },
  networkOn: 'Internet activé',
  networkOff: 'Hors ligne',
  revision: revision => `Révision ${revision}`,
  updated: 'Mise à jour',
  sourcePath: 'Source',
  copySourcePath: 'Copier le chemin de la source',
  remove: 'Supprimer',
  removeTitle: title => `Supprimer ${title} ?`,
  removeDescription: 'Supprime l’app, ses révisions et ses saisies enregistrées du dossier de cet agent.',
  listFailed: 'Impossible de charger les apps gardées',
  loadFailed: 'Impossible d’ouvrir cette app',
  saveFailed: 'Impossible d’enregistrer les saisies de cette app',
  actions: {
    approve: 'Ajouter un bouton',
    approveTitle: 'Ajouter un bouton à cette app',
    approveDescription:
      'Le bouton est à côté de la page, pas dedans : la page ne peut pas l’activer, et chaque clic vous demande d’abord.',
    labelField: 'Libellé du bouton',
    targetField: 'Ajoute un élément à',
    approveConfirm: 'Approuver',
    runEffect: (target, app, agent) =>
      `Ajoute un élément à ${target} dans ${app}, en tant qu’agent ${agent}. Rien d’autre ne change.`,
    valueField: 'Élément',
    valueRequired: 'Saisissez l’élément',
    runConfirm: 'Proposer',
    proposed: target => `Proposé dans ${target}`,
    snapshot: 'Instantané',
    snapshotTitle: 'Copie hors ligne des entrées enregistrées',
    snapshotDescription:
      'Enregistre un fichier avec toutes les entrées que cette app a enregistrées, votre dernière modification comprise. Les scripts ne s’exécutent pas : les vues que l’app construit en s’exécutant peuvent manquer, et le fichier ne peut exécuter aucune action de l’app en votre nom.',
    snapshotPanel: (source, agent, when, entries) =>
      `${source} · de l’agent ${agent} · ${when} · ${entries} entrées enregistrées`,
    snapshotSave: 'Enregistrer le fichier',
    snapshotUnsaved: 'Instantané non pris : votre dernière modification n’a pas pu être enregistrée',
    snapshotFailed: 'Impossible de prendre l’instantané',
    proposals: 'Éléments proposés',
    proposalsTitle: 'Propositions et boutons',
    proposalsDescription:
      'Ce que les boutons approuvés de cette app ont proposé, conservé sur cet ordinateur. La page ne peut ni lire ni modifier cette liste.',
    proposalsFailed: 'Impossible de lire les propositions',
    buttonsHeading: 'Boutons approuvés',
    noButtons: 'Aucun bouton approuvé.',
    buttonLine: (label, target, when) => `${label} · ajoute à ${target} · approuvé ${when}`,
    revoke: 'Révoquer',
    revokeTitle: label => `Révoquer « ${label} » ?`,
    revokeDescription: (label, target) =>
      `« ${label} » disparaît et les appuis suivants sont refusés. Les éléments déjà proposés sur ${target} restent.`,
    itemsHeading: 'Proposé',
    noProposals: 'Rien de proposé pour l’instant.',
    proposalLine: (value, target, agent, when) => `${value} · sur ${target} · en tant qu’agent ${agent} · ${when}`
  }
}
