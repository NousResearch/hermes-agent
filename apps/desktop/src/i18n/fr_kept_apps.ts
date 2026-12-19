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
  saveFailed: 'Impossible d’enregistrer les saisies de cette app'
}
