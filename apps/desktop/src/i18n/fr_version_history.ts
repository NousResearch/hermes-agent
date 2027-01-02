import type { VersionHistoryTranslations } from './types_version_history'

export const frVersionHistory: VersionHistoryTranslations = {
  title: 'Historique des versions',
  previewFile: 'Aperçu du fichier',
  loading: 'Chargement des versions',
  loadFailed: reason => `Impossible de charger les versions : ${reason}`,
  retry: 'Réessayer',
  emptyTitle: 'Aucune version enregistrée pour l’instant',
  emptyBody: 'Hermes enregistre une version avant de modifier un fichier. Aucune ne contient encore ce fichier.',
  disabledTitle: 'Les points de restauration sont désactivés',
  disabledBody:
    'Activez Points de restauration dans Paramètres → Sécurité, et Hermes enregistrera une version avant de modifier un fichier.',
  openSettings: 'Ouvrir les réglages des points de restauration',
  unsupportedTitle: 'L’historique des versions n’est pas disponible ici',
  unsupportedBody:
    'Cette conversation s’exécute sur un Hermes plus ancien. Mettez-le à jour pour voir et restaurer les versions des fichiers.',
  noSessionTitle: 'Ouvrez d’abord la conversation',
  noSessionBody: 'Ouvrez une conversation dans le même dossier de projet pour voir les versions enregistrées.',
  sandboxTitle: 'Aucune version pour ce dossier',
  sandboxBody:
    'Cette conversation travaille dans un conteneur ou via SSH. Hermes ne conserve des versions que pour les dossiers de l’ordinateur où il s’exécute.',
  current: 'Actuelle',
  beforeEdit: 'Avant une modification de fichier',
  beforeCommand: command => `Avant d’exécuter : ${command}`,
  beforeRestore: 'Avant une restauration',
  changes: 'Modifications',
  changesHint: 'Ce que la restauration change : les lignes vertes reviennent, les rouges disparaissent.',
  same: 'Identique au fichier actuel.',
  unavailable: 'Cette version ne peut pas être affichée.',
  restore: 'Restaurer cette version',
  restoring: 'Restauration…',
  confirmTitle: name => `Restaurer ${name} ?`,
  confirmBody: when =>
    `Le fichier revient à la version du ${when}. Son contenu actuel est remplacé. Les autres fichiers et cette conversation ne changent pas.`,
  restored: when => `Version du ${when} restaurée.`,
  conflict:
    'Rien n’a été restauré, car le fichier a changé après l’ouverture de cette comparaison. La comparaison est maintenant à jour : vérifiez-la, puis restaurez à nouveau.',
  restoreFailed: reason => `Le fichier n’a pas été restauré. ${reason}`,
  unsaved:
    'Ce fichier a des modifications non enregistrées dans son aperçu. Enregistrez-les ou annulez-les avant de restaurer une version.',
  saveCopy: 'Enregistrer une copie',
  copySaved: when => `Copie de la version du ${when} enregistrée.`,
  copyFailed: reason => `La copie n’a pas été enregistrée. ${reason}`
}
