import type { InboxCopy } from './types_inbox'

export const frInbox: InboxCopy = {
  title: 'Boîte de réception',
  unreadCount: (count: number) => `${count} non lus`,
  loading: 'Chargement de la boîte de réception…',
  loadFailed: 'Impossible de charger la boîte de réception',
  emptyTitle: 'Aucun résultat pour l’instant',
  emptyDesc:
    "Cette boîte de réception affiche les résultats que les tâches planifiées de ce profil envoient ici. Consultez les paramètres de livraison et les exécutions récentes d'une tâche dans Tâches planifiées.",
  running: 'En cours',
  unread: 'Non lu',
  noPreview: 'Terminée sans réponse.',
  refresh: 'Actualiser',
  refreshing: 'Actualisation…',
  markReadFailed: 'Impossible de marquer le résultat comme lu',
  newResultsTitle: (count: number) => `${count} nouveaux résultats de tâches planifiées`,
  newResultsBody: 'Ouvrez la boîte de réception pour les lire.',
  today: 'Aujourd’hui',
  earlier: 'Plus tôt',
  saveAsChat: 'Enregistrer comme discussion',
  openSaved: 'Ouvrir la discussion enregistrée',
  askFollowUp: 'Poser une question',
  openFollowUp: 'Ouvrir le suivi',
  keepFailed: 'Impossible de conserver ce résultat',
  savedNotice: 'Enregistré comme discussion. Elle reste quand ce résultat quitte Aujourd’hui.'
}
