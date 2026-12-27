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
  sidebarLayout: 'Disposition en barre latérale',
  results: 'Résultats de la boîte de réception',
  selectPrompt: 'Sélectionnez un résultat pour le lire.',
  openChat: 'Ouvrir le chat',
  viewRun: 'Voir l’exécution',
  runningNote: 'Toujours en cours. Vous pouvez la suivre et répondre une fois terminée.',
  searchResults: 'Rechercher des résultats',
  searchPlaceholder: 'Rechercher des résultats',
  unreadOnly: 'Non lus uniquement',
  noMatches: 'Aucun résultat ne correspond à votre recherche.',
  clearSearch: 'Effacer la recherche',
  noUnread: 'Aucun résultat non lu.',
  backToChats: 'Retour aux discussions',
  openTable: 'Ouvrir le tableau de la boîte de réception'
}
