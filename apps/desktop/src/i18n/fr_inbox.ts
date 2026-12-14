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
  needsReview: 'À examiner',
  markReviewed: 'Marquer comme examiné',
  reopen: 'Rouvrir',
  reviewFailed: "Impossible d'enregistrer l'examen",
  archived: 'Archivé',
  older: 'Afficher les résultats plus anciens',
  olderFailed: 'Impossible de charger les résultats plus anciens',
  summary: (unread: number, needsReview: number, kept: number) =>
    `${unread} non lus · ${needsReview} à examiner · ${kept} conservés`
}
