import type { InboxCopy } from './types_inbox'

export const frInbox: InboxCopy = {
  fromChat: 'Dans votre conversation',
  messageGone: "Ce message n'est plus dans la conversation. Il a peut-être été supprimé ou résumé.",
  openFailed: "Impossible d'ouvrir cette conversation",
  hermesEntry: 'Hermes',
  hermesEntryHint: 'Votre conversation en cours',
  title: 'Boîte de réception',
  unreadCount: (count: number) => `${count} non lus`,
  loading: 'Chargement de la boîte de réception…',
  loadFailed: 'Impossible de charger la boîte de réception',
  emptyTitle: 'Aucun résultat pour l’instant',
  emptyDesc:
    "Les messages de Hermes et de vos bots, et les résultats que vos tâches planifiées envoient ici. Vérifiez la livraison et les dernières exécutions d'une tâche dans Tâches planifiées.",
  running: 'En cours',
  unread: 'Non lu',
  noPreview: 'Terminée sans réponse.',
  refresh: 'Actualiser',
  refreshing: 'Actualisation…',
  markReadFailed: 'Impossible de marquer le résultat comme lu',
  newResultsTitle: (count: number) => `${count} nouveaux résultats de tâches planifiées`,
  newResultsBody: 'Ouvrez la boîte de réception pour les lire.'
}
