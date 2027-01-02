import type { InboxCopy } from './types_inbox'

export const frInbox: InboxCopy = {
  title: 'Boîte de réception',
  unreadCount: (count: number) => `${count} non lus`,
  loading: 'Chargement de la boîte de réception…',
  loadFailed: 'Impossible de charger la boîte de réception',
  unsupported:
    'Le Hermes auquel cette app est connectée ne propose pas la boîte de réception. S’il s’agit d’une ancienne version, mettez-le à jour, puis réessayez.',
  emptyTitle: 'Aucun résultat pour l’instant',
  emptyDesc:
    "Cette boîte de réception affiche les résultats que les tâches planifiées envoient ici. Consultez les paramètres de livraison et les exécutions récentes d'une tâche dans Tâches planifiées.",
  running: 'En cours',
  all: 'Tous',
  unread: 'Non lu',
  caughtUp: 'Vous êtes à jour',
  showAll: 'Afficher tous les résultats',
  earlierResults: (count: number) => `${count} ${count === 1 ? 'résultat précédent' : 'résultats précédents'}`,
  failedCount: (count: number) => `${count} en échec`,
  runningCount: (count: number) => `${count} en cours`,
  noPreview: 'Terminée sans réponse.',
  rowActions: (name: string) => `Actions pour ${name}`,
  refresh: 'Actualiser',
  refreshing: 'Actualisation…',
  markReadFailed: 'Impossible de marquer le résultat comme lu',
  markAllReadFailed: 'Impossible de marquer tous les résultats comme lus',
  newResultsTitle: (count: number) => `${count} nouveaux résultats de tâches planifiées`,
  newResultsBody: 'Ouvrez la boîte de réception pour les lire.',
  resultGone: "Ce résultat n'est plus dans la boîte de réception.",
  waiting: {
    title: 'En attente de vous',
    count: (count: number) => `${count} en attente de vous`,
    kinds: {
      approval: 'Approbation',
      card: 'Carte bloquée',
      lost_turn: 'Tour interrompu',
      question: 'Question'
    },
    blocks: {
      chat: () => 'Cette discussion attend votre réponse',
      nothing: () => 'La discussion a continué sur autre chose',
      queue: (held: number) => `Cette discussion est arrêtée. Messages en attente : ${held}`,
      task: (held: number) => `La carte est arrêtée. Cartes en attente : ${held}`,
      turn: () => 'Le tour en cours attend votre réponse'
    },
    choices: {
      once: 'Autoriser une fois',
      session: 'Autoriser pour cette discussion',
      deny: 'Refuser',
      discard: 'Abandonner'
    },
    untitled: 'Discussion sans titre',
    answerLabel: 'Votre réponse',
    openChat: 'Ouvrir la discussion',
    dismiss: 'Écarter la question',
    alreadyAnswered: (answer: string) => `Déjà répondu : ${answer}`,
    inChat: 'Vous avez écrit dans cette discussion depuis, la question est donc close. Répondez-y là-bas si elle compte encore.',
    seeChat: 'Cette demande contient des détails qui ne tiennent pas ici. Ouvrez la discussion pour l’autoriser.',
    gone: 'Ceci ne vous attend plus : répondu, expiré ou discussion supprimée.',
    answerFailed: 'Impossible d’envoyer la réponse'
  }
}
