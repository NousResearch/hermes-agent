import type { RelatedChatsCopy } from './types_related_chats'

export const frRelatedChats: RelatedChatsCopy = {
  label: (goalTitle, count) => `Discussions liées · ${goalTitle} (${count})`,
  thisChat: 'Cette discussion',
  untitled: 'Discussion sans titre',
  unavailable: 'Indisponible',
  unavailableHint:
    "Cette discussion a été supprimée. Le lien est conservé, mais aucune autre discussion n'est ouverte à sa place.",
  open: title => `Ouvrir ${title}`,
  loadFailed: 'Impossible de charger les discussions liées',
  priorityLabel: groupTitle => `Priorité · ${groupTitle}`,
  priorityTopLevel: 'Objectifs de premier niveau',
  priorityHint: 'Faites glisser, ou appuyez sur Alt+Haut / Alt+Bas, pour classer les objectifs',
  priorityRow: (goalTitle, rank, count) => `${goalTitle}, ${rank} sur ${count}`,
  priorityReloaded: 'L’ordre a changé ailleurs et a été rechargé. Réessayez.',
  priorityFailed: 'Impossible d’enregistrer le nouvel ordre ; l’ordre enregistré est affiché.'
}
