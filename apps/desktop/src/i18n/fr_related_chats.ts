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
  briefings: {
    label: (goalTitle, count) => `Comptes rendus · ${goalTitle} (${count})`,
    resume: report => `Reprendre ${report}`,
    openNext: 'Ouvrir le compte rendu suivant',
    open: report => `Ouvrir ${report}`,
    read: 'Lu',
    unread: 'Pas encore lu',
    unavailable: 'Indisponible',
    openFailed: "Impossible d'ouvrir le compte rendu",
    confirmFailed: 'Affiché, mais impossible de le marquer comme lu.',
    notMarked: reason => `${reason} Rien n'a été marqué comme lu.`,
    fellThrough: goalTitle => `Le compte rendu demandé a disparu ; le suivant pour ${goalTitle} a été ouvert.`,
    viewerHint: goalTitle => `Compte rendu pour ${goalTitle}`
  }
}
