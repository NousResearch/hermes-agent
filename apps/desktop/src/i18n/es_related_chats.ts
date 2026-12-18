import type { RelatedChatsCopy } from './types_related_chats'

export const esRelatedChats: RelatedChatsCopy = {
  label: (goalTitle, count) => `Chats relacionados · ${goalTitle} (${count})`,
  thisChat: 'Este chat',
  untitled: 'Chat sin título',
  unavailable: 'No disponible',
  unavailableHint: 'Este chat se eliminó. El vínculo se conserva, pero no se abre otro chat en su lugar.',
  open: title => `Abrir ${title}`,
  loadFailed: 'No se pudieron cargar los chats relacionados',
  briefings: {
    label: (goalTitle, count) => `Informes · ${goalTitle} (${count})`,
    resume: report => `Retomar ${report}`,
    openNext: 'Abrir el siguiente informe',
    open: report => `Abrir ${report}`,
    read: 'Leído',
    unread: 'Sin leer',
    unavailable: 'No disponible',
    openFailed: 'No se pudo abrir el informe',
    confirmFailed: 'Se mostró, pero no se pudo marcar como leído.',
    notMarked: reason => `${reason} No se marcó nada como leído.`,
    fellThrough: goalTitle => `El informe solicitado ya no existe, así que se abrió el siguiente de ${goalTitle}.`,
    viewerHint: goalTitle => `Informe de ${goalTitle}`
  }
}
