import type { InboxCopy } from './types_inbox'

export const itInbox: InboxCopy = {
  title: 'Posta in arrivo',
  unreadCount: (count: number) => `${count} da leggere`,
  loading: 'Caricamento della posta in arrivo…',
  loadFailed: 'Impossibile caricare la posta in arrivo',
  emptyTitle: 'Ancora nessun risultato',
  emptyDesc: 'Quando un’attività pianificata termina, il suo risultato arriva qui.',
  running: 'In esecuzione',
  unread: 'Non letto',
  noPreview: 'Terminata senza una risposta.',
  refresh: 'Aggiorna',
  refreshing: 'Aggiornamento…',
  markReadFailed: 'Impossibile segnare il risultato come letto',
  newResultsTitle: (count: number) =>
    `${count} ${count === 1 ? 'nuovo risultato' : 'nuovi risultati'} di attività pianificate`,
  newResultsBody: 'Apri la posta in arrivo per leggerli.'
}
