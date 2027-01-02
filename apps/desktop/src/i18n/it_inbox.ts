import type { InboxCopy } from './types_inbox'

export const itInbox: InboxCopy = {
  title: 'Posta in arrivo',
  unreadCount: (count: number) => `${count} da leggere`,
  loading: 'Caricamento della posta in arrivo…',
  loadFailed: 'Impossibile caricare la posta in arrivo',
  emptyTitle: 'Ancora nessun risultato',
  emptyDesc: 'Qui arrivano i risultati che le attività pianificate mandano alla posta in arrivo. Controlla le impostazioni di consegna e le ultime esecuzioni di un’attività in Attività pianificate.',
  running: 'In esecuzione',
  unread: 'Non letto',
  noPreview: 'Terminata senza una risposta.',
  refresh: 'Aggiorna',
  refreshing: 'Aggiornamento…',
  markReadFailed: 'Impossibile segnare il risultato come letto',
  newResultsTitle: (count: number) =>
    `${count} ${count === 1 ? 'nuovo risultato' : 'nuovi risultati'} di attività pianificate`,
  newResultsBody: 'Apri la posta in arrivo per leggerli.',
  unsupported: 'La versione di Hermes a cui è collegata questa app non offre la posta in arrivo. Se è una versione vecchia, aggiornala e riprova.',
  all: 'Tutti',
  caughtUp: 'Hai letto tutto',
  showAll: 'Mostra tutti i risultati',
  earlierResults: (count) => `${count} ${count === 1 ? 'risultato precedente' : 'risultati precedenti'}`,
  failedCount: (count) => `${count} ${count === 1 ? 'non riuscito' : 'non riusciti'}`,
  runningCount: (count) => `${count} in esecuzione`,
  rowActions: (name) => `Azioni per ${name}`,
  markAllReadFailed: 'Impossibile segnare tutti i risultati come letti',
  resultGone: 'Questo risultato non è più nella posta in arrivo.'
}
