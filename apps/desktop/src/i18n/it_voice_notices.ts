import type { Translations } from './types'

/** Avvisi vocali aggiunti dopo che `it_app.ts` è arrivato al limite di righe. */
export const itVoiceNotices: Partial<Translations['notifications']['voice']> = {
  autoFallback: (engine, vendor, next) =>
    `${engine} non si è avviato con il tuo account ${vendor}, quindi Automatico usa ${next} per questa chiamata.`,
  authFallbackQuota: (engine, account, vendor) =>
    `La franchigia vocale di ${account} è esaurita, quindi questa chiamata ${engine} usa la tua chiave API di ${vendor} (a pagamento al minuto).`,
  authFallbackRefused: (engine, account, vendor) =>
    `Il tuo piano ${account} ha rifiutato ${engine}, quindi questa chiamata usa la tua chiave API di ${vendor} (a pagamento al minuto).`,
  subscriptionRefused: (engine, account, vendor, hasKey) =>
    hasKey
      ? `${engine} non si è avviato con il tuo piano ${account}: la franchigia vocale è esaurita o la voce non è inclusa. Passa ${engine} alla tua chiave API di ${vendor} per continuare a parlare.`
      : `${engine} non si è avviato con il tuo piano ${account}: la franchigia vocale è esaurita o la voce non è inclusa. Aggiungi una chiave API di ${vendor} per continuare a parlare.`,
  useApiKey: vendor => `Usa la chiave API di ${vendor}`,
  ackCode: 'Ci sto lavorando.',
  ackDefault: 'Un momento.',
  ackSteer: 'Ricevuto, lo aggiungo.',
  ackWeb: 'Controllo subito.',
  promptApproval: what => `Hermes vuole ${what}. Deve procedere? Rispondi sì o no.`,
  promptChoices: list => `Le tue opzioni: ${list}.`,
  fullAnswerInChat: 'La risposta completa è nella chat.',
  progressCode: 'Ci sto ancora lavorando, sto sistemando i dettagli.',
  progressCodeLater: 'Sto ancora lavorando, sto mettendo tutto insieme.',
  progressDefault: 'Ci sto ancora lavorando.',
  progressDefaultLater: 'Ci sto ancora lavorando, questa richiede un po’ di tempo.',
  progressRead: 'Sto ancora cercando, sto leggendo i dettagli.',
  progressReadLater: 'Sto ancora leggendo, sto tirando fuori quello che conta.',
  progressSearch: 'Sto ancora cercando, sto guardando le fonti.',
  progressSearchLater: 'Sto ancora cercando, sto confrontando quello che ho trovato.',
  speechFailed: p => `Impossibile leggere ad alta voce le risposte: ${p} non ha funzionato. Le risposte restano nella chat; controlla Impostazioni > Voce.`,
  speechKeyRejected: p => `Impossibile leggere ad alta voce le risposte: ${p} ha rifiutato la chiave. Correggila in Impostazioni > Voce.`,
  speechProviderUnknown: 'il servizio vocale',
  liveEndedSessionLimit: 'La chiamata vocale dal vivo ha raggiunto il limite di 10 minuti del servizio.',
  liveCallAgain: 'Richiama',
  authFallbackToNous: (engine, account, vendor, fromKey) =>
    fromKey
      ? `La tua chiave API di ${vendor} non ha potuto gestire questa chiamata ${engine}, quindi usa i tuoi crediti Nous (a pagamento al secondo).`
      : `Il tuo piano ${account} non ha potuto gestire questa chiamata ${engine}, quindi usa i tuoi crediti Nous (a pagamento al secondo).`,
  speechUnavailable: 'Impossibile leggere ad alta voce le risposte: per questo agente non è configurata nessuna voce. Le risposte restano nella chat.',
  microphoneBlockedByWindows: 'Windows sta bloccando il microfono. Attiva Hermes Agent (o le app desktop) in Impostazioni di Windows > Privacy e sicurezza > Microfono, poi riprova.',
  chosenMicrophoneMissing: (name) => `“${name}” non è collegato. Viene usato il microfono predefinito.`,
  promptNotChosen: 'Non ho scelto niente.'
}
