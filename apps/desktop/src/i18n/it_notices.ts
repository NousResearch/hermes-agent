import type { TranslationOverrides } from './define-locale'
import { itDesktopCommands } from './it_desktop_commands'
import { itSessionCommands } from './it_session_commands'

// Avvisi della shell (toast display remoto, butterbar), sparsi in it.ts.
export const itNotices = {
  remoteDisplayBanner: {
    message: reason =>
      `Rendering software attivo: rilevato uno schermo remoto (${reason}). L’accelerazione GPU è stata disattivata per evitare lo sfarfallio.`
  },
  butterbar: {
    goTo: (index, total) => `Mostra avviso ${index} di ${total}`,
    legal: {
      before: 'L’uso di Hermes Agent è soggetto ai nostri ',
      terms: 'Termini di servizio',
      between: ' e ',
      privacy: 'Informativa sulla privacy',
      after: '.'
    }
  },
  promptNotices: {
    compactedTurnUnavailable:
      'Quel messaggio è stato riassunto durante la compressione della chat, quindi non può più essere ripristinato o modificato.',
    staleTurnUnavailable: 'Quel messaggio non è più nella cronologia di questa chat.',
    legacySendUnconfirmed:
      'Questo server non ha potuto confermare l’invio precedente di questo messaggio, quindi potrebbe essere già stato elaborato. Controlla la conversazione prima di inviarlo di nuovo.',
    mcpReloadDeferred:
      'Questa chat è occupata: la modifica MCP si applica quando il turno in corso termina e MCP si ricarica, o alla riapertura della chat',
    mcpReloadUnavailable: servers => `Connessione non riuscita: ${servers}`,
    sessionCommands: itSessionCommands,
    desktopCommands: itDesktopCommands,
    restoredDraftAttachmentsDropped: 'Gli allegati del tuo messaggio non inviato non sono stati ripristinati. Allega di nuovo prima di inviare.',


  },
  keepAwakeOffer: {
    title: 'Il computer si è spento mentre Hermes lavorava',
    message:
      'Hermes può mantenere il computer sveglio mentre un’attività è in esecuzione. Lo schermo si spegne comunque, e a batteria il computer potrebbe comunque andare in riposo.',
    action: 'Tieni sveglio il computer mentre lavora'
  },
  freePlanLimit: {
    title: 'Hai raggiunto il limite gratuito',
    body: time =>
      (time ? `Il tuo utilizzo gratuito si azzera alle ${time}. ` : '') +
      'I piani partono da 20 $ al mese, con utilizzo incluso su qualsiasi modello e Hermes nel cloud, che continua a lavorare anche a computer spento.',
    status: time => (time ? `Limite gratuito raggiunto · Si azzera alle ${time}` : 'Limite gratuito raggiunto'),
    viewPlans: 'Vedi i piani',
    sendWhenResets: 'Invia quando si azzera',
    sendsAt: time => `Invio alle ${time}`,
    welcomeBack: 'Eccoti di nuovo! Vuoi che invii il prompt precedente?',
    sendPrompt: 'Invia il prompt precedente'
  },
  billingBlock: {
    titleNous: 'Senza crediti Nous',
    titleProvider: provider => `Senza crediti: ${provider}`,
    fallbackMessage: 'Il tuo account ha esaurito i crediti. Aggiungi crediti per continuare.',
    openBilling: 'Apri la fatturazione',
    addCredits: 'Aggiungi crediti',
    dismiss: 'Ignora'
  },
  connectorOffer: {
    heading: 'Mantieni le app connesse',
    body: 'Accedi con un account Nous gratuito per mantenere su tuo account le app che hai collegato, come Gmail o Slack.'
  }
} satisfies Pick<
  TranslationOverrides,
  | 'remoteDisplayBanner'
  | 'butterbar'
  | 'promptNotices'
  | 'keepAwakeOffer'
  | 'connectorOffer'
  | 'billingBlock'
  | 'freePlanLimit'
>
