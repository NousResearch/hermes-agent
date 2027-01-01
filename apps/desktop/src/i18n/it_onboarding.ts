import type { TranslationOverrides } from './define-locale'

export const itOnboarding: TranslationOverrides['onboarding'] = {
  headerTitle: 'Configuriamo Hermes Agent',
  headerDesc: 'Collega un provider di modelli per iniziare a chattare. La maggior parte delle opzioni richiede un clic.',
  preparingInstall: 'Hermes sta completando l’installazione. Al primo avvio di solito richiede meno di un minuto.',
  setupSlowTitle: 'La configurazione sta richiedendo più tempo del solito.',
  setupSlowBody: 'Hermes sta ancora avviandosi in background.',
  continueWithoutSetup: 'Continua senza configurazione',
  starting: 'Avvio di Hermes…',
  lookingUpProviders: 'Ricerca dei provider...',
  collapse: 'Comprimi',
  otherProviders: 'Altri provider',
  haveApiKey: 'Ho una chiave API',
  chooseLater: 'Sceglierò un provider più tardi',
  recommended: 'Consigliato',
  connected: 'Connesso',
  featuredPitch: 'Un abbonamento, oltre 300 modelli frontier: il modo consigliato di usare Hermes',
  fireworksPitch: 'API diretta ai modelli: modelli frontier ospitati su Fireworks',
  localModelsTitle: 'Esegui modelli localmente',
  localModelsPitch: 'Senza account: scarica un modello ed eseguilo su questo computer',
  openRouterPitch: 'Una chiave, centinaia di modelli: un buon valore predefinito',
  apiKeyOptions: {
    fireworks: {
      short: 'API diretta al modello',
      description: 'Accesso diretto ai modelli ospitati su Fireworks AI.'
    },
    openrouter: {
      short: 'una chiave, tanti modelli',
      description:
        'Ospita centinaia di modelli dietro un’unica chiave. Buon valore predefinito per le nuove installazioni.'
    },
    openai: {
      short: 'modelli tipo GPT',
      description: 'Accesso diretto ai modelli di OpenAI.'
    },
    gemini: {
      short: 'modelli Gemini',
      description: 'Accesso diretto ai modelli di Google Gemini.'
    },
    xai: {
      short: 'modelli Grok',
      description: 'Accesso diretto ai modelli Grok di xAI.'
    },
    local: {
      short: 'self-hosted',
      description:
        'Punta Hermes a un endpoint locale o self-hosted compatibile con OpenAI (vLLM, llama.cpp, Ollama, ecc.).'
    }
  },
  backToSignIn: 'Torna all’accesso',
  getKey: 'Ottieni una chiave',
  replaceCurrent: 'Sostituisci valore attuale',
  pasteApiKey: 'Incolla chiave API',
  localApiKeyPlaceholder: 'Chiave API (opzionale; solo se il tuo endpoint la richiede)',
  localModelNamePlaceholder: 'Nome del modello (ad es. command-a-plus-05-2026)',
  couldNotSave: 'Impossibile salvare la credenziale.',
  connecting: 'Connessione in corso',
  update: 'Aggiorna',
  flowSubtitles: {
    pkce: 'Apre il browser per l’accesso, poi si continua qui',
    device_code: 'Apre una pagina di verifica nel tuo browser; Hermes si connette automaticamente',
    external: 'Accedi una volta dal tuo terminale e torna qui per chattare'
  },
  startingSignIn: provider => `Avvio dell’accesso con ${provider}...`,
  verifyingCode: provider => `Verifica del tuo codice con ${provider}...`,
  connectedProvider: provider => `${provider} connesso`,
  connectedPicking: provider => `${provider} connesso. Scelta del modello predefinito in corso...`,
  signInFailed: 'Accesso non riuscito. Riprova.',
  signInExpired:
    'La pagina di accesso è scaduta prima che finissi. Riprova e completa il passaggio nel browser entro pochi minuti, oppure usa una chiave API.',
  signInDidNotFinish: (provider: string) =>
    `L’accesso con ${provider} non è stato completato. Controlla la tua connessione a internet e riprova, oppure scegli un altro provider.`,
  tryAgain: 'Riprova',
  useApiKeyInstead: 'Usa una chiave API',
  errorDetails: 'Dettagli',
  pickDifferentProvider: 'Scegli un altro provider',
  signInWith: provider => `Accedi con ${provider}`,
  openedBrowser: provider => `Abbiamo aperto ${provider} nel tuo browser.`,
  authorizeThere: 'Autorizza Hermes lì.',
  copyAuthCode: 'Copia il codice di autorizzazione e incollalo qui sotto.',
  pasteAuthCode: 'Incolla codice di autorizzazione',
  reopenAuthPage: 'Riapri pagina di autorizzazione',
  waitingAuthorize: 'In attesa della tua autorizzazione...',
  externalPending: provider =>
    `${provider} effettua l’accesso con la propria CLI. Esegui questo comando in un terminale e poi torna qui e scegli "Accesso già effettuato":`,
  qwenOAuthDiscontinued:
    'L’accesso OAuth a Qwen è stato dismesso. Esegui questo comando in un terminale, scegli un provider Qwen con chiave API e poi torna qui e scegli "Accesso già effettuato":',
  signedIn: 'Accesso già effettuato',
  deviceCodeOpened: provider => `Abbiamo aperto ${provider} nel tuo browser. Inserisci questo codice lì:`,
  reopenVerification: 'Riapri pagina di verifica',
  copy: 'Copia',
  defaultModel: 'Modello predefinito',
  freeTier: 'Piano gratuito',
  pro: 'Pro',
  free: 'Gratis',
  price: (input, output) => `${input} in ingresso / ${output} in uscita per Mtok`,
  change: 'Cambia',
  startChatting: 'Inizia',
  docs: provider => `Documentazione di ${provider}`,
  cliSignIn: {
    intro: 'Il browser apre la pagina di accesso. Approva lì e Hermes completa il resto.',
    runYourself: 'Preferisci il terminale? Esegui tu il comando',
    starting: 'Apertura della pagina di accesso…',
    opened: 'La pagina di accesso è aperta nel browser. Approva lì e qui si completa da solo. Se la pagina mostra invece un codice, incollalo qui sotto.',
    startButton: 'Apri la pagina di accesso',
    rowSubtitle: 'Accedi dal browser',
    codeLabel: 'Codice della pagina di accesso',
    codePlaceholder: 'Incolla il codice',
    reopen: 'Riapri la pagina di accesso',
    waiting: 'In attesa che tu completi l’accesso nel browser…',
    accountAddedTitle: 'Account aggiunto',
    signedInAgainTitle: 'Accesso effettuato',
    accountAdded: provider =>
      `Aggiunto un altro account ${provider}. Hermes passa all’account successivo quando uno raggiunge il limite del piano.`,
    signedInAgain: provider => `Nuovo accesso all’account ${provider} effettuato.`,
    accountsTitle: 'Account',
    accountsIntro: 'Hermes usa un account alla volta e passa al successivo quando raggiunge il limite del piano.',
    addAccount: provider => `Aggiungi un altro account ${provider}`,
    stateActive: 'In uso',
    stateReady: 'Pronto',
    stateSignedOut: 'Disconnesso',
    stateRateLimited: time => `Limite del piano raggiunto · torna disponibile alle ${time}`,
    signInAgain: 'Accedi di nuovo',
    remove: label => `Rimuovi ${label}`,
    removeDetail: 'Hermes smette di usare questo account e dimentica il suo accesso su questo computer. L’account in sé non cambia.'
  },
  defaultReadyDesc: 'Puoi cambiare il modello predefinito adesso o in qualsiasi momento dal composer.',
  defaultUnchangedDesc: 'Il modello predefinito non è cambiato. I nuovi modelli sono pronti nel selettore dei modelli.',
  runOnMachine: machine => `Eseguilo su ${machine}, non su questo computer.`,
  otherProvider: {
    title: (provider) => `${provider} non si può usare in questo momento`,
    message: (other) => `${other} è ancora connesso. Scegli uno dei suoi modelli per continuare la chat.`,
    chooseModel: 'Scegli un modello'
  }
}
