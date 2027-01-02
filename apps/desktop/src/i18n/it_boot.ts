import type { TranslationOverrides } from './define-locale'

// Testi della schermata d’avvio, composti da it_app.ts.
export const itBoot = {
  ready: 'Hermes Desktop è pronto',
  desktopBootFailedWithMessage: message => `Avvio del desktop non riuscito: ${message}`,
  steps: {
    connectingGateway: 'Connessione al gateway desktop live',
    loadingSettings: 'Caricamento della configurazione di Hermes',
    loadingSessions: 'Caricamento delle sessioni recenti',
    retryingRemoteBackend: 'Riconnessione al backend remoto di Hermes…',
    startingDesktopConnection: 'Avvio della connessione desktop',
    startingHermesDesktop: 'Avvio di Hermes Desktop…'
  },
  // Copy d’avvio della webapp: una scheda del browser non nomina l’app desktop (lib/boot-copy).
  webapp: {
    ready: 'Hermes è pronto',
    steps: {
      startingConnection: 'Avvio della connessione',
      startingHermes: 'Avvio di Hermes…'
    },
    loadingHeadline: 'Caricamento dell’app web…'
  },
  errors: {
    backgroundExited:
      'Il servizio che esegue le tue chat si è chiuso in modo imprevisto. Riavvialo per continuare; le tue chat e le impostazioni sono al sicuro.',
    backgroundExitedDuringStartup: 'Hermes si è interrotto subito dopo l’avvio.',
    backendStopped: 'Hermes ha smesso di funzionare in background',
    restartHermes: 'Riavvia Hermes',
    openLogs: 'Apri i log',
    desktopBootFailed: 'Impossibile avviare Hermes',
    gatewayConnectionLost: 'Hermes ha perso la connessione',
    gatewayConnectionLostDetail:
      'Stiamo provando a riconnetterci. Puoi continuare a leggere e a scrivere bozze. Se il problema persiste, riconnetti ora o controlla le impostazioni di connessione.',
    reconnectNow: 'Riconnetti ora',
    connectionSettings: 'Impostazioni di connessione',
    gatewaySignInRequired: 'Il tuo Hermes remoto ti ha disconnesso',
    gatewaySignInRequiredDetail: 'Accedi di nuovo per riconnetterti. Le tue chat e le impostazioni sono al sicuro.',
    signInAgain: 'Accedi di nuovo',
    ipcBridgeUnavailable: 'Hermes Desktop non è riuscito a comunicare con il proprio livello in background. Riavvia l’app.',
    machineUpdating: machine => `Hermes su ${machine} è in fase di aggiornamento`,
    machineUpdatingDetail: 'Le sue chat si riaprono al termine dell’aggiornamento. Hermes si riconnette da solo.',
    machineSignedOut: machine => `Disconnesso da ${machine}`,
    gatewayStopped: (machine) => (machine ? `Hermes è fermo su ${machine}` : 'Hermes è fermo su quella macchina'),
    gatewayStoppedDetail: 'Qualcuno lo ha fermato lì, quindi Hermes non si è riavviato da solo. Avvialo quando ti servono le sue chat.',
    startStoppedGateway: 'Avvia Hermes'
  },
  causes: {
    exitedEarly: 'Il servizio in background di Hermes si è interrotto subito dopo l’avvio.',
    timedOut: 'Il servizio in background di Hermes non ha risposto in tempo.',
    permission: 'Hermes non è riuscito a scrivere nella propria cartella dati (problema di permessi).',
    diskFull: 'Il disco è pieno, quindi Hermes non è riuscito ad avviarsi.',
    portInUse: 'Un altro programma sta usando la porta di rete di cui Hermes ha bisogno.',
    installMissing: 'Manca una parte dell’installazione di Hermes. Scegli Ripara installazione per ripristinarla.',
    savedState: 'Questa versione di Hermes non riesce a leggere una parte del lavoro salvato, quindi non si è avviata.'
  },
  failure: {
    title: 'Impossibile avviare Hermes',
    description:
      'Il servizio in background di Hermes non si è avviato. Prova una delle azioni di recupero qui sotto. Nessuna di queste elimina le tue chat o le tue impostazioni.',
    details: 'Dettagli',
    remoteTitle: 'È necessario accedere al gateway remoto',
    remoteDescription:
      'La tua sessione del gateway remoto è scaduta. Accedi di nuovo per riconnetterti. Questa operazione non elimina le tue chat né la tua configurazione.',
    retry: 'Riprova',
    repairInstall: 'Ripara installazione',
    useLocalGateway: 'Usa il gateway locale',
    gatewaySettings: 'Configurazione del gateway',
    back: 'Indietro',
    openLogs: 'Apri i log',
    repairHint: 'La riparazione esegue di nuovo il programma di installazione e può richiedere alcuni minuti su una macchina nuova.',
    bundledReinstallHint:
      'Questa installazione integrata non può ripararsi dall’interno dell’app: reinstalla l’app per ripristinarne il backend.',
    reinstallApp: 'Reinstalla l’app',
    remoteSignInHint: signInLabel =>
      `Disconnette la sessione salvata del browser remoto, poi apre ${signInLabel}. Usa il gateway locale per passare al backend incluso.`,
    signOutAndSignIn: 'Disconnetti e accedi',
    remoteFailureHint: 'Controlla l’URL e accedi da Configurazione del gateway, oppure passa al gateway locale.',
    cloudDownTitle: 'L’agente di Nous Cloud non è disponibile',
    cloudDownDescription:
      'L’agente nel cloud gestito da Nous a cui si connette questo gateway restituisce un errore del server. Non è possibile riavviarlo da qui: controllane lo stato, passa al gateway locale o chiedi aiuto.',
    cloudDownHint:
      'I pulsanti qui sotto aprono il Nous Portal (stato e controlli dell’istanza) e il nostro Discord per ottenere aiuto.',
    cloudDownCheckPortal: 'Vedi lo stato nel Portal',
    cloudDownDiscord: 'Chiedi aiuto su Discord',
    hideRecentLogs: 'Nascondi log recenti',
    showRecentLogs: 'Mostra log recenti',
    signedInTitle: 'Accesso effettuato',
    signedInMessage: 'Riconnessione al gateway remoto…',
    signInIncompleteTitle: 'Accesso incompleto',
    signInIncompleteMessage: 'La finestra di accesso si è chiusa prima del termine dell’autenticazione.',
    signInFailed: 'Impossibile accedere',
    signInToRemoteGateway: 'Accedi al gateway remoto',
    signInWithProvider: provider => `Accedi con ${provider}`,
    identityProvider: 'il tuo provider di identità',
  webappDescription: 'Esegui hermes webapp su questo computer per autenticare questo browser.',
  webappTitle: 'Accedi a Hermes',
    browserSignInIncompleteMessage: 'L’accesso nel browser non è stato completato.',
    savedStateGuide: 'Apri la guida al ripristino',
    savedStateHint: 'Se di recente sei passato a una versione precedente di Hermes, reinstalla quella più recente. Altrimenti usa la guida per ripristinare le chat precedenti all’aggiornamento.',


  },
  updateHold: {
    title: 'Un aggiornamento precedente trattiene ancora Hermes',
    titleUnverified: 'Hermes non può confermare che l’ultimo aggiornamento sia terminato',
    description:
      'Hermes sta rinviando l’avvio per non caricare file che un aggiornamento potrebbe ancora modificare. Si avvia da solo appena il blocco termina.',
    heldByProcess: pid =>
      `L’aggiornamento (processo ${pid}) è terminato, ma un processo da esso avviato trattiene ancora l’installazione di Hermes.`,
    heldUnknown: 'Un aggiornamento è terminato, ma un processo da esso avviato trattiene ancora l’installazione di Hermes.',
    unverified:
      'L’assistente di aggiornamento non è riuscito a verificare chi possiede l’installazione di Hermes in questo momento. Hermes continua a controllare.',
    since: time => `In attesa da ${time}`,
    lastChecked: time => `Ultima verifica ${time}`,
    recoveryHint:
      'Di solito si risolve in pochi minuti. Altrimenti: chiudi Hermes, termina i processi git o hermes residui (o riavvia il computer), poi riapri Hermes.',
    checkAgain: 'Verifica di nuovo',
    quit: 'Esci da Hermes',
    openLogs: 'Apri i log',
    startAnyway: 'Avvia comunque…',
    confirmTitle: 'Avviare Hermes mentre l’aggiornamento lo trattiene ancora?',
    confirmBody:
      'Il processo di aggiornamento residuo potrebbe ancora modificare i file di Hermes. Avviarlo ora può caricare un’installazione aggiornata a metà, che potrebbe non funzionare finché non esegui di nuovo l’aggiornamento. Hermes registra questa scelta nei propri log e lascia al suo posto il marcatore di aggiornamento.',
    confirmKeepWaiting: 'Continua ad attendere',
    confirmStart: 'Avvia comunque',
    startAnywayRefused: 'Ciò che tratteneva l’installazione è cambiato prima che Hermes potesse avviarsi. Controlla e riprova.'
  },
  loadingDesktopHeadline: 'Caricamento dell’app desktop…',
  loadingSubtitle: 'Si apre qui appena il tuo agente è pronto. Può volerci qualche istante.',
  crashNotice: {
        rendererTitle: 'Hermes ha ricaricato la finestra',
        rendererMessage: (reason: string) =>
          `La finestra si è chiusa in modo imprevisto (Chromium ha segnalato: ${reason}) e Hermes l’ha ricaricata. Le chat salvate prima restano.`,
        killedHint: '«killed» significa che qualcosa al di fuori della finestra l’ha terminata: spesso è il sistema che recupera memoria, ma può essere anche un altro programma.',
        uncleanTitle: 'L’ultima volta Hermes non si è chiuso normalmente',
        uncleanMessage:
          'L’ultima volta Hermes si è fermato senza una chiusura normale, per esempio per un crash, una chiusura forzata, il sistema che l’ha terminato per poca memoria o lo spegnimento del computer. Le chat salvate prima restano; una risposta ancora in corso potrebbe essere incompleta.',
        nextSteps:
          'Se succede di nuovo, apri i log o esegui hermes debug share --local in un terminale. Rivedi il report e togli i dati privati prima di condividerlo con l’assistenza. Questo avviso non invia nulla.',
        openLogs: 'Apri i log',
        getHelp: 'Chiedi aiuto'
      }
} satisfies TranslationOverrides['boot']
