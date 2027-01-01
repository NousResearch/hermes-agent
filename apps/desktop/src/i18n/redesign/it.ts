import type { RedesignOverlay } from './types'

// Italian wording for the redesigned shell: only the keys whose text differs from the base catalog.
export const itRedesign: RedesignOverlay = {
  inbox: {
    emptyDesc: 'Qui arrivano i risultati che le routine mandano alla posta in arrivo. Controlla le impostazioni di consegna e le ultime esecuzioni di una routine in Routine.',
    newResultsTitle: (count) => `${count} nuovi risultati di routine`,
  },
  sharedMetrics: {
    collectedMilestones: 'Configurazione: quali passaggi sono stati completati, connessioni ai provider, quante skill, plugin e routine',
    sending: 'Se scegli di condividere, Hermes invia le statistiche a Nous una volta al giorno con un ID casuale per questo agente. A parte una nota una tantum che Hermes è stato installato, le statistiche precedenti al consenso non vengono mai inviate. Puoi cambiare questa scelta quando vuoi nelle Impostazioni.',
    sendDesc: 'Solo conteggi, inviati una volta al giorno con un ID casuale per questo agente. Mai i tuoi messaggi, file, percorsi o testi di errore.',
    consentBody: 'Hermes può contare come lo usi: lunghezza delle chat, quali modelli e strumenti vengono eseguiti e quando qualcosa non funziona. Non registra mai i tuoi messaggi, file, percorsi né testi di errore.',
    collectedActivity: 'Chat: lunghezza, esito, tipo di errore, tempo attivo al giorno',
    collectedReliability: 'Stato dell’app: arresti anomali, velocità di avvio e di risposta, aggiornamenti, connessioni di messaggistica, quante macchine di ogni tipo colleghi, come accedono e si avviano, e se la connessione funziona',
  },
  appTour: {
    capabilities: {
      text: 'Skill, strumenti e plugin che il tuo agente può usare. Aggiungine altri qui.',
    },
    messaging: {
      text: 'Raggiungi il tuo agente da Telegram, Slack, Discord e altri.',
    },
    newSession: {
      text: 'Una nuova chat ha un proprio contesto. Usane una per attività.',
    },
  },
  firstRun: {
    intro: {
      greeting: 'Ciao, sono il tuo agente.',
    },
    guide: {
      upgradeRequired: 'Hermes su questa macchina va aggiornato per la configurazione senza chat. Su quella macchina esegui hermes update, riavvia Hermes e riprova. Le tue chat restano invariate.',
    },
  },
  connectors: {
    disclaimer: 'La connessione è facoltativa. Autorizza solo le app che vuoi far usare all’agente.',
    namedAccount: (app, alias) => `L’agente ha dato a questo account ${app} il nome ${alias}.`,
    unavailable: 'I connettori non sono disponibili in questa chat.',
  },
  catalog: {
    toolsets: {
      mostUsedBlurb: 'I set di strumenti che questo agente usa di più.',
      essentialsBlurb: 'Strumenti per le attività quotidiane dell’agente.',
      themes: {
        recall: {
          blurb: 'Ciò che l’agente ricorda e le skill e la cronologia che può cercare.',
        },
        more: {
          blurb: 'Tutto il resto che questo agente può attivare.',
        },
      },
    },
    installDescription: 'Questa skill sarà disponibile nelle nuove chat. Installa solo da fonti affidabili.',
    installHint: 'Controlla il sorgente prima di installare. Le modifiche si applicano alle nuove chat.',
  },
  connectorsPage: {
    page: {
      noMatchBody: 'Nessuna corrispondenza. Aggiungi il tuo server MCP per dare più strumenti all’agente.',
    },
    dialog: {
      disconnectBody: 'Questo disconnette l’account per tutti gli agenti che usano lo stesso account Nous, non solo questo agente. Puoi riconnetterti quando vuoi.',
      appSwitch: (name) => `L’agente può usare ${name}`,
      nousLine: 'Le app di Nous seguono il tuo account, non l’agente.',
      rulesSignIn: 'Accedi per cambiare ciò che l’agente può fare qui.',
    },
    accounts: {
      removeBody: 'Questo rimuove l’account connesso per tutti gli agenti che usano lo stesso account Nous, non solo questo agente. Gli altri account restano connessi.',
    },
    tools: {
      summaryTitle: (name) => `Cosa può fare l’agente con ${name}`,
      summaryPreviewTitle: (name) => `Cosa potrebbe fare l’agente con ${name} quando lo connetti`,
      goneBody: 'L’agente non può più chiamarlo. La riga resta finché non la rimuovi, quindi nulla scompare.',
    },
  },
  common: {
    bots: 'Agenti',
  },
  boot: {
    steps: {
      connectingGateway: 'Connessione alla macchina',
      loadingSessions: 'Caricamento delle chat recenti',
    },
    failure: {
      remoteTitle: 'È necessario accedere alla macchina remota',
      remoteDescription: 'La tua sessione della macchina remota è scaduta. Accedi di nuovo per riconnetterti. Questa operazione non elimina le tue chat né la tua configurazione.',
      useLocalGateway: 'Usa la macchina locale',
      gatewaySettings: 'Configurazione della macchina',
      remoteSignInHint: (signInLabel) => `Disconnette la sessione salvata del browser remoto, poi apre ${signInLabel}. Usa questa macchina per passare al backend incluso.`,
      remoteFailureHint: 'Controlla l’URL della macchina e accedi da Configurazione della macchina, oppure passa alla macchina locale.',
      cloudDownDescription: 'L’agente nel cloud gestito da Nous a cui sei connesso restituisce un errore del server. Non è possibile riavviarlo da qui: controllane lo stato, passa alla macchina locale o chiedi aiuto.',
      signedInMessage: 'Riconnessione alla macchina remota…',
      signInToRemoteGateway: 'Accedi alla macchina remota',
    },
  },
  notifications: {
    errors: {
      gatewayAuthFailed: 'Questo Hermes non accetta più il tuo accesso salvato. Apri Macchine ed effettua di nuovo l’accesso (o incolla un nuovo token di accesso) e riprova.',
    },
    actions: {
      openGateways: 'Apri Macchine',
    },
    voice: {
      liveDelegationFailed: 'Impossibile passare la richiesta all’agente',
      couldNotStartSession: 'Impossibile avviare la chat vocale',
      liveEnded: 'Chat vocale live terminata',
      liveEndedConnectionLost: 'La chat vocale live ha perso la connessione.',
      liveEndedClosed: 'Il servizio ha chiuso la chat vocale live.',
    },
    native: {
      inputBody: 'L’agente è in attesa della tua risposta.',
      turnDoneTitle: 'L’agente ha terminato',
    },
  },
  promptNotices: {
    sessionCommands: {
      busy: (command) => `chat occupata: l’agente sta ancora rispondendo. Ferma prima la risposta corrente (pulsante Stop, o Ctrl+C in un terminale), poi esegui /${command}.`,
      busyCompressing: (command) => `chat occupata: è in corso un /compress; esegui /${command} al termine.`,
      titleSet: (title, queued) => `Titolo della chat impostato: ${title} (in coda mentre la chat si avvia)`,
      titleCleared: 'Titolo della chat cancellato.',
    },
    desktopCommands: {
      configFooter: 'Cambia le impostazioni in Impostazioni, oppure modifica config.yaml con `hermes config edit` sulla macchina che esegue Hermes.',
      historyHermes: 'Agente',
      saveLegacyRefused: 'Non salvato: Hermes su questa macchina non può esportare una copia oscurata, con nome o non JSON. Aggiorna Hermes, oppure esegui /save senza opzioni per scrivere il JSON grezzo su quella macchina.',
      savedOnHost: (path) => `Salvato sulla macchina che esegue Hermes: ${path}`,
      exportRemote: '/export prepara un agente dalla macchina che esegue Hermes, che non è questo computer. Esegui `hermes profile export` su quella macchina.',
      importRemote: '/import installa un agente sulla macchina che esegue Hermes, che non è questo computer. Esegui `hermes profile import <archivio>` su quella macchina.',
      checkpointsDisabled: 'I punti di controllo non sono attivati per questa chat (imposta checkpoints.enabled in config.yaml).',
      backupUsage: 'uso: /backup export [agente] | /backup import; /backup snapshot si esegue nel terminale',
    },
  },
  sendDiagnostics: {
    privacyNotice: 'Questo carica un pacchetto di debug in un’archiviazione interna di Nous (non su un sito pubblico). Include informazioni di sistema (SO, versioni, provider e quali chiavi API sono configurate, mai le chiavi stesse) e i log completi dell’agente, del servizio Hermes e dell’app desktop (fino a 512 KB ciascuno), che probabilmente contengono contenuti di conversazioni, output di strumenti e percorsi di file. I segreti vengono oscurati prima del caricamento. Solo il personale di Nous e i moderatori autorizzati di Discord possono vedere il pacchetto, che viene eliminato automaticamente dopo 14 giorni.',
  },
  keybinds: {
    categories: {
      profiles: 'Agenti',
      session: 'Chat',
    },
    actions: {
      'nav.profiles': 'Apri agenti',
      'nav.cron': 'Apri routine',
      'view.toggleProfileRail': 'Mostra o nascondi la barra degli agenti',
      'profile.default': 'Passa all’agente predefinito',
      'profile.switch.1': 'Passa all’agente 1',
      'profile.switch.2': 'Passa all’agente 2',
      'profile.switch.3': 'Passa all’agente 3',
      'profile.switch.4': 'Passa all’agente 4',
      'profile.switch.5': 'Passa all’agente 5',
      'profile.switch.6': 'Passa all’agente 6',
      'profile.switch.7': 'Passa all’agente 7',
      'profile.switch.8': 'Passa all’agente 8',
      'profile.switch.9': 'Passa all’agente 9',
      'profile.switch.10': 'Passa all’agente 10',
      'profile.switch.11': 'Passa all’agente 11',
      'profile.switch.12': 'Passa all’agente 12',
      'profile.switch.13': 'Passa all’agente 13',
      'profile.switch.14': 'Passa all’agente 14',
      'profile.switch.15': 'Passa all’agente 15',
      'profile.switch.16': 'Passa all’agente 16',
      'profile.switch.17': 'Passa all’agente 17',
      'profile.switch.18': 'Passa all’agente 18',
      'profile.next': 'Agente successivo',
      'profile.prev': 'Agente precedente',
      'profile.toggleAll': 'Mostra/Nascondi la vista di tutti gli agenti',
      'profile.create': 'Crea agente',
      'agents.new': 'Nuovo agente (pagina Agenti)',
      'nav.artifacts': 'Apri libreria',
      'session.new': 'Nuova chat',
      'session.newTab': 'Nuova scheda di chat',
      'session.next': 'Chat successiva',
      'session.prev': 'Chat precedente',
      'session.slot.1': 'Vai alla chat recente 1',
      'session.slot.2': 'Vai alla chat recente 2',
      'session.slot.3': 'Vai alla chat recente 3',
      'session.slot.4': 'Vai alla chat recente 4',
      'session.slot.5': 'Vai alla chat recente 5',
      'session.slot.6': 'Vai alla chat recente 6',
      'session.slot.7': 'Vai alla chat recente 7',
      'session.slot.8': 'Vai alla chat recente 8',
      'session.slot.9': 'Vai alla chat recente 9',
      'session.focusSearch': 'Cerca chat',
      'session.togglePin': 'Fissa / sfissa la chat corrente',
      'session.archive': 'Archivia la chat corrente',
      'view.toggleSidebar': 'Mostra/Nascondi barra laterale delle chat',
      'view.cycleSidebarGrouping': 'Cambia il raggruppamento delle chat',
    },
  },
  settings: {
    subpages: {
      gatewayConnection: 'Macchina principale',
    },
    nav: {
      gateway: 'Macchine',
      sessions: 'Chat',
    },
    plugins: {
      installModal: {
        profileLabel: 'Installa per l’agente',
        desktopTargetFromPackage: 'Viene caricato in questa app dal pacchetto qui sopra; è uguale per tutti gli agenti',
      },
    },
    backup: {
      pitchPoints: [
        'Sempre attivo: i tuoi agenti continuano a lavorare, rispondere ed eseguire le routine anche quando questo computer è in sospensione o spento.',
        'Senza interruzioni nell’app mobile: chatta con gli stessi agenti, cronologia compresa, dal telefono.',
        'Gli stessi agenti ovunque: desktop, web e mobile parlano con un unico posto.',
        'Il tuo computer resta com’è: gli agenti vengono copiati, non spostati.'
      ],
      botNote: (agent) =>
        `I bot di messaggistica (Telegram, Discord…) arrivano disattivati su ${agent} e le routine arrivano in pausa, così questo computer continua a rispondere. Gli accessi restano qui: lì andrà rifatto l’accesso.`,
      backupHelp: 'Un solo file con tutto: agenti, impostazioni, memoria, skill, routine, cronologia delle chat e chiavi. Conservalo al sicuro.',
      routinesPaused: (count, agent) =>
        `${count} ${count === 1 ? 'routine è arrivata in pausa' : 'routine sono arrivate in pausa'} su ${agent}, quindi ciascuna viene ancora eseguita solo qui. Quando vuoi, spostale dalla pagina Routine: mettile in pausa qui e riprendile lì.`,
    },
    vault: {
      otpHint: 'La “chiave di configurazione” che il sito mostra all’attivazione della 2FA. Se la salvi, l’agente genera i codici da solo.',
    },
    notifications: {
      kinds: {
        input: {
          description: 'L’agente ha fatto una domanda o ha bisogno di una password o di un segreto.',
        },
        inbox: {
          label: 'Risultati delle routine',
          description: 'Una routine è terminata e il suo risultato è nella posta in arrivo.',
        },
      },
    },
    searchPlaceholder: {
      gateway: 'Connessione della macchina...',
      sessions: 'Cerca chat archiviate...',
    },
    appearance: {
      reactionsDesc: 'Reazioni emoji in stile iMessage: reagisci ai messaggi, e l’agente può reagire ai tuoi.',
      tipsDesc: 'Suggerimenti occasionali dell’app e del tuo agente. Ogni consiglio appare una volta sola. Si disattiva automaticamente dopo i tuoi primi 30 giorni; puoi riattivarlo.',
      toursDesc: 'Lascia che l’agente evidenzi ogni passaggio mentre ti guida nell’app. Si disattiva automaticamente dopo i tuoi primi 30 giorni; puoi riattivarlo.',
      themeProfileNote: (profile) => `Salvato per l’agente ${profile}; ogni agente conserva il proprio tema.`,
      pet: {
        intro: 'Adotta una mascotte animata di petdex che fluttua sopra l’app e reagisce a ciò che fa l’agente: corre mentre vengono eseguiti gli strumenti, festeggia i successi e si rattrista per gli errori.',
      },
      sessionDensityTitle: 'Densità dell’elenco delle chat',
      sessionDensityDesc: 'Scegli quanto contesto appare sotto i titoli delle chat nella barra laterale.',
    },
    uninstallSection: {
      options: {
        full: {
          description: 'Rimuove l’app, l’agente e tutti i dati utente: configurazione, chat, routine, segreti e log.',
        },
      },
    },
    memoryLayers: {
      noProviderDesc: 'L’agente usa solo il livello integrato sotto. Scegli un provider esterno sotto Impostazioni › Memoria e contesto per aggiungerne uno.',
      builtinDesc: 'MEMORY.md e USER.md sono la memoria dell’agente, separata da qualsiasi provider esterno. Entrambi si caricano nelle chat per impostazione predefinita; i toggle memoria e profilo utente in Impostazioni › Memoria e contesto disattivano ciascuno. Un provider si aggiunge a questo livello; non lo sostituisce.',
      selectedDesc: (current) => `Non ancora attivo: le chat continuano a usare ${current} finché questa scelta non viene salvata.`,
      providerDesc: (name) => `${name} aggiunge il proprio richiamo a ogni chat, sopra il livello integrato.`,
    },
    about: {
      channel: {
        heldBody: (v: string) =>
          `Questa build è più recente della release ${v}. Le tue chat usano già un runtime di Hermes che ${v} non può aprire, quindi Hermes resta su questa build finché non esce una release più recente.`,
        backendTitle: 'Canale di aggiornamento della macchina',
      },
    },
    connections: {
      title: 'Macchine registrate',
      intro: 'Gestisci questo dispositivo e ogni macchina di Hermes raggiungibile tramite connessioni remote, SSH o Cloud.',
      stagedNote: 'Ogni macchina resta connessa. Agenti, chat, messaggistica e routine restano sulla loro macchina, e Chat può mostrarle tutte insieme.',
      launchModeTitle: 'All’avvio, torna a Chat sull’ultima macchina usata',
      launchModeDesc: 'Se disattivato, Chat si apre sulla macchina principale.',
      searchPlaceholder: 'Cerca macchine…',
      noSearchResults: 'Nessuna macchina corrisponde alla tua ricerca.',
      kindRemote: 'Macchina remota',
      kindRemoteDesc: 'Una macchina di Hermes raggiungibile via HTTP(S): LAN, Tailscale o internet.',
      urlTitle: 'URL della macchina',
      headersTitle: 'Intestazioni aggiuntive della connessione',
      headersDesc: 'Vengono inviate con ogni richiesta HTTP e WebSocket a questa macchina, per proxy di accesso come Cloudflare Access (CF-Access-Client-Id / CF-Access-Client-Secret). I valori vengono salvati cifrati. Le intestazioni gestite da Hermes (Authorization, Cookie, Host…) vengono ignorate.',
      duplicateUrl: (label) => `Esiste già una connessione all’URL di questa macchina (“${label}”).`,
      addConnection: 'Aggiungi macchina',
    },
    managedUpdates: {
      intro: 'Aggiorna in modo transazionale le installazioni SSH gestite dall’app: le chat in esecuzione terminano, la copia remota viene aggiornata e ogni agente viene ripristinato con una ricevuta correlata.',
      progress: 'Fine delle chat in esecuzione, aggiornamento dell’installazione remota e ripristino degli agenti…',
      scopesRestored: (profiles) => `Agenti ripristinati: ${profiles}`,
      scopeNotRestored: (profile, error) => `Agente “${profile}” non ripristinato: ${error}`,
    },
    gateway: {
      loading: 'Caricamento delle impostazioni della macchina...',
      unavailableTitle: 'Impostazioni della macchina non disponibili',
      webappHostDesc: 'La Webapp viene sempre eseguita sulla macchina che la serve. Le connessioni salvate qui sotto sono l’elenco di questa macchina, condiviso con l’app desktop di Hermes; le altre macchine si raggiungono tramite questa.',
      webappOauthPaste: {
        description: 'Se la scheda di accesso si è chiusa su un indirizzo che non si caricava (questo browser non è sulla macchina che esegue Hermes), incolla qui quell’indirizzo.',
      },
      webAccess: {
        pendingOn: 'Salvato. Hermes serve la web app al prossimo riavvio.',
        pendingOff: 'Disattivato, ma Hermes continua a servire la web app finché non si riavvia.',
        unavailableDetail: (reason) => `Hermes non ha potuto servire la web app: ${reason}`,
        restartBusy: 'Salvato. Una chat è in esecuzione, quindi Hermes non si è riavviato. Scegli Riavvia Hermes quando termina.',
        restartFailed: 'Salvato, ma Hermes non si è potuto riavviare. Scegli Riavvia Hermes per riprovare.',
        restartFailedBecause: (reason) => `Hermes non si è potuto riavviare: ${reason}`,
        startTimedOut: 'Hermes non ha servito la web app entro 90 secondi.',
        stopTimedOut: 'Hermes non ha smesso di servire la web app entro 90 secondi.',
        startStages: {
          restarting: 'Riavvio di Hermes per servire la web app.',
        },
        restartGateway: 'Riavvia Hermes',
        multiAccount: (providers) =>
          `L’accesso tramite ${providers} può far entrare più di un account. Chiunque acceda agisce come te, con le stesse chat, la stessa memoria, gli stessi agenti e lo stesso terminale. Dai a ogni persona un proprio agente o una propria installazione di Hermes.`,
      },
      title: 'Connessione della macchina',
      intro: 'Locale per impostazione predefinita. Usa remoto quando questa app deve eseguire Hermes altrove. Connetti una macchina per scoprire i suoi agenti.',
      localTitle: 'Macchina locale',
      localDesc: 'Hermes in esecuzione su questo computer.',
      cloudDesc: 'Ospitato per te. Niente da installare.',
      remoteDesc: 'Hermes su un server che gestisci tu.',
      sshDesc: 'Connettiti a una macchina tramite SSH.',
      remoteTitle: 'Macchina remota',
      remoteAuthHint: 'Le macchine ospitate usano OAuth oppure nome utente e password; quelle self-hosted possono usare un token di sessione.',
      probing: 'Verifica di come si autentica questa macchina…',
      authSignedInPassword: 'Questa macchina usa nome utente e password. Accesso già effettuato; la sessione si aggiorna automaticamente.',
      authSignedInOauth: 'Questa macchina usa OAuth. Accesso già effettuato; la sessione si aggiorna automaticamente.',
      authNeedsPassword: 'Questa macchina usa nome utente e password. Accedi per autorizzare questa app desktop.',
      authNeedsOauth: (provider) => `Questa macchina usa OAuth. Accedi con ${provider} per autorizzare questa app desktop.`,
      plainTextConfirmTitle: 'Salvare il token della connessione in chiaro?',
      keychainEncryptionDesc: 'Disattivato per impostazione predefinita. Se attivato, i token della connessione e le credenziali di accesso vengono cifrati con il keychain di sistema (Accesso Portachiavi, GNOME Keyring o DPAPI di Windows); il sistema potrebbe chiedere un permesso o una password. Se disattivato, vengono salvati come file normali che solo il tuo account utente può leggere.',
      diagnosticsDesc: 'Mostra desktop.log nel tuo gestore di file; utile quando Hermes non si avvia.',
      incompleteTitle: 'Configurazione della macchina remota incompleta',
      restartingTitle: 'Riavvio della connessione della macchina',
      savedTitle: 'Impostazioni della macchina salvate',
      reachableTitle: 'Macchina remota raggiungibile',
      signedOutMessage: 'La sessione della macchina remota è stata eliminata.',
      failedLoad: 'Impossibile caricare le impostazioni della macchina',
      testFailed: 'Test della macchina remota non riuscito',
      applyFailed: 'Impossibile applicare le impostazioni della macchina',
      saveFailed: 'Impossibile salvare le impostazioni della macchina',
      webappHostTitle: 'Macchina Hermes',
    },
    profileScope: {
      editsProfile: (profile) => `Le modifiche di questa pagina si applicano all’agente “${profile}”.`,
    },
    model: {
      tasks: {
        profile_describer: {
          label: 'Descrittore degli agenti',
          hint: 'Descrizioni automatiche degli agenti',
        },
        title_generation: {
          hint: 'Titoli delle chat',
        },
      },
      subagents: {
        routing: {
          modes: {
            profile_routes: {
              label: 'Route di agenti',
              description: 'I subagenti girano come uno dei tuoi agenti, con il suo modello, le sue skill e le sue chiavi.',
            },
          },
          pluginMissing: 'Le route di modelli e le route di agenti arrivano dal plugin Advanced Delegation.',
          pluginDisabled: 'Advanced Delegation è installato ma disattivato per questo agente.',
          blockedDisabled: 'I subagenti non si avvieranno finché Advanced Delegation non viene attivato per questo agente.',
          profileRoutesTitle: 'Agenti in cui i subagenti possono girare',
          profileRoutesHint: 'Ogni agente spuntato porta con sé il proprio modello, skill, istruzioni e chiavi.',
          profileEmpty: 'Ancora nessun altro agente. Creane uno dalla barra degli agenti.',
          profileMissing: (name) => `${name} (l’agente non esiste più)`,
          inactiveProfiles: (profile) => `Le route di agenti scelgono l’agente di ogni subagente. I subagenti che non scelgono un agente girano come “${profile}”.`,
          inactiveProfilesNoDefault: 'Le route di agenti scelgono l’agente di ogni subagente. I subagenti che non scelgono un agente usano il modello dell’agente principale.',
        },
      },
      appliesDesc: 'Si applica alle nuove chat. Usa il selettore del modello nel composer per cambiare la chat attiva.',
      mainAppliedMessage: (model) => `Le nuove chat useranno ${model}.`,
    },
    billing: {
      errors: {
        remoteSpendingReconnect: (who) => `${who} Riconnettiti da Impostazioni → Macchine per autorizzare di nuovo questo dispositivo.`,
        sessionRevoked: {
          message: 'La tua sessione è stata chiusa. Accedi di nuovo da Impostazioni → Macchine.',
        },
        transport: {
          message: 'La richiesta di fatturazione non è riuscita prima di raggiungere Hermes.',
        },
      },
    },
    toolsets: {
      browserRealProfile: {
        prompt: {
          body: 'Lascia che l’agente navighi con uno snapshot del tuo profilo del browser, così i siti si aprono con l’accesso già effettuato, sia per l’agente sia nel browser integrato.',
        },
        description: 'Copia gli accessi e i cookie del tuo browser in uno snapshot gestito con cui naviga l’agente, e li usa anche per il browser integrato. Il tuo profilo in uso non viene mai aperto direttamente. Si applica alle nuove chat.',
        enabledMessage: 'Le nuove chat navigheranno con uno snapshot del tuo profilo del browser.',
        disabledMessage: 'Lo snapshot del profilo verrà eliminato; le nuove chat usano un browser pulito.',
      },
      modelSelectedMessage: (model) => `${model} si applica alle nuove chat.`,
      terminalBackend: {
        selectedMessage: (backend) => `I comandi del terminale ora vengono eseguiti tramite ${backend}. Si applica alle nuove chat.`,
        needsSetupConfirmDescription: (detail) => `${detail} Le chat avviate dopo questa modifica non avranno strumenti di terminale né di file finché la configurazione non sarà terminata.`,
        needsSetupConfirmDescriptionGeneric: 'Questo backend non è ancora configurato. Le chat avviate dopo questa modifica non avranno strumenti di terminale né di file finché la configurazione non sarà terminata.',
        switchedToLocal: 'I comandi del terminale ora vengono eseguiti localmente. Si applica alle nuove chat.',
      },
    },
    fieldDescriptions: {
      'display.personality': 'Stile predefinito dell’assistente per le chat nuove.',
      'memory.memoryEnabled': 'Salva memorie durature che possono aiutare nelle chat future.',
    },
    sessions: {
      loading: 'Caricamento chat archiviate…',
      archivedTitle: 'Chat archiviate',
      defaultDirDesc: 'Le nuove chat iniziano in questa cartella a meno che tu ne scelga un’altra. Lasciala non definita per usare la tua directory home.',
      failedLoad: 'Impossibile caricare le chat archiviate',
    },
    localModels: {
      sideloadAlreadyPresent: 'Già scaricato.',
    },
    providers: {
      openDefaultProfile: 'Apri gli account dell’agente predefinito',
      removeInherited: (provider, command) => `L’accesso a ${provider} arriva dall’agente predefinito: disconnettilo da lì. \`${command}\` dà a questo agente un accesso proprio.`
    },
  },
  skills: {
    plugins: {
      agentBlurb: 'Ampliano l’agente selezionato: strumenti, hook, provider. Si applicano dopo il riavvio di Hermes.',
      halfDesktopHint: 'questa app, uguale per tutti gli agenti',
      halfAgentIn: (profile) => `Agente: ${profile}`,
      defaultProfile: 'Agente predefinito',
      installAgentHereNoOrigin: 'La metà dell’agente non è installata per questo agente e questo pacchetto è stato copiato a mano (senza voce di catalogo né remote git), quindi non può essere installato da qui. Copia la sua cartella nella directory dell’agente o reinstallalo da Git.',
      empty: 'Nessun plugin installato per questo agente.',
      alreadyInstalled: (name) => `${name} è già installato per questo agente.`,
      updated: (name) => `${name} è stato aggiornato al commit fissato attuale del catalogo. Riavvia Hermes per applicarlo.`,
      autoUpdateTip: (hours) => `Applica automaticamente gli aggiornamenti dei plugin quando Hermes controlla (ogni ${hours} h). Il codice aggiornato si carica nelle nuove chat.`,
      uninstallConfirmBody: (name, profile) => `Questa operazione rimuove i file del plugin dall’agente ${profile}. Eventuali metà desktop incluse vengono rimosse con esso. Puoi reinstallarlo dal catalogo o da Git quando vuoi.`,
      uninstalled: (name) => `${name} disinstallato. Riavvia Hermes per rimuoverlo.`,
      settingsForm: {
        secretStoredAs: (env) => `Viene salvato nel .env dell’agente come ${env}, mai in config.yaml; lascialo vuoto per conservare il valore attuale.`,
      },
    },
    remotePluginHint: 'Apri questo agente sulla sua macchina per gestirne i plugin. L’installazione dei plugin usa la macchina collegata.',
    openAgentSettings: 'Impostazioni dell’agente',
    appliesToNewSessions: (name) => `${name} si applica alle nuove chat.`,
    bulkUpdated: (count) => `Aggiornati ${count} elementi per le nuove chat.`,
    changesApplyNewSessions: 'Le modifiche si applicano alle nuove chat.',
    openToolLibrary: 'Esplora il catalogo degli strumenti',
  },
  starmap: {
    emptyDesc: 'Man mano che il tuo agente crea skills e memorie per il tuo lavoro, appariranno qui.',
  },
  gatewayGroupOpen: {
    lookupFailed: 'Impossibile cercare questo gruppo sulla macchina. Riprova.',
  },
  commandCenter: {
    sectionEntries: {
      system: {
        detail: 'Stato della macchina, log, riavvio/aggiornamento',
      },
      sessions: {
        title: 'Pannello delle chat',
        detail: 'Cerca, fissa e gestisci le chat',
      },
    },
    gatewayRunning: 'Messaggistica in esecuzione',
    gatewayStopped: 'Messaggistica arrestata',
    restartGateway: 'Riavvia Hermes',
    gatewayRestartFailed: 'Impossibile riavviare Hermes.',
    sharedGatewayRestartTitle: 'Riavviare Hermes per tutti gli agenti?',
    sharedGatewayRestartDescription: (bots) => `Tutti gli agenti di questo dispositivo si riconnettono: ${bots}`,
    sharedGatewayRestarted: (count) => `Hermes riavviato (${count} agenti)`,
    searchPlaceholder: 'Cerca chat, viste e azioni',
    goToSession: 'Vai alla chat',
    newSessionInProject: (project) => `Nuova chat in ${project}`,
    sections: {
      sessions: 'Chat',
    },
    nav: {
      newChat: {
        title: 'Nuova chat',
        detail: 'Avvia una nuova chat',
      },
      artifacts: {
        title: 'Libreria',
      },
    },
    providerSessions: 'Chat',
    pinSession: 'Fissa chat',
    unpinSession: 'Sfissa chat',
    exportSession: 'Esporta chat',
    deleteSession: 'Elimina chat',
    noSessions: 'Ancora nessuna chat.',
    hermesActiveSessions: (version, count) => `Hermes ${version} · Chat attive ${count}`,
    statSessions: 'Chat',
    maintenance: {
      backupDesc: 'Comprimi configurazione, memorie, skills e chat in un file ZIP',
      resetUser: 'Ripristina profilo utente',
    },
  },
  messaging: {
    states: {
      gateway_stopped: 'Messaggistica arrestata',
    },
    hintPendingRestart: 'Riavvia Hermes dalla barra di stato per applicare questa modifica.',
    sharedListenerUrl: 'Disponibile su',
    hintGatewayStopped: 'Avvia Hermes dalla barra di stato per connetterti.',
    gatewayStopped: 'Messaggistica arrestata',
    restartToApply: 'Riavvia Hermes perché questa modifica abbia effetto.',
    restartToReconnect: 'Riavvia Hermes per riconnetterti con le nuove credenziali.',
    appliedLive: 'Applicato senza riavviare Hermes.',
    connectingLive: 'Connessione con le nuove credenziali in corso.',
    restartNeeded: 'Salvato. Riavvia Hermes per applicare le impostazioni di messaggistica.',
    relayLink: {
      managedNote: (platform) => `Team Gateway trasporta la messaggistica su questo deployment, quindi Hermes spegne la connessione diretta a ${platform} a ogni avvio. Per usarla insieme al relay, imposta GATEWAY_RELAY_ALLOW_DIRECT_PLATFORMS=true nell’ambiente del servizio Hermes (una connessione diretta impedisce all’istanza di scalare a zero e può consegnare i messaggi due volte).`,
    },
    telegramQr: {
      savedRestarting: 'Telegram salvato; riavvio di Hermes…',
      savedRestartFailed: (detail) => `Telegram salvato; riavvio di Hermes non riuscito${detail}`,
    },
    fieldCopy: {
      DISCORD_HOME_CHANNEL: {
        help: 'Canale in cui il bot invia messaggi proattivi (risultati delle routine, promemoria).',
      },
      QQBOT_HOME_CHANNEL: {
        help: 'Canale o gruppo predefinito per i risultati delle routine.',
      },
    },
    catalog: {
      pluginNeedsPackage: (module) => `A questo plugin serve il pacchetto Python ${module}, che non è installato. Aggiorna o reinstalla il plugin, poi riavvia Hermes.`,
      pluginNotLoaded: 'Impossibile caricare questo plugin. La causa è nei log di Hermes.'
    },
  },
  webhooks: {
    disabledBody: 'I webhook funzionano indipendentemente dai canali di chat. Attivali qui per accettare eventi HTTP in arrivo; i canali di chat sono necessari solo quando un abbonamento consegna contenuto a Telegram, Discord, Slack o un altro canale.',
    restarting: 'Riavvio di Hermes…',
    restartNeeded: 'I webhook sono attivati. Riavvia Hermes per iniziare a ricevere gli eventi.',
    restartGateway: 'Riavvia Hermes',
    restartFailed: (detail) => `Riavvio di Hermes non riuscito${detail}`,
    enabledRestarting: 'Webhook attivati; riavvio di Hermes…',
  },
  profiles: {
    close: 'Chiudi agenti',
    title: 'Agenti',
    count: (count) => `${count} agenti`,
    search: 'Cerca agenti…',
    loading: 'Caricamento agenti…',
    newProfile: 'Nuovo agente',
    importProfile: 'Importa agente…',
    exportProfile: 'Esporta agente…',
    imported: 'Agente importato',
    exported: 'Agente esportato',
    failedImport: 'Impossibile importare l’agente',
    failedExport: 'Impossibile esportare l’agente',
    exportNeedsHost: (name) => `Il browser non può salvare un archivio dell’agente. Sulla macchina che esegue Hermes, esegui: hermes profile export ${name}`,
    allProfiles: 'Tutti gli agenti',
    showAllProfiles: 'Mostra tutti gli agenti',
    manageProfiles: 'Gestisci agenti…',
    connectGateway: 'Gestisci macchine…',
    fleet: {
      allOnGateway: 'Tutti gli agenti di questa macchina',
      gateway: (gateway) => `Agenti su ${gateway}`,
      localDevice: 'Questo dispositivo (backend locale: installa Hermes se manca; altrimenti apri una nuova chat)',
      installDeviceDesc: 'Installerà Hermes in locale e poi aprirà una nuova chat su questo computer. Nulla viene installato finché non confermi.',
    },
    remoteOverride: {
      description: 'Le chat di questo agente verranno eseguite sull’Hermes remoto che indichi, invece che su questo computer.',
      collisionWarning: (label) => `Esiste già una macchina chiamata “${label}” in Impostazioni. Questa connessione dell’agente è indipendente e non la modificherà.`,
      confirmTitle: 'Connettere questo agente a una macchina remota?',
      savedTitle: 'Agente connesso',
      menuItem: 'Connetti a una macchina remota…',
      title: (profile) => `Connetti ${profile} a una macchina remota`,
      confirmNote: (profile, host) => `Le nuove chat di ${profile} verranno eseguite su ${host}. Quel computer eseguirà comandi e leggerà file lì, non su questo. Connettiti solo a una macchina affidabile.`,
      authFailedTitle: 'La macchina remota ha rifiutato il token salvato',
    },
    defaultProfile: 'Agente predefinito',
    defaultDescription: 'Usato all’apertura di Hermes e per le nuove chat. Le chat esistenti restano nei loro agenti.',
    failedSetDefault: 'Impossibile impostare l’agente predefinito',
    noProfiles: 'Non ci sono ancora agenti.',
    selectPrompt: 'Seleziona un agente per vederne i dettagli.',
    refresh: 'Aggiorna agenti',
    refreshing: 'Aggiornamento agenti',
    soulDesc: 'Istruzioni che guidano il comportamento di questo agente.',
    soulMissing: 'Non esiste ancora un file SOUL.md per questo agente. Aggiungi istruzioni qui sotto e salva per crearne uno. I preset di personalità in config.yaml sono gestiti separatamente.',
    soulPlaceholder: (mode) => `Istruzioni per questo agente.
Lascia vuoto per conservare il ${mode} predefinito.`,
    deleteTitle: 'Eliminare l’agente?',
    createDesc: 'Ogni agente ha le proprie istruzioni, impostazioni, skill e chat.',
    cloneFromDesc: 'Copia la configurazione, le skill e SOUL.md dell’agente di origine selezionato.',
    cloneFromDefaultDesc: 'Copia configurazione, skill e SOUL.md dal tuo agente predefinito.',
    createAction: 'Crea agente',
    renameTitle: 'Rinomina agente',
    renameDescPrefix: 'Rinominare aggiorna la directory dell’agente ed eventuali script wrapper in ',
    displayNameDesc: 'Definisci un nome visibile mostrato in tutta l’app. L’ID interno resta "default".',
    created: 'Agente creato',
    renamed: 'Agente rinominato',
    deleted: 'Agente eliminato',
    failedLoad: 'Impossibile caricare gli agenti',
    failedDelete: 'Impossibile eliminare l’agente',
    failedCreate: 'Impossibile creare l’agente',
    failedRename: 'Impossibile rinominare l’agente',
    status: {
      unread: (count) => `${count} chat non lette`,
      needsInput: (count) => `${count} chat attendono la tua risposta`,
      working: (count) => `${count} chat in esecuzione`,
    },
  },
  cron: {
    close: 'Chiudi routine',
    title: 'Routine',
    count: (count) => `${count} routine`,
    search: 'Cerca routine…',
    loading: 'Caricamento routine…',
    editJob: 'Modifica routine',
    newCron: 'Nuova routine',
    emptyDescNew: 'Esegui un prompt automaticamente negli orari che scegli e consegna i risultati alla destinazione che preferisci.',
    emptyTitleNew: 'Ancora nessuna routine',
    actionsTitle: 'Azioni routine',
    resume: 'Riprendi routine',
    pause: 'Metti in pausa routine',
    edit: 'Modifica routine',
    deleteTitle: 'Eliminare routine?',
    deleteDescSuffix: ' in modo permanente. Nessun’altra esecuzione verrà avviata.',
    resumed: 'Routine ripresa',
    paused: 'Routine in pausa',
    triggered: 'Routine eseguita',
    deleted: 'Routine eliminata',
    created: 'Routine creata',
    updated: 'Routine aggiornata',
    failedLoad: 'Impossibile caricare le routine',
    failedUpdate: 'Impossibile aggiornare la routine',
    failedTrigger: 'Impossibile eseguire la routine',
    failedDelete: 'Impossibile eliminare la routine',
    failedSave: 'Impossibile salvare la routine',
    editTitle: 'Modifica routine',
    createTitle: 'Nuova routine',
    createDesc: 'Pianifica un prompt da eseguire automaticamente. Usa la sintassi cron o una frase naturale come "every 15 minutes".',
    scriptOnlyEditHint: 'Questa routine esegue uno script, non un prompt IA. ID della routine:',
    createAction: 'Crea routine',
    tabs: {
      jobs: 'Routine',
    },
    blueprints: {
      dialogDesc: 'Completa i dettagli e imposta quando eseguirla.',
      scheduled: 'Routine creata da un modello',
    },
  },
  sidebar: {
    filter: {
      profile: 'Agente',
    },
    gatewayGroups: {
      grouping: 'Macchina e agente',
      aliasHint: 'Solo il nome visibile; i nomi della macchina e dell’agente non cambiano.',
    },
    profileRail: 'Barra degli agenti',
    nav: {
      cron: 'Routine',
      'new-session': 'Nuova chat',
      artifacts: 'Libreria',
    },
    cronJobs: 'Routine',
    storageCorrupt: {
      action: 'Esci da Hermes in questo agente e poi esamina il file senza modificarlo, oppure ripristina uno snapshot:',
      title: 'Il database delle chat è danneggiato',
      body: (profiles) => `Hermes non riesce a leggere tutta la cronologia delle chat di ${profiles}. Le chat mancanti in questo elenco non sono state eliminate; il file in cui sono salvate è danneggiato.`,
    },
    projects: {
      createdInPreviousContext: 'Il progetto è stato creato nella connessione o nell’agente precedente. Torna lì; IDEA.md non è stato scritto.',
      showAllSessions: 'Mostra tutte le chat',
      moveFailed: 'Impossibile spostare la chat',
      toggle: (label, open) => `Mostra le chat di ${label}`,
      showAllCount: (count) => `Mostra tutte le ${count} chat`,
    },
    row: {
      ownedByProfile: (profile) => `Agente: ${profile}`,
      copyIdFailed: 'Impossibile copiare l’ID della chat',
      sessionActions: 'Azioni chat',
      sessionRunning: 'Chat in esecuzione',
      renameTitle: 'Rinomina chat',
      untitledPlaceholder: 'Chat senza titolo',
      deleteTitle: 'Eliminare la chat?',
      deleted: 'Chat eliminata',
      pinFailed: 'Impossibile fissare la chat',
      unpinFailed: 'Impossibile rimuovere la chat dalle fissate',
    },
    searchAria: 'Cerca chat',
    searchPlaceholder: 'Cerca chat…',
    noMatch: (query) => `Nessuna chat corrisponde a “${query}”.`,
    sessions: 'Chat',
    groupAriaGrouped: 'Mostra le chat come un’unica lista',
    groupAriaUngrouped: 'Raggruppa le chat per workspace',
    showSessions: 'Mostra chat',
    groupTitleGrouped: 'Annulla raggruppamento chat',
    projectEmpty: 'Ancora nessuna chat',
    projectLoadFailed: 'Impossibile caricare le chat',
    noSessions: 'Ancora nessuna chat',
    noFilterMatches: 'Nessuna chat corrisponde a questi filtri',
    newSessionIn: (label) => `Nuova chat in ${label}`,
    hidePinnedDetails: 'Nascondi agente e macchina',
    showPinnedDetails: 'Mostra agente e macchina',
  },
  composer: {
    voiceEngineChained: 'Voce in testo + voce dell’agente',
    voiceEngineLive: 'GPT-Live (full-duplex, delega all’agente)',
    commandDescs: {
      '/export': 'Esporta un agente (configurazione, skill, tema) in un file condivisibile',
      '/import': 'Importa un archivio dell’agente come nuovo agente',
      '/goal': 'Fissa un obiettivo permanente su cui l’agente lavora per diversi turni finché non lo completa',
      '/heartbeat': 'Configura un prompt ricorrente che torna su questa chat quando è inattiva',
      '/profile': 'Cambia l’agente attivo',
      '/platform': 'Metti in pausa, riprendi o elenca una connessione di messaggistica in errore',
      '/clear': 'avvia una nuova chat',
      '/resume': 'Riprendi una chat salvata',
      '/topic': 'Attiva o ispeziona le chat per argomento degli MD di Telegram',
      '/title': 'Rinomina la chat corrente',
      '/handoff': 'Passa questa chat a una piattaforma di messaggistica',
      '/bg': 'Esegui un prompt in una chat indipendente in background',
      '/loop': 'Esegui di nuovo un prompt a intervalli regolari in questa chat',
      '/status': 'Mostra lo stato della chat corrente',
      '/model': 'Cambia il modello di questa chat',
    },
    attachUrlDesc: 'L’agente scaricherà la pagina e la includerà come contesto per questo turno.',
    queueLostDiscardTip: 'Hermes si è riavviato a metà turno e non può completare questo. Scartalo perché possano girare i turni in coda dietro di lui.',
    newSessionPlaceholders: [
    'Cosa costruiamo?',
    'Dai un’attività all’agente',
    'Cosa hai in mente?',
    'Descrivi ciò di cui hai bisogno',
    'Cosa affrontiamo?',
    'Chiedi quello che vuoi',
    'Inizia con un obiettivo'
  ],
    queueDroppedBody: 'Questa voce è stata scartata in background perché la sua chat non è stata ripristinata dopo diversi tentativi. Il resto della coda non è stato influenzato.',
    browseAllSessions: 'Sfoglia tutte le chat…',
    portalPlaceholders: [
      agent => `Chiedi qualsiasi cosa a ${agent}`,
      agent => `Affida un compito a ${agent}`,
      agent => `Crea una routine con ${agent}`
    ],
    voiceEngineGeminiLive: 'Gemini Live (full-duplex, delega all’agente)',
    voiceEngineGrokLive: 'Grok Voice (full-duplex, delega all’agente)',
    voiceEngineElevenLabsLive: 'ElevenLabs Realtime (full-duplex, delega all’agente)',
    sessionControls: 'Controlli della chat',
  },
  statusStack: {
    coding: {
      agentShip: 'Chiedi all’agente di aprire una PR',
    },
    control: {
      waitSession: (target) => `In attesa della chat ${target}`,
      loopDeferredNotice: 'Un obiettivo attivo controlla la chat in questo momento.',
      continuationBusy: 'Obiettivo ripreso: la chat è occupata; ferma prima la risposta corrente (pulsante Stop o Esc) per continuare',
      controlUnavailable: (msg) => `Controlli della chat non disponibili: ${msg}`,
    },
  },
  install: {
    setupChoiceDesc: 'Collega questa app a una macchina che esegue già Hermes oppure installa Hermes localmente su questo computer.',
    setupChoiceDescLocal: 'Installa Hermes su questo computer, oppure connettiti a una macchina che esegue già Hermes.',
    remoteSetupDesc: 'Inserisci l’URL della tua macchina. Hermes Desktop rileverà se serve un token o l’accesso nel browser.',
    remoteUrlTitle: 'URL della macchina',
    remoteUrlDesc: 'Usa l’URL di base di Hermes sulla macchina e includi https:// se è remoto.',
    probing: 'Rilevamento dell’autenticazione della macchina…',
    authNeedsOauth: (provider) => `Accedi con ${provider} prima di testare questa macchina.`,
    enterUrlFirst: 'Inserisci prima l’URL di una macchina.',
    tokenDesc: 'Incolla il token di sessione dal file .env della macchina remota.',
    incompleteSignInTest: 'Accedi prima di testare questa macchina che usa OAuth.',
    incompleteTokenTest: 'Inserisci un token di sessione prima di testare questa macchina.',
    connectExistingDesc: 'Usa una macchina remota con un token di sessione o l’accesso nel browser. Non verrà avviata alcuna installazione locale.',
    remoteUrlPlaceholder: 'https://hermes.example.com',
  },
  onboarding: {
    headerTitle: 'Configuriamo il tuo agente',
  },
  shell: {
    gatewayMenu: {
      gateway: 'Macchina',
      reconnectGateway: 'Riconnetti la macchina',
      machineSettings: 'Macchine',
      restartTitle: 'Riavviare Hermes su questa macchina?',
      switchToMachine: 'Passa a questa macchina',
      restartBody: 'I turni in esecuzione su questa macchina si fermano. La macchina torna disponibile dopo pochi secondi e si riconnette da sola.',
    },
    approvalMode: {
      perProfile: 'Per agente',
      perProfileDescription: 'Le modalità di approvazione si impostano per agente. Apri un agente per cambiarne la modalità.',
    },
    statusbar: {
      gateway: 'Macchina',
      gatewayTitle: 'Macchina',
      cron: 'Routine',
      openCron: 'Apri routine',
      toggleSessionTimer: 'Timer della chat',
      cacheHitRateTitle: 'Tasso di hit della cache dei prompt in questa chat: i token in cache costano meno, quindi più è alto, più risparmi',
    },
  },
  rightSidebar: {
    terminalGatewayRemoved: 'Macchina rimossa',
    terminalGatewayRemovedBody: 'La macchina su cui girava questo terminale è stata rimossa, quindi non può riaprirsi. Chiudi questa scheda.',
    terminalGatewayNoShellBody: 'Questa macchina non ha accesso alla shell, quindi questo terminale non può riaprirsi. Chiudi questa scheda.',
    terminalGatewayTooOldBody: 'Lo Hermes di questa macchina è troppo vecchio per i terminali remoti. Aggiorna Hermes lì, poi apri un nuovo terminale.',
    terminalGatewayUnresolvedBody: 'Desktop non è riuscito a caricare le macchine salvate, quindi questo terminale non si può ancora aprire. Si apre appena vengono caricate.',
  },
  preview: {
    saveScopeChanged: 'Torna alla connessione e all’agente originali per salvare questa bozza.',
    web: {
      restarting: 'L’agente sta riavviando il server…',
      askRestart: 'Chiedi all’agente di riavviare il server',
      lookingRestart: (taskId) => `L’agente sta cercando un server di anteprima da riavviare (${taskId})`,
      restartingMessage: 'L’agente sta lavorando in background. Guarda la console dell’anteprima per vedere l’avanzamento.',
      blankPageBody: 'Scrivi un indirizzo qui sopra per navigare o chiedi all’agente di aprire una pagina.',
      finishedRestarting: (message) => `L’agente ha terminato di riavviare il server di anteprima: ${message}`,
      restartFailedMessage: 'L’agente non è riuscito a riavviare il server.',
      stillWorking: 'L’agente continua a lavorare, ma non è ancora arrivato nessun risultato del riavvio. È possibile che il comando del server sia ancora in primo piano.',
    },
  },
  interfaceMode: {
    hint: 'Cambia ciò che viene mostrato, non ciò che l’agente può fare.',
    simple: {
      description: 'Per parlare con il tuo agente. Barra laterale e chat; senza pannelli per terminale, file o diff.',
    },
  },
  assistant: {
    thread: {
      loadingResponse: 'L’agente sta caricando una risposta',
      errorLayers: {
        generic: 'L’agente non è riuscito a completare questa risposta',
        runtime: 'L’agente ha avuto un problema',
      },
      errorLayerBodies: {
        generic: 'Qualcosa è andato storto mentre l’agente rispondeva. Riprova o copia i dettagli se il problema persiste.',
      },
      errorCodes: {
        no_reply: {
          body: 'L’agente ha completato questo turno, ma nessuna risposta è arrivata in questa finestra. Riprova per inviarla di nuovo.',
        },
        loop_error: {
          title: 'L’agente non è riuscito a completare questo passaggio',
        },
        SESSION_OWNER_BUSY: {
          title: 'L’agente è occupato in questa chat',
        },
        cron_session_read_only: {
          title: 'Questa chat appartiene a una routine',
          body: 'Questa chat esegue solo la sua routine. Il tuo messaggio non è stato eseguito. Avvia una nuova chat per inviarlo.',
        },
        SESSION_OWNER_UNCONFIRMED: {
          body: 'Hermes non ha confermato il tuo messaggio in tempo. Se era in coda, viene eseguito quando il turno precedente termina o viene risolto. Controlla la chat prima di inviarlo di nuovo.',
        },
        launch_credentials_unavailable: {
          body: 'Questa chat è stata avviata con una chiave API che nel frattempo è cambiata o stata rimossa, quindi il tuo messaggio non è stato inviato. Una chat aperta non passa mai da sola a una chiave diversa. Avvia una nuova chat per usare la chiave attuale.',
        },
      },
      errorToastTitle: 'L’agente non è riuscito a completare la risposta',
      loadingSession: 'Caricamento chat',
      errorStartNewSession: 'Avvia una nuova chat',
    },
    approval: {
      access: {
        alwaysDescription: 'La cartella viene aggiunta alla sandbox di questo agente. Hermes non chiederà più conferma per questa cartella in nessuna chat.',
      },
      network: {
        alwaysDescription: 'Il sito viene aggiunto ai siti consentiti di questo agente. Hermes non chiederà più conferma per questo sito in nessuna chat.',
      },
      timedOutSystemLine: 'Tempo di approvazione scaduto: il comando non è stato eseguito. Chiedi all’agente di riprovare o aumenta il limite in Impostazioni → Sicurezza → Tempo di approvazione.',
      alwaysDescription: (pattern) => `Questo aggiunge il pattern “${pattern}” alla tua allowlist permanente (~/.hermes/config.yaml). L’agente non chiederà più conferma per comandi come questo, né in questa chat né in quelle future.`,
      allowSession: 'Consenti per questa chat',
      spoken: {
        allowedSession: (target) => `Consentito per questa chat: ${target}`
      },
    },
    themePicker: {
      basicDetail: 'Per chiacchierare con il tuo agente.',
    },
    catalogInstall: {
      targetProfile: (profile) => `Viene installato per il tuo agente ${profile}`,
    },
    tool: {
      titles: {
        cronjob: {
          done: 'Routine',
          pending: 'Preparare una routine',
          pendingAction: 'Preparando',
        },
        session_search_recall: {
          done: 'Ricerca nella cronologia delle chat completata',
          pending: 'Cercare nella cronologia delle chat',
        },
      },
      cronRow: {
              running: 'Impostazione di una routine',
              leftOutUnnamed: 'Esclusa una routine',
              done: { create: (name: string) => `Impostata «${name}»` },
              unnamed: {
                create: 'Impostata una routine',
                update: 'Aggiornata una routine',
                remove: 'Rimossa una routine',
                pause: 'Messa in pausa una routine',
                resume: 'Ripresa una routine'
              }
            },
    },
    mcpSetup: {
      reloadFailed: 'Server salvato, ma il ricaricamento degli strumenti MCP non è riuscito: verranno caricati nella prossima chat',
    },
  },
  prompts: {
    sudoInstallDesc: 'L’agente ha bisogno della tua password sudo per installare i pacchetti di Agent Screen (TigerVNC + Xfce) sulla sua macchina. Viene inviata solo a quella macchina.',
    secretDesc: 'L’agente ha bisogno di una credenziale per continuare.',
    vaultSaveDesc: (origin) => `L’agente è arrivato a una pagina di accesso su ${origin} e non ha un accesso per essa. Inseriscilo una volta qui; viene cifrato su questa macchina e compilato nella pagina senza che il modello veda mai la password.`,
    vaultCodeDesc: (site) => `${site} richiede un codice a uso singolo (SMS, email o app di autenticazione). Inseriscilo qui e l’agente lo scrive nella pagina; il modello non lo vede mai.`,
    vaultCodeFootnote: 'Consiglio: salva la chiave dell’autenticatore con questo accesso in Impostazioni → Password e accessi e l’agente inserirà i codici per te.',
    sudoDesc: 'Controlla il comando prima di inserire la tua password sudo. La tua password viene inviata all’agente che lo esegue e resta in memoria per questa chat.',
  },
  desktop: {
    profileStatus: (current) => `Agente: ${current}. Usa /profile <nome> o il selettore di "Nuova chat" per avviare una chat con un altro agente.`,
    unknownProfile: 'Agente sconosciuto',
    noProfileNamed: (target, available) => `Non c’è nessun agente chiamato "${target}". Disponibili: ${available}`,
    newChatsProfile: (name) => `Le nuove chat useranno l’agente ${name}.`,
    setProfileFailed: 'Impossibile impostare l’agente',
    resumeStrandedBody: 'Impossibile connettersi a questa chat e i tentativi automatici sono esauriti. Verifica che Hermes sia in esecuzione sulla macchina e riprova.',
    poolSlotTimeoutBody: 'Ci sono troppi agenti in esecuzione contemporaneamente per il limite di questo computer. Aumenta il limite in Impostazioni → Avanzato oppure attendi che uno termini e riprova.',
    sessionUnavailable: 'Chat non disponibile',
    createSessionFailed: 'Impossibile creare una nuova chat',
    yoloSystem: (active) => `YOLO attivato per questa chat`,
    resumeStrandedTitle: 'Impossibile caricare questa chat',
    sessionBusy: 'Chat occupata',
    cwdStagedMessage: 'Riavvia il backend desktop per applicare le modifiche di cwd a questa chat attiva.',
    sessionExported: 'Chat esportata',
    sessionExportFailed: 'Impossibile esportare la chat',
    sessionOpenFailed: 'Impossibile aprire questa chat',
    sessionReconnectFailed: 'Impossibile riconnettersi a questa chat',
  },
  tips: {
    items: {
      skills: {
        text: 'Le skill sono cartelle di istruzioni che l’agente carica quando il lavoro le richiede.',
      },
      messaging: {
        title: 'Il tuo agente lontano dal tuo desktop',
      },
      artifacts: {
        title: 'Tutto ciò che il tuo agente ha creato',
        text: 'Immagini, file e link di ogni chat, raccolti nella tua libreria.',
      },
      cron: {
        text: 'Le routine eseguono un prompt ogni ora, ogni notte o con un’espressione cron.',
      },
      profiles: {
        title: 'Gli agenti sono indipendenti',
        text: 'Ogni agente ha le proprie istruzioni, impostazioni, memoria e chat.',
      },
      'command-palette': {
        text: 'Chat, configurazione, skill e comandi rispondono alla palette.',
      },
    },
  },
  sessionImport: {
    action: 'Importa chat',
    search: 'Cerca nelle chat caricate',
    scanError: 'Impossibile trovare chat',
    emptyHelp: 'Qui compariranno le chat di Claude Code e Codex di questa macchina.',
    searchHelp: 'Prova con un altro titolo o un’altra cartella, oppure carica altre chat.',
    more: 'Carica altre chat',
    chooseHelp: 'Scegli una chat per leggere la sua cronologia prima di portarla in Hermes.',
  },
  titlebar: {
    searchTitle: 'Cerca chat, viste e azioni',
    unreadSessions: (count) => `${count} chat non lette`,
  },
  skillDeepLink: {
    installDescription: 'Questa skill sarà disponibile nelle nuove chat. Installa solo da fonti affidabili.',
  },
  artifacts: {
    search: 'Cerca nella libreria…',
    refresh: 'Aggiorna la libreria',
    refreshing: 'Aggiornamento della libreria',
    indexing: 'Indicizzazione degli output recenti delle chat',
    noArtifactsTitle: 'Ancora niente nella tua libreria',
    noArtifactsDesc: 'Le immagini generate e gli output di file appariranno qui quando le chat li producono.',
    failedLoad: 'Impossibile caricare la libreria',
    colSession: 'Chat',
  },
  artifactPreview: {
    missingTitle: 'Elemento non disponibile',
    missingBody: 'Questo elemento non è più nella libreria.',
  },
  updates: {
    applyStatus: {
      noReturn: 'Il backend non è tornato disponibile. L’aggiornamento potrebbe non essere stato completato; controlla la macchina su cui gira Hermes.',
    },
  },
  freeTier: {
    busyBody: (wait) => `Hermes non è riuscito a completare l’accesso perché il servizio di Nous è occupato. Riprova tra ${wait}. Nel frattempo, la tua chat resta qui.`,
    unreachableBody: 'Hermes non è riuscito a raggiungere il servizio di Nous per completare l’accesso. Controlla la tua connessione a internet e riprova. La tua chat resta qui.',
    setupFailed: {
      locked: 'Questa chat non può continuare senza effettuare l’accesso. Accedi o crea un account gratuito di Nous per proseguire.',
    },
  },
  zones: {
    closeRunningBody: 'Questa chat sta ancora lavorando o attende la tua risposta. Chiudere la scheda la nasconde; la chat conserva i progressi e può essere riaperta dalla barra laterale.',
    newSessionTab: 'Nuova scheda di chat',
  },
  gatewayAutostart: {
    changeLater: 'Puoi cambiarlo quando vuoi in Impostazioni → Sistema → Avvio.'
  },
}
