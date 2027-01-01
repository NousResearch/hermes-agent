import type { TranslationOverrides } from './define-locale'
import { itClarify } from './it_clarify'
import { itDesktopHalf } from './it_desktop_half'
import { itThemePicker } from './it_theme_picker'

export const itAssistant = {
  skills: {
    inventoryScopeHint:
      'Le installazioni valgono per l’agente e la macchina selezionati. Attivazione e override degli strumenti per agente stanno nelle impostazioni dell’agente. Gli account dei connettori ospitati sono condivisi dagli agenti che usano lo stesso account Nous.',
    agentScopeHint: 'Le modifiche valgono solo per questo agente. Le conversazioni esistenti mantengono i loro strumenti attuali.',
    toolSecretsHint:
      'Chiavi API, endpoint e provider usati da questo agente. Gli accessi ai provider possono essere condivisi tra agenti; gli account dei connettori ospitati sono condivisi dagli agenti che usano lo stesso account Nous.',
    openAgentSettings: 'Impostazioni del profilo',
    openToolLibrary: 'Esplora la libreria degli strumenti',
    remotePluginHint:
      'Apri questo profilo sul suo gateway per gestirne i plugin. L’installazione dei plugin usa il gateway collegato.',
    showAllToolsets: (count: number) => `Mostra tutti (${count})`,
    tabSkills: 'Skills',
    lock: 'Blocca',
    locked: 'Bloccata',
    lockHint: "L'agente non può modificare questa skill mentre è bloccata. Puoi comunque modificarla tu.",
    unlockedHint: 'Blocca per impedire all\'agente di modificare questa skill. Puoi comunque modificarla tu.',
    tabToolsets: 'Set di strumenti',
    configuringProfile: 'Configurazione in corso:',
    all: 'Tutto',
    searchSkills: 'Cerca skills...',
    searchToolsets: 'Cerca set di strumenti...',
    refresh: 'Aggiorna skills',
    refreshing: 'Aggiornamento skills',
    loading: 'Caricamento delle capacità...',
    noSkillsTitle: 'Nessuna skill trovata',
    noSkillsDesc: 'Prova una ricerca più ampia o un’altra categoria.',
    noToolsetsTitle: 'Nessun set di strumenti trovato',
    noToolsetsDesc: 'Prova una ricerca più ampia.',
    noDescription: 'Senza descrizione.',
    configured: 'Configurato',
    needsKeys: 'Richiede chiavi',
    visionModelHint:
      'Vision usa la configurazione del tuo modello ausiliario; il modello compatibile con le immagini si sceglie lì, non qui per ogni provider.',
    visionModelLink: 'Scegli modello di visione in Impostazioni → Modelli',
    toolsetsEnabled: (enabled, total) => `${enabled}/${total} set attivati`,
    configureToolset: label => `Configura ${label}`,
    toggleToolset: (label, enabled) => `${enabled ? 'Attiva' : 'Disattiva'} il set di strumenti ${label}`,
    skillsLoadFailed: 'Impossibile caricare le skill',
    toolsetsRefreshFailed: 'Impossibile aggiornare i set di strumenti',
    skillEnabled: 'Skill attivata',
    skillDisabled: 'Skill disattivata',
    toolsetEnabled: 'Set attivato',
    toolsetDisabled: 'Set disattivato',
    appliesToNewSessions: name => `${name} si applica alle nuove sessioni.`,
    failedToUpdate: name => `Impossibile aggiornare ${name}`,
    sortMostUsed: 'Più usate',
    sortAlpha: 'A–Z',
    sortMostUsedDesc: '↓ Più usate',
    sortLeastUsedAsc: '↑ Meno usate',
    enableAll: 'Attiva tutto',
    disableAll: 'Disattiva tutto',
    disableUnused: 'Disattiva quelli inutilizzati',
    bulkUpdated: count =>
      `${count === 1 ? 'Aggiornato' : 'Aggiornati'} ${count} ${count === 1 ? 'elemento' : 'elementi'} per le nuove sessioni.`,
    bulkNoChange: 'Nulla da modificare.',
    usageCount: count => `usato ${count}×`,
    provenance: {
      agent: 'Appreso',
      bundled: 'Integrato',
      hub: 'Hub'
    },
    emptyNoneFound: noun => `Non sono stati trovati ${noun}`,
    emptyNothingMatches: query => `Nessuna corrispondenza per “${query}”.`,
    emptyNoneAvailable: noun => `Non ci sono ancora ${noun} disponibili.`,
    changesApplyNewSessions: 'Le modifiche si applicano alle nuove sessioni.',
    skillUpdated: 'Skill aggiornata',
    edit: 'Modifica',
    archive: 'Archivia',
    skillArchivedTitle: 'Skill archiviata',
    skillArchivedMessage: 'Puoi ripristinarla con hermes curator restore.',
    tabPlugins: 'Plugin',
    plugins: {
      agentTitle: 'Plugin dell’agente',
      agentBlurb:
        'Ampliano l’agente del profilo selezionato: strumenti, hook, provider. Si applicano dopo il riavvio del gateway.',
      pageBlurb: 'Un plugin può estendere questa app, l’agente o entrambi; ogni metà ha il proprio interruttore.',
      halfDesktop: 'Desktop',
      halfDesktopHint: 'questa app, uguale per tutti i profili',
      halfAgent: 'Agente',
      halfAgentIn: (profile: string) => `Agente in ${profile}`,
      defaultProfile: 'Hermes (predefinito)',
      kindAgent: 'Agente',
      kindDesktop: 'Desktop',
      kindBoth: 'Agente + Desktop',
      installAgentHere: 'Installa qui',
      installAgentHereTip: (profile: string) =>
        `La metà desktop è caricata in questa app, ma la metà dell’agente non è installata in ${profile}. Installala lì.`,
      installAgentHereNoOrigin:
        'La metà dell’agente non è installata in questo profilo e questo pacchetto è stato copiato a mano (senza voce di catalogo né remote git), quindi non può essere installato da qui. Copia la sua cartella nel profilo o reinstallalo da Git.',
      desktopHalfPending: 'copia in corso…',
      desktopHalfPendingTip:
        'Questo pacchetto include una metà desktop che non è ancora stata copiata nell’app. Usa Ripeti scansione o riavvia l’app.',
      desktopHalfRemote: 'non disponibile (backend remoto)',
      desktopHalfRemoteTip:
        'La metà desktop di questo pacchetto si trova sul disco del backend remoto, che questa app non può leggere. Per usarla qui, esegui Installa da Git con l’URL del repository del pacchetto e la destinazione Desktop selezionata; così clona la metà desktop su questo computer.',
      emptyAll: 'Ancora nessun plugin.',
      empty: 'Nessun plugin dell’agente installato per questo profilo.',
      emptyHint: 'Esplora il catalogo qui sotto e installa un plugin verificato con un clic.',
      loadFailed: 'Impossibile caricare i plugin dell’agente',
      toggleFailed: (name: string) => `Impossibile modificare ${name}`,
      toolsetOn: (name: string, profile: string) => `Strumenti agente di ${name} attivati per ${profile}`,
      toolsetOff: (name: string, profile: string) => `Strumenti agente di ${name} disattivati per ${profile}`,
      toolsetToggleFailed: (name: string) =>
        `Impossibile modificare gli strumenti agente di ${name}; il pannello Desktop non è stato modificato`,
      legacyBackend:
        'Questo backend è precedente agli interruttori dei plugin per chiave: aggiorna Hermes per gestirli qui.',
      portableBadge: 'portatile',
      serverStates: {
        connected: 'connesso',
        app_not_running: 'l’app non è in esecuzione',
        hermes_not_connected: 'connessione MCP mancante',
        endpoint_unavailable: 'endpoint non disponibile',
        no_interactive_session: 'nessuna sessione interattiva',
        version_too_old: 'versione troppo vecchia',
        missing_app: 'app mancante',
        unsupported_gpu: 'GPU non compatibile',
        unknown: 'stato sconosciuto'
      },
      alreadyInstalled: (name: string) => `${name} è già installato in questo profilo.`,
      catalogProvenance: (sha: string) =>
        `Installato dal catalogo di Hermes${sha ? ` al commit fissato ${sha}` : ''}.`,
      pinnedProvenance: (sha: string) =>
        `Fissato al commit ${sha}. Gli aggiornamenti vengono rifiutati finché non viene reinstallato con un nuovo commit fissato.`,
      pinnedBadge: (sha: string) => `fissato @ ${sha}`,
      ...itDesktopHalf,
      updateToPin: (sha: string) => `Aggiorna a ${sha}`,
      updateFailed: (name: string) => `Impossibile aggiornare ${name}`,
      updateScanBlocked: (name: string) =>
        `La scansione di sicurezza ha bloccato l’aggiornamento di ${name} (verdetto dangerous). Non può essere scavalcato.`,
      updateScanBody: (name: string, count: number) =>
        `L’aggiornamento di ${name} ha ricevuto un verdetto caution (${count} ${count === 1 ? 'riscontro' : 'riscontri'}). Ogni aggiornamento viene scansionato. Applicalo solo se ti fidi della fonte:`,
      updateScanConfirm: 'Aggiorna comunque',
      updateScanMore: (count: number) => `+ altri ${count}`,
      updateScanTitle: (name: string) => `La scansione di sicurezza ha segnalato ${name}`,
      updatedGit: (name: string) => `${name} aggiornato all’ultimo commit.`,
      updated: (name: string) =>
        `${name} è stato aggiornato al commit fissato attuale del catalogo. Riavvia il gateway per applicarlo.`,
      updateConsentTitle: (name: string) => `${name} chiede di più`,
      updateConsentBody: (name: string, sha: string) =>
        `Il nuovo commit fissato di ${name} nel catalogo (${sha}) aggiunge superfici che la versione installata non ha. Applicalo solo se ti fidi di esse:`,
      updateConsentConfirm: 'Applica aggiornamento',
      updateAll: 'Aggiorna tutti',
      updatingAll: 'Aggiornamento…',
      updateAllTip: 'Controlla ogni plugin installato e applica gli aggiornamenti che non richiedono revisione',
      updateAllDone: (updated: number, review: number, failed: number) =>
        `Aggiornati: ${updated}` + (review ? `, ${review} da rivedere` : '') + (failed ? `, ${failed} non riusciti` : ''),
      updateAllNone: 'Tutti i plugin sono aggiornati',
      updateAllFailed: 'Impossibile aggiornare i plugin',
      checkForUpdates: 'Cerca aggiornamenti',
      checkingForUpdates: 'Verifica…',
      updatesAvailable: (count: number) =>
        `${count} ${count === 1 ? 'aggiornamento di plugin disponibile' : 'aggiornamenti di plugin disponibili'}`,
      checkFailed: 'Impossibile cercare gli aggiornamenti',
      checkUnsupported: 'Questo backend non può cercare aggiornamenti dei plugin. Aggiorna Hermes per attivarli',
      autoUpdate: 'Aggiornamento automatico',
      autoUpdateTip: (hours: number) =>
        `Applica automaticamente gli aggiornamenti dei plugin quando il gateway controlla (ogni ${hours} h). Il codice aggiornato si carica nelle nuove sessioni.`,
      autoUpdateFailed: 'Impossibile cambiare l’aggiornamento automatico dei plugin',
      uninstall: 'Disinstalla',
      uninstallTip: (name: string, profile: string) => `Disinstalla ${name} da ${profile}`,
      uninstallConfirmTitle: (name: string) => `Disinstallare ${name}?`,
      uninstallConfirmBody: (name: string, profile: string) =>
        `Questa operazione rimuove i file del plugin dal profilo ${profile}. Eventuali metà desktop incluse vengono rimosse con esso. Puoi reinstallarlo dal catalogo o da Git quando vuoi.`,
      uninstallFailed: (name: string) => `Impossibile disinstallare ${name}`,
      uninstalled: (name: string) => `${name} disinstallato. Riavvia il gateway per rimuoverlo.`,
      uninstallDesktopTip: (name: string) => `Disinstalla ${name} da questa app`,
      uninstallDesktopConfirmBody: (name: string) =>
        `Questa operazione elimina ${name} dalla cartella desktop-plugins di questo computer e lo disattiva subito. Puoi reinstallarlo da Git o rimettere la cartella quando vuoi.`,
      uninstalledDesktop: (name: string) => `${name} disinstallato.`,
      deepLinkErrorTitle: 'Link di installazione del plugin rifiutato',
      deepLinkCatalogInvalidName: 'Nome del catalogo nel link mancante o non valido.',
      deepLinkCatalogUnknown: (name: string) =>
        `\u201C${name}\u201D non è nel catalogo dei plugin di Hermes. Non è stato installato nulla.`,
      deepLinkCatalogUnavailable:
        'Impossibile caricare il catalogo dei plugin di Hermes. Controlla la tua connessione e riapri il link.',
      settingsToggle: (name: string) => `Impostazioni: ${name}`,
      settingsForm: {
        optional: '(opzionale)',
        save: 'Salva configurazione',
        saved: (name: string) => `Configurazione di ${name} salvata.`,
        saveFailed: (name: string) => `Impossibile salvare la configurazione di ${name}`,
        required: 'Obbligatorio',
        secretSet: '•••••••• (configurato)',
        secretStoredAs: (env: string) =>
          `Viene salvato nel .env del profilo come ${env}, mai in config.yaml; lascialo vuoto per conservare il valore attuale.`
      },
    folderAccess: {
      hint: (name) => `${name} può leggere e modificare file in queste cartelle. La revoca ha effetto immediato.`,
      loadFailed: (name) => `Impossibile caricare le cartelle condivise con ${name}.`,
      pickerButton: 'Consenti accesso',
      pickerTitle: (name) => `Scegli una cartella per ${name}`,
      refusedProtected: (name) => `${name} non può usare quella cartella: contiene impostazioni, chiavi o dati dei plugin di Hermes. Scegli una cartella che non li contenga.`,
      revoke: 'Revoca',
      revokeFailed: (name) => `Impossibile revocare l'accesso alle cartelle per ${name}`,
      revokeLabel: (path) => `Revoca accesso a ${path}`,
      revoked: (name, path) => `${name} non può più usare ${path}.`,
      title: 'Accesso alle cartelle',
    },
    previewScriptAccessLabel: 'Script della pagina',
    previewScriptAccessNone: 'Chiede prima di eseguire script su una pagina',
    previewScriptAllow: 'Consenti su questo sito',
    previewScriptDeny: 'Non consentire',
    previewScriptPromptBody: (plugin, origin) => `${plugin} vuole eseguire JavaScript nell'anteprima del Browser su ${origin}.`,
    previewScriptPromptRevokeHint: 'Si applica solo a questo sito. Puoi revocarlo in Capacità ▸ Plugin.',
    previewScriptPromptRisk: 'Gli script possono leggere e modificare tutto su quel sito, incluse le pagine degli account a cui sei connesso lì.',
    previewScriptPromptTitle: (plugin) => `Consentire a ${plugin} di eseguire script su questa pagina?`,
    previewScriptRevoke: (origin) => `Revoca accesso a ${origin}`,
    previewScriptRevokeUnsaved: (plugin, origin) => `Impossibile salvare la modifica, quindi dura solo fino al riavvio di Hermes. ${plugin} è bloccato su ${origin} per ora.`,
    previewScriptRevoked: (plugin, origin) => `${plugin} non può più eseguire script su ${origin}.`,
      restartRequired: 'Riavvio necessario',
      restartRequiredBanner: (count: number, names: string) =>
        count === 1
          ? `${names} richiede un riavvio di Hermes per avere effetto.`
          : `${count} plugin richiedono un riavvio di Hermes per avere effetto: ${names}.`,
      restartRequiredTip: 'Riavvia Hermes perché questo plugin abbia effetto.',
      restartRequiredToast: (name: string) => `${name} è attivo. Riavvia Hermes perché abbia effetto.`,
      pluginOptions: 'Opzioni del plugin',
      updatesSection: 'Aggiornamenti',
      autoUpdateHint: 'Si aggiorna automaticamente all’avvio',
      localFilesSection: 'File locali',
      reloadLocalPlugins: 'Ricarica i plugin locali',
      reloadLocalPluginsHint: 'Rilegge dal disco le modifiche manuali',
      capabilitiesTitle: 'Funzioni dell’host',
      pinInspectionFailed: (pin, reason) => `Impossibile esaminare il commit ${pin}: ${reason}`,
      pinInspectionMismatch: pin => `Il commit ${pin} non è stato esaminato. Ripeti la revisione prima di installare.`,
      updateDesktopHalfFailed: (name, reason) => `${name} è stato aggiornato in Hermes, ma la sua pagina in questa app no: ${reason}`,
      leftoverAccess: {
        title: 'L’accesso salvato c’è ancora',
        message: (name, ids) => `${name} è stato rimosso, ma resta salvato l’accesso a cartelle o pagine per: ${ids}. Nessun plugin installato risulta usarlo.`,
        uncertain: 'Potrebbe appartenere a un altro plugin.',
        clear: 'Cancella l’accesso',
        cleared: 'Accesso salvato cancellato.',
        clearFailed: 'Impossibile cancellare l’accesso salvato'
      }
    },
    officialCatalog: 'Disponibili per l’installazione',
    officialPill: 'Ufficiale',
    hub: {
      searchPlaceholder: 'Cerca nell’hub degli skills',
      search: 'Cerca',
      searching: 'Ricerca…',
      connectingHubs: 'Connessione agli hub degli skills…',
      connectedHubs: 'Hub connessi:',
      featured: 'Skills in evidenza',
      landingHint:
        'Cerca nell’hub per esplorare skills installabili dall’indice ufficiale, da GitHub e da fonti della community.',
      noResults: 'Nessuna skill corrispondente trovata nell’hub.',
      resultCount: (count, ms) =>
        `${count} ${count === 1 ? 'risultato' : 'risultati'}${ms !== null ? ` in ${ms} ms` : ''}`,
      timedOut: sources => `Tempo di attesa scaduto: ${sources}`,
      installed: 'Installato',
      install: 'Installa',
      installing: 'Installazione…',
      uninstall: 'Disinstalla',
      uninstalling: 'Disinstallazione…',
      updateAll: 'Aggiorna le skills installate',
      updating: 'Aggiornamento…',
      preview: 'Anteprima',
      scan: 'Analizza',
      scanning: 'Analisi…',
      close: 'Chiudi',
      files: 'File',
      noReadme: 'Questa skill non ha un’anteprima di SKILL.md.',
      trust: {
        builtin: 'integrato',
        trusted: 'affidabile',
        community: 'community'
      },
      verdictSafe: 'Sicuro',
      verdictCaution: 'Attenzione',
      verdictDangerous: 'Pericoloso',
      policyAllow: 'Installazione consentita',
      policyAsk: 'Verifica prima di installare',
      policyBlock: 'Installazione bloccata dalla policy',
      findings: count => `${count} ${count === 1 ? 'riscontro' : 'riscontri'}`,
      noFindings: 'Nessun riscontro di sicurezza trovato.',
      installStarted: name => `Installazione di ${name}…`,
      uninstallStarted: (name) => `Rimozione di ${name}…`,
      updateStarted: 'Aggiornamento delle skills installate…',
      actionFailed: 'Azione sulla skill non riuscita',
      installBlockedTitle: (name: string) => `Impossibile installare ${name}`,
      installBlockedMessage: (findings: number, unverified: boolean) =>
        `L’analisi di sicurezza ha segnalato ${findings > 0 ? `${findings} ${findings === 1 ? 'elemento' : 'elementi'}` : 'pattern di rischio'} da esaminare${unverified ? ' e la skill proviene da una fonte non verificata' : ''}. Leggi l’analisi prima di decidere se ti fidi dell’autore.`,
      viewScan: 'Vedi analisi',
      openLog: 'Apri log',
      actionLog: 'Log delle azioni',
      alreadyInstalled: (name: string) => `"${name}" è già installata`,
      loadFailed: 'Impossibile caricare l’hub degli skills',
      previewFailed: 'Impossibile caricare l’anteprima della skill',
      scanFailed: 'Analisi di sicurezza non riuscita',
      searchFailed: 'Ricerca nell’hub non riuscita',
      uninstallConfirmTitle: (name) => `Rimuovere ${name}?`,
      uninstallConfirmBody: (name) => `${name} verrà tolta da questo agente. Puoi reinstallarla più tardi dall’hub delle skill.`,
      updateOneUnsupported: 'La versione di Hermes su cui gira questo agente è troppo vecchia per aggiornare una sola skill. Usa “Aggiorna le skills installate” oppure aggiorna quel Hermes.',
      updateSkillStarted: (name) => `Aggiornamento di ${name}…`
    }
  },
  assistant: {
    thread: {
      loadingSession: 'Caricamento sessione',
      showEarlier: 'Mostra messaggi precedenti',
      showNewer: 'Mostra messaggi più recenti',
      loadingResponse: 'Hermes sta caricando una risposta',
      loadingLocalModel: (model: string) => `Caricamento di ${model} in memoria`,
      processingPrompt: 'Elaborazione del prompt',
      resumeWhenBackgroundDone: count =>
        count === 1
          ? 'Riprenderà al termine dell’attività in background.'
          : `Riprenderà al termine delle ${count} attività in background.`,
      thinking: 'Sta pensando',
      thought: 'Pensiero',
      thoughtBriefly: 'Ha riflettuto brevemente',
      thoughtFor: duration => `Ha riflettuto per ${duration}`,
      turnDuration: duration => `Questo turno ha richiesto ${duration}`,
      today: time => `Oggi, ${time}`,
      yesterday: time => `Ieri, ${time}`,
      copy: 'Copia',
      refresh: 'Aggiorna',
      moreActions: 'Altre azioni',
      branchNewChat: 'Ramifica in una nuova chat',
      react: 'Reagisci',
      dismissError: 'Ignora errore',
      responseContinuing: 'Risposta in ripresa…',
      responseStopped: 'Risposta interrotta',
      contentRefusedNotice: 'Questo messaggio è stato rifiutato dal filtro di sicurezza del modello: prova una query diversa.',
      errorLayers: {
        auth: 'Problema di accesso',
        billing: 'Crediti esauriti',
        disk: 'Disco pieno',
        endpoint: 'Impossibile connettersi al tuo server di modelli',
        gateway: 'Hermes ha avuto un problema',
        generic: 'Hermes non è riuscito a completare questa risposta',
        provider: 'Il servizio di IA ha restituito un errore',
        runtime: 'Hermes ha avuto un problema',
        streaming: 'La risposta è stata interrotta'
      },
      errorLayerBodies: {
        auth: 'Il servizio di IA ha rifiutato il tuo accesso. Controlla le credenziali di questo provider e reinvia il messaggio.',
        billing: 'Il tuo account non ha crediti per questo provider. Ricarica o cambia provider e reinvialo.',
        disk: 'Il tuo disco è pieno, quindi Hermes non è riuscito a salvare questa conversazione. Libera spazio e riprova.',
        endpoint:
          'Hermes non riesce a connettersi al tuo server di modelli personalizzato. Verifica che sia in esecuzione e reinvia il messaggio.',
        gateway:
          'Hermes ha riscontrato un problema interno all’avvio di questa risposta. Reinvia il messaggio; se il problema persiste, invia una diagnostica.',
        generic: 'Qualcosa è andato storto mentre Hermes rispondeva. Riprova o copia i dettagli se il problema persiste.',
        provider:
          'Il servizio di IA non è riuscito a completare questa richiesta. Riprova tra poco o cambia provider.',
        runtime:
          'Hermes ha riscontrato un problema interno all’avvio di questa risposta. Reinvia il messaggio; se il problema persiste, invia una diagnostica.',
        streaming: 'La connessione si è interrotta prima che la risposta fosse completata. Riprova per inviarla di nuovo.'
      },
      errorCodes: {
        auth: {
          title: (provider: string) => `${provider} ha rifiutato la tua chiave API`,
          body: () => 'Le credenziali salvate non sono valide o sono state revocate. Aggiornale, poi reinvia il messaggio.'
        },
        auth_permanent: {
          title: (provider: string) => `${provider} ha rifiutato la tua chiave API`,
          body: () => 'Le credenziali salvate non sono valide o sono state revocate. Aggiornale, poi reinvia il messaggio.'
        },
        billing: {
          title: (provider: string) => `${provider} è senza crediti`,
          body: (provider: string) => `Aggiungi crediti per continuare a usare i modelli a pagamento su ${provider}.`
        },
        rate_limit: {
          title: (provider: string) => `${provider} è occupato in questo momento`,
          body: (provider: string) => `Hai raggiunto il limite di richieste di ${provider}. Attendi un momento e riprova.`
        },
        upstream_rate_limit: {
          title: (_provider: string, model?: string) => `${model ?? 'Questo modello'} è occupato in questo momento`,
          body: (provider: string, model?: string) =>
            `${model ?? 'Questo modello'} è limitato a monte di ${provider}, non dal tuo account. Riprova tra un momento.`
        },
        overloaded: {
          title: (provider: string) => `${provider} è occupato in questo momento`,
          body: (provider: string) => `${provider} è sovraccarico e non ha potuto gestire questa richiesta. Riprova tra un momento.`
        },
        server_error: {
          title: (provider: string) => `${provider} ha dei problemi`,
          body: (provider: string) => `${provider} ha restituito un errore del server. Riprova tra un momento.`
        },
        timeout: {
          title: (provider: string) => `Impossibile raggiungere ${provider}`,
          body: (provider: string) => `Hermes non è riuscito a raggiungere ${provider}. Controlla la tua connessione e riprova.`
        },
        stream_drop: {
          title: 'La risposta è stata interrotta',
          body: 'La connessione si è interrotta prima che la risposta fosse completata. Riprova per inviarla di nuovo.'
        },
        no_reply: {
          title: 'La risposta non è arrivata',
          body: 'Hermes ha completato questo turno, ma nessuna risposta è arrivata in questa finestra. Riprova per inviarla di nuovo.'
        },
        upstream_blocked: {
          title: (provider: string) => `${provider} ha bloccato questa richiesta`,
          body: (provider: string) =>
            `Un firewall davanti a ${provider} l’ha rifiutata prima che raggiungesse il modello. Cambia provider, oppure impostagli un User-Agent personalizzato.`
        },
        ssl_cert_verification: {
          title: (provider: string) => `Impossibile verificare la connessione a ${provider}`,
          body: (provider: string) =>
            `Un proxy o un archivio certificati non aggiornato ha bloccato la connessione sicura a ${provider}. La guida di configurazione mostra come risolverlo.`
        },
        context_overflow: {
          title: 'Questa chat è troppo lunga',
          body: (_provider: string, model?: string) =>
            `La conversazione non entra più nella finestra di contesto ${model ? `di ${model}` : 'del modello'}. Comprimila per continuare.`
        },
        payload_too_large: {
          title: 'Questo messaggio è troppo grande',
          body: (provider: string) =>
            `La richiesta, allegati inclusi, supera il limite di dimensione di ${provider}. Comprimi la conversazione o rimuovi gli allegati.`
        },
        model_not_found: {
          title: (_provider: string, model?: string) => `${model ?? 'Questo modello'} non è disponibile`,
          body: (provider: string, model?: string) =>
            `${provider} non offre ${model ?? 'questo modello'} sul tuo account. Scegli un altro modello.`
        },
        provider_policy_blocked: {
          title: (provider: string, model?: string) => `${provider}: le impostazioni bloccano ${model ?? 'questo modello'}`,
          body: (provider: string) =>
            `Le impostazioni privacy di ${provider} escludono ogni endpoint per questo modello. Cambiale su ${provider}, oppure scegli un altro modello.`
        },
        content_policy_blocked: {
          title: (provider: string) => `${provider} ha rifiutato questo messaggio`,
          body: (provider: string) => `Il filtro di sicurezza di ${provider} l’ha respinto. Modifica il messaggio e reinvialo.`
        },
        format_error: {
          title: (provider: string) => `${provider} ha rifiutato questa richiesta`,
          body: (provider: string) =>
            `${provider} non ha accettato la struttura di questa conversazione. Cambia provider, oppure apri una nuova chat se continua a succedere.`
        },
        truncated: {
          title: 'La risposta è stata troncata',
          body: (_provider: string, model?: string) =>
            `${model ?? 'Il modello'} si è fermato prima di concludere la risposta. Prosegui per riprendere da dove si era fermato.`
        },
        invalid_response: {
          title: 'Impossibile leggere la risposta',
          body: (provider: string) => `${provider} ha restituito una risposta vuota o corrotta. Riprova tra un momento.`
        },
        empty_response: {
          title: 'Impossibile ottenere una risposta',
          body: (provider: string) => `${provider} non ha restituito nulla per questo messaggio. Riprova tra un momento.`
        },
        loop_error: {
          title: 'Hermes non è riuscito a completare questo passaggio',
          body: 'Qualcosa è andato storto nell’elaborazione della risposta. Riprova; se si ripete, invia una diagnostica dai dettagli.'
        },
        SESSION_OWNER_BUSY: {
          title: 'Hermes è occupato in questa chat',
          body: 'Un altro turno è in esecuzione qui e il tuo messaggio non è potuto entrare nella sua coda. Non è stato inviato nulla. Riprova quando quel turno termina.'
        },
        cron_session_read_only: {
          title: 'Questa chat appartiene a un’attività pianificata',
          body: 'Esegue solo quell’attività, quindi il tuo messaggio non è stato eseguito. Avvia una nuova chat per inviarlo.'
        },
        session_read_only: {
          title: 'Questa chat è in sola lettura',
          body: 'È una cronologia che Hermes può mostrare ma non continuare, quindi il tuo messaggio non è stato eseguito. Avvia una nuova chat per inviarlo.'
        },
        workspace_unavailable: {
          title: 'La cartella di questa chat non c’è più',
          body: 'La cartella in cui lavora questa chat è stata spostata o eliminata, quindi il tuo messaggio non è stato eseguito. Ricrea la cartella, oppure usa «Sposta nel progetto» per assegnarne un’altra alla chat, poi riprova.'
        },
        launch_credentials_unavailable: {
          title: 'La chiave API di questa chat è cambiata',
          body: 'Questa chat è stata avviata con una chiave API che nel frattempo è cambiata o stata rimossa, quindi il tuo messaggio non è stato inviato. Una chat aperta non passa mai da sola a una chiave diversa. Avvia una nuova sessione per usare la chiave attuale.'
        },
        local_runtime_unavailable: {
          title: 'Impossibile raggiungere il server del modello locale',
          body: 'Il server del modello locale non risponde ancora: potrebbe essere in avvio. Riprova tra un momento, oppure passa a un altro modello.',
          bodyNoRetry: 'Nell’app desktop di Hermes scegli Installa runtime se manca, oppure Accendi se è già installato. Puoi anche eseguire `hermes model` in un terminale o cambiare modello.'
        },
        SESSION_OWNER_UNCONFIRMED: {
          title: 'Il tuo messaggio potrebbe essere già in coda',
          body: 'Il gateway non ha confermato il tuo messaggio in tempo. Se era in coda, viene eseguito quando il turno precedente termina o viene risolto. Controlla la chat prima di inviarlo di nuovo.'
        },
        agent_init_failed: {
          title: 'Impossibile avviare questa chat',
          body: (provider: string) =>
            `Hermes non è riuscito a connettersi a ${provider} per questa chat. Riprova; se continua a succedere, controlla il provider in Impostazioni.`
        },
        SESSION_NOT_OWNED: {
          title: 'Questa chat è aperta altrove',
          body: 'Questa chat è aperta in un’altra finestra di Hermes o in un terminale. Chiudila lì e reinvia il messaggio, oppure inizia una nuova chat qui.'
        },
        disk_full: {
          title: 'Disco pieno',
          body: 'Hermes non è riuscito a salvare questa conversazione. Libera spazio e riprova.'
        },
        free_tier_disabled: {
          title: 'Accedi per continuare a chattare',
          body: 'Accedi con un account Nous per continuare a chattare; è gratis.'
        },
        free_tier_rate_limited: {
          title: 'Hai esaurito la franchigia gratuita',
          body: 'Accedi o registrati a Nous Portal per continuare, oppure collega un altro provider.'
        },
        free_tier_at_capacity: {
          title: 'Il piano gratuito è occupato',
          body: 'Accedi per saltare la coda (è gratis) o riprova tra un po’.'
        },
        free_tier_model_not_free: {
          title: 'Questo modello richiede l’accesso',
          body: 'Per ora Hermes usa il modello gratuito. Accedi con un account Nous per avere più modelli; è gratis.'
        },
        free_tier_route: {
          title: 'Impossibile raggiungere il modello gratuito',
          body: 'Accedi con un account Nous (è gratis) o controlla l’impostazione NOUS_INFERENCE_BASE_URL.'
        },
        free_tier_outage: {
          title: 'Il modello gratuito ha problemi',
          body: 'Reinvia il messaggio tra un minuto.'
        },
        free_tier_refused: {
          title: 'Accedi per continuare a chattare',
          body: 'Accedere con un account Nous è gratis.'
        },
        usage_window: {
          title: 'Utilizzo incluso esaurito',
          body: 'L’utilizzo incluso del tuo piano è esaurito fino al ripristino. Aggiungi crediti in /billing topup per continuare.'
        },
        data_policy_denied: {
          title: 'Questa chat richiede un modello che non si addestra sui tuoi dati',
          body: (provider, model) =>
            `Questa chat contiene un risultato di un’app collegata. ${model || 'Questo modello'} su ${provider} può addestrarsi sui tuoi dati, quindi Hermes non l’ha inviata. Scegli un modello che non lo fa, oppure inizia una nuova chat.`
        },
        compression_deferred: {
          title: 'Questa chat va prima riassunta',
          body: 'Hermes accorcia una chat lunga prima di poter rispondere. Non si perde nulla. Invia di nuovo il messaggio tra un momento.',
          bodyNoRetry: 'Alcuni strumenti potrebbero essere stati eseguiti. Controlla i loro risultati prima di continuare.'
        },
        local_model_not_found: {
          title: (_provider, model) => `${model || 'Questo modello locale'} non si trova su questo computer`,
          body: 'Potrebbe essere stato eliminato, o il nome potrebbe essere sbagliato. Il messaggio non è stato inviato a nessun modello. Scegline un altro.'
        },
        local_pick_pending: {
          title: 'Il passaggio al modello locale non è concluso',
          body: 'Il messaggio non è stato inviato a nessun modello. Riprova per completare il passaggio e confermalo se richiesto, oppure scegli un altro modello.'
        }
      },
      errorAuthKinds: {
        api_key: {
          title: (provider: string) => `${provider} ha rifiutato la tua chiave API`,
          body: () => 'La chiave salvata non è valida o è stata revocata. Aggiornala, poi reinvia il messaggio.'
        },
        oauth: {
          title: (provider: string) => `La tua sessione di ${provider} è scaduta`
        }
      },
      errorDetails: 'Dettagli',
      errorGenericProvider: 'Il servizio di IA',
      errorToastTitle: 'Hermes non è riuscito a completare la risposta',
      errorRetry: 'Riprova',


      errorRetryScheduled: (time: string, wait: string) => `Nuovo tentativo alle ${time}, tra ${wait}`,
      errorRetryScheduledCancel: 'Annulla',
      errorStartNewSession: 'Avvia una nuova sessione',
      errorSwitchProvider: 'Cambia provider',
      errorChooseModel: 'Scegli un modello',
      errorSwitchToModel: (model: string, note?: string) => (note ? `Passa a ${model} (${note})` : `Passa a ${model}`),
      errorSwitchModelFailed: 'Impossibile cambiare modello',
      errorUseCredits: 'Attiva Continua con i crediti',
      errorUseCreditsFailed: 'Impossibile attivare Continua con i crediti',
      errorAddCredits: 'Aggiungi crediti',
      errorOpenBillingSettings: 'Apri le impostazioni di fatturazione',
      errorCompressConversation: 'Comprimi conversazione',
      errorCompressFailed: 'Impossibile comprimere la conversazione',
      errorOpenHermesFolder: 'Apri la cartella di Hermes',
      errorOpenHermesFolderFailed: 'Impossibile aprire la cartella di Hermes',
      errorUpdateApiKey: 'Aggiorna chiave API',
      errorSignInAgain: (provider: string) => `Accedi di nuovo a ${provider}`,
      errorSignInFreeTier: 'Accedi o registrati a Nous Portal',
      errorOauthExpired: (provider: string) =>
        `La tua sessione di ${provider} è scaduta o è stata revocata. Accedi di nuovo per continuare a chattare.`,
      errorOpenLogs: 'Apri i log',
      errorOpenLogsFailed: 'Impossibile aprire la cartella dei log',
      errorOpenDesktopLogs: 'Apri i log di Desktop',

      errorSendDiagnostics: 'Invia diagnostica',
      filesChanged: count => (count === 1 ? '1 file modificato' : `${count} file modificati`),
      reviewChanges: 'Rivedi',
      readAloudFailed: 'Lettura ad alta voce non riuscita',
      preparingAudio: 'Preparazione audio...',
      stopReading: 'Interrompi lettura',
      readAloud: 'Leggi ad alta voce',
      copyFullResponse: 'Copia la risposta completa',
      readAloudFullResponseHint: 'Maiusc+clic: leggi la risposta completa',
      editMessage: 'Modifica messaggio',
      expandMessage: 'Espandi messaggio',
      scrollToBottom: 'Scorri verso il basso',
      stop: 'Interrompi',
      restorePrevious: 'Ripristina il punto di controllo precedente',
      restoreCheckpoint: 'Ripristina il punto di controllo',
      restoreFromHere: 'Ripristina il punto di controllo ed esegui di nuovo da questo messaggio',
      restoreTitle: 'Ripristinare questo punto di controllo?',
      restoreBody:
        'Tutto ciò che viene dopo questo messaggio viene eliminato dalla conversazione e il messaggio viene eseguito di nuovo da qui.',
      restoreConfirm: 'Ripristina ed esegui di nuovo',
      restoreNext: 'Ripristina il punto di controllo successivo',
      goForward: 'Avanti',
      sendEdited: 'Invia modifica',
      attachingFile: 'Allegamento file…',
    errorChooseModelLink: 'Scegli un altro modello',
    errorContinue: 'Continua',
    errorCopyRaw: 'Copia errore',
    errorDetailsCopy: 'Copia dettagli',
    errorHideDetails: 'Nascondi dettagli errore',
    errorOpenModelSettings: 'Apri impostazioni modello',
    errorOpenProviderSettings: (provider) => `Apri impostazioni ${provider}`,
    errorOpenSetupGuide: 'Apri guida di configurazione',
    errorRateLimitResetBody: (provider, time) => `Hai raggiunto il limite di richieste di ${provider}. Si reimposta alle ${time}.`,
    errorRetryAtResetShort: (time) => `Riprova alle ${time}`,
    errorSetupGuideLink: 'Guida di configurazione',
    errorStartNewChatLink: 'Avvia una nuova chat',
      pinPrompts: 'Fissa i prompt',
      unpinPrompts: 'Sblocca i prompt',
      waitingForModel: model => `In attesa di ${model}`,
      waitingForResponse: 'In attesa della risposta',
      waitingSlowModel: model => `In attesa di ${model} · più lento del solito`,
      waitingSlowResponse: 'Più lento del solito',
      stillThinking: 'Sto ancora ragionando',
      reviewingToolOutput: 'Esame dell’output degli strumenti',
      continuingWithModel: model => `Continuo con ${model}`,
      worked: 'Ha lavorato',
      workedFor: duration => `Ha lavorato per ${duration}`,
      reviewGroup: count => `${count} revisioni di auto-miglioramento`,
      failedTurnRetry: {
        before: 'La tua richiesta non è stata elaborata. ',
        action: 'Inviala di nuovo',
        after: ' se vuoi ancora che la porti a termine.'
      },
      errorUpgradePlan: 'Passa a un piano superiore',
      errorChooseCompressionModel: 'Scegli il modello di compressione',
      errorDataPolicyFreeModel: {
        title: 'I modelli gratuiti non possono leggere questa chat',
        body: 'Questa chat contiene un risultato di un’app collegata e i modelli gratuiti possono addestrarsi sui tuoi dati. Passa a un piano superiore per usare un modello che non lo fa, oppure inizia una nuova chat senza quel risultato.'
      },
      errorConnectProvider: 'Usa un altro provider',
      saidAloud: 'Detto ad alta voce',
      youSaid: 'Hai detto:',
      errorRateLimitQuotaTitle: provider => `Limite di utilizzo di ${provider} raggiunto`,
      errorRateLimitQuotaResetBody: provider => `Il limite di utilizzo di ${provider} si è azzerato. Riprova per inviarlo di nuovo.`,
      errorResolvedNote: title => `${title} · Risolto, una risposta successiva è andata a buon fine.`,
      reply: 'Rispondi',
      replyingTo: (author: string) => `Risposta a ${author}`,
      replyTargetUser: 'Tu',
      replyTargetAgent: 'Hermes',
      cancelReply: 'Annulla risposta',
      work: {
              authorized: (name: string) => `Autorizzato ${name}`,
              checkedConnections: 'Connessioni controllate',
              checking: 'Controllo in corso',
              complete: 'Completata',
              connected: (name?: string) => (name ? `Connesso ${name}` : 'Connesso'),
              couldNotConnect: (name?: string) => (name ? `Impossibile connettere ${name}` : 'Impossibile connettersi'),
              disabled: (name: string) => `Disattivato ${name}`,
              dispatched: 'Avviata',
              enabled: (name: string) => `Attivato ${name}`,
              failed: 'Non riuscita',
              installed: (name: string) => `Installato ${name}`,
              openTask: (goal: string) => `Apri ${goal} in una nuova finestra`,
              reconnected: (name: string) => `Riconnesso ${name}`,
              removed: (name: string) => `Rimosso ${name}`,
              renamed: (name: string) => `Rinominato ${name}`,
              skipped: (name?: string) => (name ? `Saltato ${name}` : 'Saltato'),
              tasksComplete: (count: number) => `${count} ${count === 1 ? 'attività completata' : 'attività completate'}`,
              tasksFinished: (done: number, total: number) => `${done} attività su ${total} completate`
            },
      waitingForNetwork: (host) => `In attesa della rete: ${host} non è raggiungibile. Hermes riprende da solo quando torna. Premi Interrompi per terminare.`,
      finishingUp: 'Sto concludendo',
      errorProviderMissing: {
        title: 'Nessun provider di IA è ancora connesso',
        body: 'Connettine uno, poi invia di nuovo il messaggio.',
        action: 'Connetti un provider'
      }
    },
    approval: {
      gatewayDisconnected:
        'Hermes non è connesso in questo momento. Il comando continua ad attendere la tua risposta (finché non scade il tempo di approvazione). Riconnettiti e inviala di nuovo.',
      sendFailed: 'Impossibile inviare la tua risposta',
      reconnect: 'Riconnetti',
      timedOutSystemLine:
        'Tempo di approvazione scaduto: il comando non è stato eseguito. Chiedi a Hermes di riprovare o aumenta il limite in Impostazioni → Sicurezza → Tempo di approvazione.',
      openSafetySettings: 'Apri impostazioni di sicurezza',
      run: 'Esegui',
      command: 'Comando',
      commandDetails: 'Dettagli del comando',
      moreOptions: 'Altre opzioni di approvazione',
      allowSession: 'Consenti per questa sessione',
      alwaysAllowMenu: 'Consenti sempre…',
      jumpToApproval: 'Approvazione necessaria',
      reject: 'Rifiuta',
      alwaysTitle: 'Consentire sempre questo comando?',
      alwaysDescription: pattern =>
        `Questo aggiunge il pattern “${pattern}” alla tua allowlist permanente (~/.hermes/config.yaml). Hermes non chiederà più conferma per comandi come questo, né in questa sessione né in quelle future.`,
      alwaysAllow: 'Consenti sempre',
      deny: 'Nega',
      allow: 'Consenti',
      allowHint: 'Finché la sandbox non viene disattivata',
      denyReason: 'Motivo del rifiuto',
      denyReasonPlaceholder: 'Spiega a Hermes il motivo (facoltativo)',
      access: {
        title: 'Accesso alla cartella',
        readOnly: 'Sola lettura',
        readWrite: 'Lettura e scrittura',
        timedOut: folder =>
          `La richiesta è scaduta: l’accesso alla cartella ${folder} non è stato concesso. Chiedi a Hermes di riprovare.`,
        alwaysTitle: 'Consentire sempre questa cartella?',
        alwaysDescription:
          'La cartella viene aggiunta alla sandbox di questo profilo. Hermes non chiederà più conferma per questa cartella in nessuna chat.'
      },
      network: {
        title: 'Accesso al sito',
        timedOut: site =>
          `La richiesta è scaduta: l’accesso a ${site} non è stato concesso. Chiedi a Hermes di riprovare.`,
        alwaysTitle: 'Consentire sempre questo sito?',
        alwaysDescription:
          'Il sito viene aggiunto ai siti consentiti di questo profilo. Hermes non chiederà più conferma per questo sito in nessuna chat.'
      },
      device: {
        badge: 'Il tuo computer',
        badgeHint: 'È stato eseguito sul tuo computer, non dove gira l’agente.',
        askTitle: (agent, machine) => `Permetti a ${agent} su ${machine} di usare questo computer?`,
        askBody:
          'Potrà eseguire comandi, modificare file e usare app qui, passando dalle solite approvazioni dei comandi. «Non permettere» disattiva questa possibilità per quell’agente; puoi riattivarla dalla sua pagina.',
        allow: 'Permetti',
        deny: 'Non permettere',
        askFailed: 'Impossibile salvare la risposta',
        askBodyUnsaved: 'Può eseguire comandi, modificare file e usare le app qui, passando dalle tue solite approvazioni dei comandi. La risposta non viene salvata: Consenti vale per questa chat, Non permettere solo per questa richiesta.'
      },
      effect: {
              sendsTo: 'Invia a',
              draftFor: 'Bozza per',
              draftNotSent: 'Salvato come bozza. Non viene inviato nulla.',
              deletesIn: 'Elimina in',
              actsAs: 'Agisce come',
              accountUnknown: 'l’account connesso (non noto finché non viene eseguita una chiamata a questa app)',
              undoable: 'Si può annullare.',
              notUndoable: 'Non si può annullare.',
              recipientsUnread: 'destinatari non letti da Hermes',
              undoUnknown: 'Hermes non può stabilire se si può annullare.',
              unread: 'Non letto da Hermes'
            },
      runsOn: {
              device: 'Viene eseguito sul tuo computer',
              deviceHint:
                'Tramite questa app, fuori dal computer o dalla sandbox in cui gira l’agente. Approva solo ciò che vuoi venga fatto su questo computer.',
              ssh: 'Viene eseguito sull’host SSH dell’agente',
              docker: 'Viene eseguito nel container Docker dell’agente',
              sandbox: 'Viene eseguito nella sandbox cloud dell’agente',
              other: (name: string) => `Viene eseguito nell’ambiente ${name} dell’agente`,
              agentHint: 'I file montati potrebbero subire modifiche.'
            },
      boundary: {
              hostLabel: 'Dove',
              toolHost: 'L’host degli strumenti dell’agente',
              device: 'Il tuo computer',
              availabilityLabel: 'Disponibilità',
              availability: {
                verified: 'Verificata ora',
                configured: 'Configurata, non ancora controllata',
                unavailable: 'Non disponibile',
                unknown: 'Sconosciuta'
              },
              unavailableNotice:
                'Non disponibile in questo momento. Questo comando non verrà eseguito e Hermes non lo eseguirà altrove al suo posto.',
              filesLabel: 'File',
              files: { host: 'L’intero host', device: 'Tutto il tuo computer', unknown: 'Non indicato' },
              filesNone: 'Nessuna cartella montata',
              filesMore: (count: number) => `+${count} in più`,
              hostAccess: 'accesso all’host attivo',
              networkLabel: 'Rete',
              network: {
                unrestricted: 'Nessun limite della sandbox',
                on: 'Attiva',
                off: 'Disattivata',
                unknown: 'Non indicata'
              },
              source: { verified: 'verificato', configured: 'configurato', unknown: 'sconosciuto' }
            },
      schedule: {
              title: 'Pianificare questa attività?',
              allowSession: 'Consenti per questa chat',
              alwaysAllowMenu: 'Consenti sempre le nuove attività…',
              alwaysTitle: 'Consentire sempre le nuove attività?',
              alwaysDescription:
                'Le attività suggerite da Hermes che inviano messaggi solo a te verranno salvate senza chiedere prima. Per quelle che pubblicano altrove, e per ogni modifica a un’attività, la conferma viene ancora chiesta. Per tornare a riceverla sempre, rimuovi cron_create da command_allowlist in config.yaml.',
              timedOutSystemLine:
                'Tempo di approvazione scaduto: l’attività non è stata creata. Chiedi a Hermes di riprovare o aumenta il limite in Impostazioni → Sicurezza → Tempo di approvazione.',
              editTitle: 'Modificare questa attività?',
              editTimedOutSystemLine:
                'Tempo di approvazione scaduto: l’attività non è stata modificata. Chiedi a Hermes di riprovare o aumenta il limite in Impostazioni → Sicurezza → Tempo di approvazione.',
              batchTitle: 'Pianificare queste attività?',
              batchSelected: (kept: number, total: number) => `${kept} di ${total} selezionate`,
              batchNone: 'Seleziona almeno un’attività da consentire',
              savedJob: (name: string) => `«${name}» salvata`,
              undo: 'Annulla',
              undone: 'Rimossa',
              undoFailed: 'Impossibile rimuovere'
            },
      alreadyAnswered: 'Risposta già data. La tua scelta non è stata confermata.',
      permanentUnconfirmed: 'Risposta già data. L’accesso permanente non è stato confermato.',
      fileEdit: {
        title: 'Consentire questa modifica al file?',
        partial: 'Questa modifica è troppo lunga per essere mostrata per intero: la parte centrale è omessa.'
      },
      spoken: {
        asksCommand: (who) => `${who} chiede di eseguire un comando`,
        asksAccess: (who) => `${who} chiede l’accesso a una cartella`,
        asksNetwork: (who) => `${who} chiede l’accesso a un sito`,
        position: (index, total) => `${index} di ${total}`,
        needed: (card) => `Serve la tua approvazione: ${card}`,
        runLasts: (run) => `${run} lo consente solo per questa volta.`,
        allowLasts: (allow, until) => `${allow}: ${until}.`,
        approvedOnce: (target) => `Approvato una volta: ${target}`,
        allowed: (target) => `Consentito: ${target}`,
        allowedSession: (target) => `Consentito per questa sessione: ${target}`,
        alwaysAllowed: (target) => `Sempre consentito: ${target}`,
        rejected: (target) => `Rifiutato: ${target}`,
        denied: (target) => `Negato: ${target}`
      },
      spend: {
        title: 'Avviare questo video a pagamento?',
        timedOutSystemLine: 'Tempo di approvazione scaduto: il video non è partito e non è stato addebitato nulla. Se lo vuoi ancora, chiedi a Hermes di riprovare.'
      }
    },
    clarify: itClarify,
    themePicker: itThemePicker,
    catalogInstall: {
      preparing: 'Preparazione dell’installazione…',
      install: 'Installa',
      advanced: 'Avanzate',
      skip: 'Salta',
      installing: 'Installazione…',
      installed: 'Installato',
      notInstalled: 'Non installato',
      alreadyInstalled: 'Già installato; lasciato così com’è',
      notEnabled: 'Installato ma non attivato',
      envVar: name => `variabile d’ambiente ${name}`,
      missingEnv: names => `Imposta ${names} per completare la configurazione`,
      requiresHermes: range => `Hermes ${range}`,
      serverNotConnected: (server, reason) =>
        `Il server MCP ${server} non è connesso${reason ? `: ${reason}` : ''}`,
      phase: {
        downloading: 'Scaricamento…',
        loading_tools: 'Caricamento degli strumenti…',
        python_packages: 'Installazione dei pacchetti Python…'
      },
      failed: 'Non riuscito',
      showNames: 'mostra nomi',
      hideNames: 'nascondi nomi',
      skill: (name: string) => `skill ${name}`,
      kind: {
        plugin: 'Plugin',
        skill: 'Skill'
      },
      tier: {
        official: 'ufficiale',
        verified: 'verificato',
        community: 'community'
      },
      targetProfile: (profile: string) => `Viene installato nel tuo profilo ${profile}`,
      sendFailed: 'Impossibile inviare la tua risposta. Riprova.',
      commitLabel: 'Commit',
      subdirLabel: 'Cartella',
      securityHeading: 'Sicurezza',
      scan: {
        passed: 'Analisi superata',
        warnings: 'L’analisi ha trovato avvisi',
        failed: 'Analisi non riuscita'
      },
      requirementsLabel: 'Richiede',
      credentialsHeading: 'Credenziali'
    },
    mcpSetup: {
      installTitle: 'Aggiungi server MCP',
      enableTitle: 'Attiva server MCP',
      authorizeTitle: 'Autorizza server MCP',
      installAction: 'Installa',
      enableAction: 'Attiva',
      authorizeAction: 'Autorizza',
      installed: server => `${server} installato`,
      enabled: server => `${server} attivato`,
      authorized: server => `${server} autorizzato`,
      failed: server => `Configurazione non riuscita per ${server}`,
      toolCount: count => (count === 1 ? '1 strumento' : `${count} strumenti`),
      launchCommand: target => `Esegue: ${target}`,
      launchRemote: target => `Si connette a: ${target}`,
      launchEnv: keys => `Env: ${keys}`,
      launchCwd: dir => `Directory di lavoro: ${dir}`,
      envRequired: 'Compila prima le credenziali obbligatorie',
      sendFailed: 'Impossibile inviare la risposta di configurazione MCP',
      reloadFailed: 'Server salvato, ma il ricaricamento degli strumenti MCP non è riuscito: verranno caricati nella prossima sessione',
      gatewayDisconnected: 'Hermes non è connesso in questo momento. Riconnettiti e invialo di nuovo.',
      updateTitle: 'Aggiorna i server MCP',
      disableTitle: 'Disattiva i server MCP',
      removeTitle: 'Rimuovi i server MCP',
      updateAction: 'Aggiorna',
      disableAction: 'Disattiva',
      removeAction: 'Rimuovi',
      updated: server => `${server} aggiornato`,
      disabled: server => `${server} disattivato`,
      removed: server => `${server} rimosso`,
      launchPrevious: target => `Prima: ${target}`,
      signInGatewayOld: 'Hermes sull’altro computer è troppo vecchio per completare questo accesso da qui. Aggiornalo, poi riprova.',
      signInNoAddress: 'Il computer su cui gira Hermes non ha un indirizzo web pubblico, quindi la pagina di accesso non può tornare a questo browser. Imposta lì webapp.public_url, oppure accedi da Hermes Desktop.',
      signInDeclined: 'L’accesso è stato rifiutato nel browser.',
      signInTimedOut: 'L’accesso non è stato completato in tempo.'
    },
    tool: {
      copyCode: 'Copia codice',
      renderingImage: 'Rendering dell’immagine',
      copyOutput: 'Copia output',
      copyCommand: 'Copia comando',
      copyContent: 'Copia contenuto',
      copyUrl: 'Copia URL',
      copyResults: 'Copia risultati',
      copyQuery: 'Copia query',
      copyFile: 'Copia file',
      copyPath: 'Copia percorso',
      failedCalls: (count: number) =>
        `${count} ${count === 1 ? 'chiamata a strumento non riuscita' : 'chiamate a strumenti non riuscite'}`,
      skillActivity: {
        loading: 'Caricamento skill',
        loaded: 'Skill caricata',
        loadFailed: 'Impossibile caricare la skill',
        readingResource: 'Lettura risorsa della skill',
        readResource: 'Risorsa della skill letta',
        resourceFailed: 'Impossibile leggere la risorsa della skill',
        listing: 'Elenco delle skill',
        listed: 'Skill elencate',
        listFailed: 'Impossibile elencare le skill',
        unavailable: 'Risultato della skill non disponibile'
      },
      outputAlt: 'Output dello strumento',
      rawResponse: 'Risposta grezza',
      copyActivity: 'Copia attività',
      recoveredOne: 'Recuperato dopo 1 passo non riuscito',
      recoveredMany: count => `Recuperato dopo ${count} passi non riusciti`,
      failedOne: '1 passo non è riuscito',
      failedMany: count => `${count} passi non sono riusciti`,
      statusRunning: 'In esecuzione',
      delegateDone: (done, total) => `${done} di ${total} completati`,
      delegateRunning: count => `${count} in corso`,
      delegateWaiting: count => `${count} in attesa`,
      delegateCancelled: count => (count === 1 ? '1 annullato' : `${count} annullati`),
      statusError: 'Errore',
      statusRecovered: 'Recuperato',
      statusDone: 'Completato',
      resultUnavailable: 'Risultato non disponibile',
      resultInterrupted: 'Interrotto',
      memoryWriteNoted: 'Scrittura in memoria annotata',
      actions: {
        read: 'Ha letto',
        reading: 'Leggendo',
        opened: 'Ha aperto',
        opening: 'Aprendo',
        failedToOpen: 'Impossibile aprire',
        searched: 'Ha cercato',
        searching: 'Cercando',
        ran: 'Ha eseguito',
        running: 'Eseguendo',
        ranCode: 'Ha eseguito codice',
        runningCode: 'Eseguendo codice',
        blocked: 'Bloccato'
      },
      prefixes: {
        browser: 'Browser',
        web: 'Web'
      },
      titleTemplates: {
        actionCommand: (action, command) => `${action} ${command}`,
        actionQuoted: (action, value) => `${action} “${value}”`,
        actionTarget: (action, target) => `${action} ${target}`,
        prefixedDone: (prefix, action) => `${prefix} ${action}`,
        runningPrefixedTool: (prefix, action) => `Esecuzione di ${prefix.toLowerCase()} ${action.toLowerCase()}`,
        runningTool: action => `Esecuzione di ${action.toLowerCase()}`
      },
      titles: {
        browser_click: {
          done: 'Si è fatto clic su un elemento della pagina',
          pending: 'Fare clic su un elemento della pagina',
          pendingAction: 'Facendo clic'
        },
        browser_fill: {
          done: 'Campo del modulo compilato',
          pending: 'Compilare un campo del modulo',
          pendingAction: 'Completando'
        },
        browser_navigate: {
          done: 'Pagina aperta',
          pending: 'Aprire una pagina',
          pendingAction: 'Aprendo'
        },
        browser_snapshot: {
          done: 'Istantanea della pagina acquisita',
          pending: 'Acquisire un’istantanea della pagina',
          pendingAction: 'Acquisendo'
        },
        browser_take_screenshot: {
          done: 'Screenshot acquisito',
          pending: 'Acquisire uno screenshot',
          pendingAction: 'Acquisendo'
        },
        browser_type: {
          done: 'Testo scritto nella pagina',
          pending: 'Scrivere nella pagina',
          pendingAction: 'Scrivendo'
        },
        clarify: {
          done: 'È stata fatta una domanda',
          pending: 'Fare una domanda',
          pendingAction: 'Chiedendo'
        },
        cronjob: {
          done: 'Attività cron completata',
          pending: 'Pianificare un’attività cron',
          pendingAction: 'Pianificando'
        },
        edit_file: {
          done: 'File modificato',
          pending: 'Modificare un file',
          pendingAction: 'Modificando'
        },
        execute_code: {
          done: 'Codice eseguito',
          pending: 'Eseguire codice',
          pendingAction: 'Eseguendo'
        },
        image_generate: {
          done: 'Immagine generata',
          pending: 'Generare un’immagine',
          pendingAction: 'Generando',
          failed: 'Impossibile generare l’immagine'
        },
        list_files: {
          done: 'Elenco dei file ottenuto',
          pending: 'Elencare i file',
          pendingAction: 'Elencando'
        },
        memory: {
          done: 'Salvato in memoria',
          pending: 'Salvare in memoria',
          pendingAction: 'Salvando'
        },
        patch: {
          done: 'File patchato',
          pending: 'Applicare una patch al file',
          pendingAction: 'Applicando una patch'
        },
        read_file: {
          done: 'File letto',
          pending: 'Leggere un file',
          pendingAction: 'Leggendo'
        },
        search_files: {
          done: 'Ricerca dei file completata',
          pending: 'Cercare file',
          pendingAction: 'Cercando'
        },
        session_search_recall: {
          done: 'Ricerca nella cronologia delle sessioni completata',
          pending: 'Cercare nella cronologia delle sessioni',
          pendingAction: 'Cercando'
        },
        terminal: {
          done: 'Comando eseguito',
          pending: 'Eseguire un comando',
          pendingAction: 'Eseguendo'
        },
        todo: {
          done: 'Attività aggiornate',
          pending: 'Aggiornare le attività',
          pendingAction: 'Aggiornando'
        },
        vision_analyze: {
          done: 'Immagine analizzata',
          pending: 'Analizzare un’immagine',
          pendingAction: 'Analizzando'
        },
        web_extract: {
          done: 'Pagina web letta',
          pending: 'Leggere una pagina web',
          pendingAction: 'Leggendo'
        },
        web_search: {
          done: 'Ricerca web completata',
          pending: 'Cercare sul web',
          pendingAction: 'Cercando'
        },
        write_file: {
          done: 'File scritto',
          pending: 'Scrivere un file',
          pendingAction: 'Scrivendo'
        }
      },
      loadFullOutputFailed: 'Impossibile caricare l’output completo',
      loadingFullOutput: 'Caricamento…',
      notRecordedCalls: (count: number) =>
        count === 1 ? 'Un’altra chiamata a strumento non registrata' : `Altre ${count} chiamate a strumenti non registrate`,
      previewSummary: (size: string) => `Anteprima (${size} in totale)`,
      previewSummaryUnknown: 'Anteprima',
      retryLoadFullOutput: 'Riprova',
      showAllOutput: 'Mostra tutto',
      connectorOutcome: {
              unknown: 'Esito sconosciuto',
              unknownDetail:
                'Non è arrivata risposta, quindi l’azione potrebbe essere già avvenuta nell’app. Se modifica qualcosa lì, controlla prima di riprovare.'
            },
      cronRow: {
              savedNotScheduled: 'Salvata ma non pianificata',
              running: 'Pianificazione di un’attività',
              leftOut: (name: string) => `Esclusa «${name}»`,
              leftOutUnnamed: 'Esclusa un’attività',
              proposed: (name: string) => `Proposta «${name}»`,
              proposedUnnamed: 'Proposta un’attività',
              done: {
                create: (name: string) => `Pianificata «${name}»`,
                update: (name: string) => `Aggiornata «${name}»`,
                remove: (name: string) => `Rimossa «${name}»`,
                pause: (name: string) => `Messa in pausa «${name}»`,
                resume: (name: string) => `Ripresa «${name}»`
              },
              unnamed: {
                create: 'Pianificata un’attività',
                update: 'Aggiornata un’attività',
                remove: 'Rimossa un’attività',
                pause: 'Messa in pausa un’attività',
                resume: 'Ripresa un’attività'
              }
            },
      drafting: {
        browser: 'Preparazione dell’azione nel browser…',
        command: 'Scrittura del comando…',
        delegate: 'Preparazione dell’attività…',
        edit: 'Preparazione della modifica…',
        lookup: 'Preparazione della ricerca nei file…',
        other: 'Preparazione della chiamata allo strumento…',
        page: 'Preparazione dell’apertura della pagina…',
        search: 'Preparazione della ricerca…'
      },
      inputLabel: 'Input',
      outputLabel: 'Output',
      noOutput: 'Nessun output.',
      copyInput: 'Copia input',
      inputTruncated: (shown, total) => `… (mostrati ${shown} caratteri su ${total}: usa Copia input per il valore completo)`,
      usingIntegration: (service) => `Uso di ${service}`,
      usedIntegration: (service) => `Ha usato ${service}`,
      usedIntegrationsTwo: (first, second) => `Ha usato ${first} e ${second}`,
      usedIntegrationsMore: (first, second, extra) => `Ha usato ${first}, ${second} e altri ${extra}`,
      nativeTitles: {
        delegate_task: {
          done: 'Attività delegata',
          pending: 'Delega di un’attività'
        },
        desktop_project: {
          done: 'Workspace aggiornato',
          pending: 'Aggiornamento del workspace'
        },
        kanban_attach: {
          done: 'File allegato a un’attività',
          pending: 'Aggiunta di un file a un’attività'
        },
        kanban_attach_url: {
          done: 'Link allegato a un’attività',
          pending: 'Aggiunta di un link a un’attività'
        },
        kanban_attachments: {
          done: 'Allegati dell’attività controllati',
          pending: 'Controllo degli allegati dell’attività'
        },
        kanban_block: {
          done: 'Attività bloccata',
          pending: 'Blocco di un’attività'
        },
        kanban_comment: {
          done: 'Commento aggiunto a un’attività',
          pending: 'Aggiunta di un commento a un’attività'
        },
        kanban_complete: {
          done: 'Attività completata',
          pending: 'Completamento di un’attività'
        },
        kanban_create: {
          done: 'Attività creata',
          pending: 'Creazione di un’attività'
        },
        kanban_heartbeat: {
          done: 'Avanzamento dell’attività aggiornato',
          pending: 'Aggiornamento dell’avanzamento dell’attività'
        },
        kanban_link: {
          done: 'Attività collegate',
          pending: 'Collegamento delle attività'
        },
        kanban_list: {
          done: 'Attività controllate',
          pending: 'Controllo delle attività'
        },
        kanban_request_changes: {
          done: 'Modifiche all’attività richieste',
          pending: 'Richiesta di modifiche all’attività'
        },
        kanban_request_review: {
          done: 'Revisione dell’attività richiesta',
          pending: 'Richiesta di revisione dell’attività'
        },
        kanban_schedule: {
          done: 'Attività pianificata',
          pending: 'Pianificazione di un’attività'
        },
        kanban_show: {
          done: 'Attività aperta',
          pending: 'Apertura di un’attività'
        },
        kanban_unblock: {
          done: 'Attività sbloccata',
          pending: 'Sblocco di un’attività'
        },
        manage_connections: {
          done: 'Connessioni controllate',
          pending: 'Controllo delle connessioni'
        },
        session_search: {
          done: 'Ricerca nelle chat passate completata',
          pending: 'Ricerca nelle chat passate'
        },
        skill_manage: {
          done: 'Skill aggiornata',
          pending: 'Aggiornamento di una skill'
        },
        skill_view: {
          done: 'Skill caricata',
          pending: 'Caricamento di una skill'
        },
        skills_list: {
          done: 'Skill controllate',
          pending: 'Controllo delle skill'
        },
        text_to_speech: {
          done: 'Audio generato',
          pending: 'Generazione dell’audio'
        }
      }
    }
  },
  prompts: {
    gatewayDisconnected: 'Hermes non è connesso in questo momento. Riconnettiti e invialo di nuovo.',
    reconnect: 'Riconnetti',
    sudoSendFailed: 'Impossibile inviare la password sudo',
    sudoRequestClosed: 'Il comando non attende più la password. Eseguilo di nuovo.',
    secretSendFailed: 'Impossibile inviare il segreto',
    sudoTitle: 'Password di amministratore',
    sudoDesc:
      'Controlla il comando prima di inserire la tua password sudo. Hermes la tiene in memoria e la passa a sudo, non al modello, per questo comando e per ogni altro comando sudo di questa sessione. L’output del comando arriva comunque al modello.',
    sudoCommandUnavailable: 'Questo agente non ha indicato il comando. Annulla se non puoi verificarlo nella conversazione.',
    sudoInstallDesc:
      'Hermes ha bisogno della tua password sudo per installare i pacchetti di Bot Screen (TigerVNC + Xfce) sull’host del gateway. Viene inviata solo a quell’host.',
    sudoPlaceholder: 'password sudo',
    secretTitle: 'È richiesto un segreto',
    secretDesc: 'Hermes ha bisogno di una credenziale per continuare.',
    secretPlaceholder: 'valore segreto',
    vaultUnlockSendFailed: 'Impossibile inviare la password principale',
    vaultUnlockTitle: (name: string) => `Sblocca ${name}`,
    vaultUnlockDesc: (name: string) =>
      `L’agente vuole accedere a un sito con un accesso salvato in ${name}. Inserisci la tua password principale per sbloccarlo durante questa sessione: va direttamente a ${name} su questo computer e non viene mai salvata né mostrata all’agente.`,
    vaultUnlockPlaceholder: 'Password principale',
    vaultUnlockKeepLocked: 'Mantieni bloccato',
    vaultUnlockConfirm: 'Sblocca',
    vaultSaveSendFailed: 'Impossibile salvare l’accesso',
    vaultSaveTitle: (site: string) => `Salvare il tuo accesso a ${site}?`,
    vaultSaveDesc: (origin: string) =>
      `Hermes è arrivato a una pagina di accesso su ${origin} e non ha un accesso per essa. Inseriscilo una volta qui; viene cifrato su questo computer e compilato nella pagina senza che il modello veda mai la password.`,
    vaultSaveIdentifierLabel: 'Email o nome utente',
    vaultSaveIdentifierPlaceholder: 'tu@esempio.com',
    vaultSavePasswordPlaceholder: 'Password',
    vaultSaveFootnote: 'Gestisci gli accessi salvati in Impostazioni → Password e accessi.',
    vaultSaveDecline: 'Non salvare',
    vaultSaveConfirm: 'Salva e accedi',
    vaultCodeSendFailed: 'Impossibile inviare il codice',
    vaultCodeTitle: (site: string) => `Codice di verifica di ${site}`,
    vaultCodeDesc: (site: string) =>
      `${site} richiede un codice a uso singolo (SMS, email o app di autenticazione). Inseriscilo qui e Hermes lo scrive nella pagina; il modello non lo vede mai.`,
    vaultCodeLabel: 'Codice',
    vaultCodeFootnote:
      'Consiglio: salva la chiave dell’autenticatore con questo accesso in Impostazioni → Password e accessi e Hermes inserirà i codici per te.',
    vaultCodeSkip: 'Salta',
    vaultCodeConfirm: 'Inserisci codice'
  },
  tips: {
    close: 'Non mostrare più questo consiglio',
    items: {
      'new-session': {
        title: 'Parti da zero',
        text: 'Una nuova chat ha il proprio contesto, terminale e directory di lavoro.'
      },
      skills: {
        title: 'Insegnagli una volta sola',
        text: 'Le skill sono cartelle di istruzioni che Hermes carica quando il lavoro le richiede.',

      },
      messaging: {
        title: 'Hermes lontano dal tuo desktop',
        text: 'Collega Telegram, Discord, Slack e altro: lo stesso agente, la stessa memoria.'
      },
      artifacts: {
        title: 'Tutto ciò che Hermes ha creato',
        text: 'Immagini, file e link di ogni sessione, indicizzati in un unico posto.'
      },
      cron: {
        title: 'Lavoro che si esegue da solo',
        text: 'Pianifica un prompt ogni ora, ogni notte o con un’espressione cron.'
      },
      'command-palette': {
        title: 'Una casella per tutto',
        text: 'Sessioni, configurazione, skill e comandi rispondono alla palette.'
      },
      profiles: {
        title: 'I profili sono indipendenti',
        text: 'Ognuno è un Hermes a sé: le sue chiavi, la sua memoria, le sue sessioni.'
      },
      'composer-mentions': {
        title: 'Allega e comanda',
        text: 'Scrivi @ per portare un file nella conversazione e / per eseguire un comando.'
      },
      'local-runtime-update': {
        title: 'È disponibile un aggiornamento del motore locale',
        text: 'Aggiorna il motore che esegue i tuoi modelli locali. Le richieste locali attive possono essere interrotte.',
        action: 'Aggiorna ora'
      },
      'right-pane': {
        title: 'Il pannello di lavoro',
        text: 'File, terminale, revisione e il browser integrato condividono il lato destro.'
      }
    }
  },
  errors: {
    genericFailure: 'Qualcosa è andato storto',
    boundaryTitle: 'Qualcosa si è rotto nell’interfaccia',
    boundaryDesc: 'La vista ha riscontrato un errore imprevisto. Le tue chat e la configurazione sono al sicuro.',
    boundaryDetails: 'Dettagli',
    sendDiagnostics: 'Invia diagnostica',
    reloadWindow: 'Ricarica la finestra',
    openLogs: 'Apri log'
  },
  appTour: {
    sessions: {
      title: 'Le tue chat',
      text: 'Ogni conversazione si trova qui. Cerca, fissa o riapri una qualsiasi.'
    },
    newSession: {
      title: 'Ricomincia da capo',
      text: 'Una nuova sessione ha un proprio contesto. Usane una per attività.'
    },
    composer: {
      title: 'Chiedi qui',
      text: 'Dì cosa vuoi ottenere. Digita @ per portare un file.'
    },
    model: {
      title: 'Selettore del modello',
      text: 'Sceglie quale modello ti risponde.'
    },
    modelLocal: 'Questo computer può eseguirne uno in locale: Impostazioni → Provider → Modelli locali.',
    capabilities: {
      title: 'Capacità',
      text: 'Skill, strumenti e plugin che Hermes può usare. Aggiungine altri qui.'
    },
    messaging: {
      title: 'Messaggistica',
      text: 'Raggiungi Hermes da Telegram, Slack, Discord e altri.'
    },
    rightPane: {
      title: 'Il pannello di lavoro',
      text: 'Apre file, terminale, revisione e il browser integrato sulla destra.'
    }
  },
  externalOpenFailed: {
    title: 'Impossibile aprire questo link',
    message: 'Nessun browser è registrato per aprire questo indirizzo. Copia il link e aprilo manualmente.',
    copyUrl: 'Copia link',
    close: 'Chiudi',
    missing: {
      title: 'File non trovato',
      message: 'Questo file non esiste: potrebbe essere stato eliminato o spostato, oppure si trova su un’altra macchina.'
    }
  },
  skillDeepLink: {
    destinationChanged: 'La destinazione è cambiata. Chiudi questa finestra e apri di nuovo il link di installazione.',
    installDescription: 'Questa skill sarà disponibile nelle nuove sessioni. Installa solo da fonti affidabili.',
    installTitle: name => `Installare “${name}”?`,
    installTo: 'Installa in',
    installed: 'Installata',
    installing: 'Installazione…',
    installComplete: name => `“${name}” installata`,
    source: 'Sorgente',
    thisComputer: 'Questo computer'
  },
} satisfies TranslationOverrides
