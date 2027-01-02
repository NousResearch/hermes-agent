// health: allow FILE_LINES -- locale data: translated copy for the usage-window plan UI (allowance gauges, multiplier/Free chips, the limit card), one key per string
import { defineFieldCopy } from '@/app/settings/field-copy'

import { deApproval } from './de_approval'
import { deBoot } from './de_boot'
import { deCatalog } from './de_catalog'
import { deClarify } from './de_clarify'
import { deCloudSignIn } from './de_cloud_sign_in'
import { deConnectorAccounts } from './de_connector_accounts'
import { deConnectorCard } from './de_connector_card'
import { deCronControl } from './de_cron_control'
import { deDesktopHalf } from './de_desktop_half'
import { deErrorCard } from './de_error_card'
import { deErrorCodes } from './de_error_codes'
import { deFirstRun } from './de_first_run'
import { deGatewayHost } from './de_gateway_host'
import { deInbox } from './de_inbox'
import { deLocalModels } from './de_local_models'
import { deMemoryLayers } from './de_memory_layers'
import { deModelMenu } from './de_model_menu'
import { deModelSettings } from './de_model_settings'
import { deNotices } from './de_notices'
import { deNotifications } from './de_notifications'
import { deOnboarding } from './de_onboarding'
import { dePersonalities } from './de_personalities'
import { dePluginPreviewAccess } from './de_plugin_preview_access'
import { dePluginUpdate } from './de_plugin_update'
import { dePluginUpdateAll } from './de_plugin_update_all'
import { dePreviewWeb } from './de_preview_web'
import { deProjects } from './de_projects'
import { dePromptCache } from './de_prompt_cache'
import { deReportExport } from './de_report_export'
import { deReviewContext } from './de_review_context'
import { deSharedMetrics } from './de_shared_metrics'
import { deThemePicker } from './de_theme_picker'
import { deUpdateChannel } from './de_update_channel'
import { deUpdateWait } from './de_update_wait'
import { deVersionHistory } from './de_version_history'
import { defineLocale, type TranslationOverrides } from './define-locale'
import { introDe } from './intro-de'
import { portalComposerCopy } from './portal-composer-copy'
import { simplifiedAgentsCopy } from './simplified-agents'

export const deOverrides = {
  catalog: {
    ...deCatalog,
    searchCategories: 'Kategorien suchen',
    noCategoryMatches: (query: string) => `Keine Kategorien entsprechen „${query}“.`,
    clearSearch: 'Suche löschen',
    showAllCategories: (count: number) => `Alle ${count} anzeigen`,
    relevance: 'Relevanz'
  },
  githubPrLink: {
    stateMerged: 'Gemergt',
    stateOpen: 'Offen',
    stateDraft: 'Entwurf',
    stateClosed: 'Geschlossen',
    branch: 'Branch',
    privateRepo: 'Privates Repository'
  },
  linearIssueLink: {
    stateTriage: 'Triage',
    stateBacklog: 'Backlog',
    stateUnstarted: 'Zu erledigen',
    stateStarted: 'In Bearbeitung',
    stateCompleted: 'Erledigt',
    stateCanceled: 'Abgebrochen',
    priorityUrgent: 'Dringend',
    priorityHigh: 'Hoch',
    priorityMedium: 'Mittel',
    priorityLow: 'Niedrig',
    priority: 'Priorität',
    assignee: 'Zuständig',
    labels: 'Labels'
  },
  simplifiedAgents: simplifiedAgentsCopy['de'],
  gatewayGroupOpen: {
    opening: 'Gruppenchat wird geöffnet…',
    lookupFailed: "Diese Gruppe konnte auf dem Gateway nicht gefunden werden. Versuche es erneut.",
    missing: 'Dieser Gruppenchat existiert nicht mehr.'
  },
  sharedMetrics: deSharedMetrics,
  inbox: deInbox,
  firstRun: deFirstRun,
  intro: introDe,
  connectors: deConnectorCard,
  connectorsPage: {
    title: 'Konnektoren',
    searchPlaceholder: (count: number) => `${count} Apps durchsuchen`,
    filterCategory: 'Kategorie',
    categoryAll: 'Alle Kategorien',
    uncategorised: 'Ohne Kategorie',
    residencyLocal: 'Auf diesem Gerät',
    segment: {
      all: 'Alle',
      available: 'Verfügbar',
      connected: 'Verbunden',
      off: 'Ausgeschaltet'
    },
    group: {
      connected: 'Verbunden',
      connectedNote: 'Fehlerhafte Verbindungen zuerst.',
      available: 'Verfügbar',
      off: 'Ausgeschaltet',
      offNote: 'Anmeldungen bleiben erhalten.'
    },
    card: {
      kindManaged: 'Verwaltet',
      kindCustom: 'MCP · Benutzerdefiniert',
      kindPlugin: (plugin: string) => `MCP · Plugin ${plugin}`,
      inCatalog: 'Im Hermes-Katalog',
      open: (name: string) => `${name} öffnen`,
      turnServerOn: (name: string) => `${name} einschalten`,
      turnServerOff: (name: string) => `${name} ausschalten`,
      state: {
        accessExpired: 'Zugriff abgelaufen',
        available: 'Verfügbar',
        connected: 'Verbunden',
        connecting: 'Verbindet',
        connectionUnknown: 'Status unbekannt',
        couldNotConnect: 'Verbindung fehlgeschlagen',
        offByYourOrganisation: 'Von Ihrer Organisation deaktiviert',
        offForYou: 'Für Sie deaktiviert',
        serverConnecting: 'Verbindet…',
        serverError: 'Fehler',
        serverNeedsAuth: 'Authentifizierung erforderlich',
        serverOff: 'Aus',
        serverOn: 'An',
        serverOnUnused: 'An, ungenutzt'
      },
      fact: {
        tools: (count: number) => `${count} Tool${count === 1 ? '' : 's'}`,
        toolsOff: (count: number) => `${count} Tool${count === 1 ? '' : 's'} aus`,
        toolsOn: (count: number) => `${count} Tool${count === 1 ? '' : 's'} an`,
        toolsSomeOn: (total: number, on: number) => `${total} Tools, ${on} an`
      },
      verb: {
        authenticate: 'Authentifizieren',
        connect: 'Verbinden',
        openLogs: 'Logs öffnen',
        reconnect: 'Neu verbinden',
        stopWaiting: 'Warten beenden',
        tryAgain: 'Erneut versuchen',
        turnBackOn: 'Wieder einschalten'
      },
      reason: {
        finishSignIn: 'Schließen Sie die Anmeldung in Ihrem Browser ab.',
        reconnect: 'Verbinden Sie sich neu, damit diese App weiter funktioniert.',
        serverError: 'Hermes konnte keine Verbindung zu diesem Server herstellen.',
        serverNeedsAuth: 'Melden Sie sich an, damit dieser Server antworten kann.'
      }
    },
    page: {
      loading: 'Katalog und Server auf diesem Computer werden gelesen',
      emptyTitle: 'Noch keine Apps. Fügen Sie einen Server auf diesem Computer hinzu, um loszulegen.',
      noMatchTitle: 'Keine passenden Apps',
      noMatchBody: 'Keine Treffer. Verweisen Sie Hermes auf Ihren eigenen MCP-Server, um ihn hinzuzufügen.',
      clearSearch: 'Suche löschen',
      hostedFailedTitle: 'Die gehosteten Apps sind nicht erreichbar.',
      hostedFailedBody:
        'Die Server auf diesem Computer sind nicht betroffen und laufen weiter. Nichts wurde ausgeschaltet.',
      retry: 'Erneut versuchen',
      matchesElsewhere: (count: number) => `${count} weitere${count === 1 ? 'r' : ''} Treffer in anderen Gruppen.`,
      showAllMatches: 'Alle Treffer anzeigen',
      segmentNoMatch: (segment: string) => `Kein Treffer in ${segment}, daher werden alle Treffer angezeigt.`,
      freeTierNote: 'Verbindungen bleiben auf diesem Computer, bis Sie sich anmelden.',
      signInLine: 'Melden Sie sich bei Nous an, um verwaltete Apps zu nutzen.',
      signIn: 'Anmelden',
      managedUnavailable: 'Verwaltete Apps sind für dieses Konto noch nicht verfügbar.',
      writeFailed: 'Diese Änderung wurde nicht gespeichert.',
      refreshFailed: 'Die Tool-Liste wurde nicht aktualisiert.',
      disconnectNoAccount:
        'Hermes hat hier kein Konto zum Trennen. Aktualisieren Sie die Seite und versuchen Sie es erneut.',
      disconnectRefused:
        'Nous kann diese Anmeldung gerade nicht entfernen. Schalten Sie die App stattdessen mit dem Schalter aus oder versuchen Sie es später erneut.'
    },
    add: {
      action: 'Eigenen hinzufügen',
      title: 'Mit einem benutzerdefinierten MCP verbinden',
      hint: 'ein neuer Eintrag in mcp.json auf diesem Gerät',
      pasteLabel: 'Befehl oder Snippet einfügen',
      pastePlaceholder: 'npx -y @modelcontextprotocol/server-filesystem /pfad/zum/ordner',
      pasteNoMatch: 'Hier ist kein Server erkennbar. Füllen Sie stattdessen die Felder unten aus.',
      name: 'Name',
      nameTaken: 'Dieser Name wird bereits verwendet.',
      type: 'Typ',
      typeStdio: 'STDIO',
      typeHttp: 'Streamable HTTP',
      command: 'Startbefehl',
      args: 'Argumente',
      addArg: '+ Argument hinzufügen',
      envVars: 'Umgebungsvariablen',
      addEnvVar: '+ Umgebungsvariable hinzufügen',
      passthrough: 'Durchreichen von Umgebungsvariablen',
      addPassthrough: '+ Variable hinzufügen',
      cwd: 'Arbeitsverzeichnis',
      url: 'URL',
      headers: 'Header',
      addHeader: '+ Header hinzufügen',
      auth: 'Authentifizierung',
      authNone: 'Keine',
      authOauth: 'OAuth',
      authBearer: 'Bearer-Token',
      keyPlaceholder: 'SCHLÜSSEL',
      valuePlaceholder: 'Wert',
      removeRow: 'Diese Zeile entfernen',
      editJson: 'mcp.json bearbeiten',
      saveFailed: 'Dieser Server wurde nicht gespeichert.'
    },
    dialog: {
      disconnect: 'Trennen',
      disconnectTitle: (name: string) => `${name} trennen?`,
      disconnectBody: 'Hermes handelt nicht mehr über dieses Konto. Sie können sich jederzeit wieder verbinden.',
      menuRefreshTools: 'Tools aktualisieren',
      moreActions: 'Weitere Aktionen',
      removeServerTitle: (name: string) => `${name} entfernen?`,
      removeServerBody: 'Der Eintrag wird aus mcp.json auf diesem Computer entfernt. Sonst wird nichts gelöscht.',
      appSwitch: (name: string) => `Hermes darf ${name} verwenden`,
      providedByPlugin: (plugin: string) => `Bereitgestellt vom Plugin ${plugin}`,
      openPlugins: 'Tab „Plugins“ öffnen',
      nousLine: 'Nous-Apps folgen Ihrem Konto, nicht dem Profil.',
      rulesReadOnly: 'Die Regeln können gerade nicht geändert werden.',
      rulesAppOff: (name: string) => `Schalten Sie ${name} ein, um die Tools zu ändern.`,
      rulesSignIn: 'Melden Sie sich an, um festzulegen, was Hermes hier darf.',
      orgNote: (count: number) => `Ihre Organisation hat ${count} Tool${count === 1 ? '' : 's'} deaktiviert.`,
      orgLink: 'Konnektor-Verwaltung öffnen',
      connectEnded: 'Die Anmeldung wurde nicht abgeschlossen.',
      connectOpenAgain: 'Link erneut öffnen',
      tokensPerCall: 'Tokens pro Aufruf',
      usesPerMonth: 'Nutzungen in 30 Tagen',
      advanced: 'Erweitert',
      advancedHint: 'der mcp.json-Eintrag und die Logs'
    },

    accounts: deConnectorAccounts,

    tools: {
      title: 'Tools',
      summaryTitle: (name: string) => `Was Hermes mit ${name} tun darf`,
      summaryPreviewTitle: (name: string) => `Was Hermes mit ${name} tun könnte, sobald Sie verbunden sind`,
      summaryCount: (count: number) => `${count} Tool${count === 1 ? '' : 's'}`,
      summaryAllTools: 'Alle Tools',
      summaryOther: 'Sonstige',
      allToolsSwitch: 'Alle Tools ein- oder ausschalten',
      summaryAllOn: 'alle an',
      summarySomeOn: (on: number, total: number) => `${on} von ${total} an`,
      summaryOff: 'aus',
      showAllTools: (count: number) => `Alle ${count} Tool${count === 1 ? '' : 's'} anzeigen`,
      showSummary: 'Zusammenfassung anzeigen',
      facetSwitch: (facet: string) => `${facet}-Tools ein- oder ausschalten`,
      moreHints: (count: number) => `+${count}`,
      staleSignIn: 'Melden Sie sich an, um die aktuelle Tool-Liste zu laden.',
      searchCountPlaceholder: (count: number) => `${count} Tools durchsuchen`,
      toolList: (name: string) => `${name}-Tools`,
      categorySelect: (count: number) => `${count} Kategorie${count === 1 ? '' : 'n'}`,
      showDeprecated: (count: number) => `${count} veraltete anzeigen`,
      hideDeprecated: (count: number) => `${count} veraltete ausblenden`,
      quickReadOnly: 'Nur lesen',
      quickNoDestructive: 'Destruktive ausschalten',
      quickEverythingOn: 'Alles an',
      lockedHint: 'von Ihrer Organisation deaktiviert',
      turnToolOn: (tool: string) => `${tool} einschalten`,
      turnToolOff: (tool: string) => `${tool} ausschalten`,
      showDetails: (tool: string) => `Anzeigen, was ${tool} tut`,
      hideDetails: (tool: string) => `Ausblenden, was ${tool} tut`,
      noMatch: 'Kein Tool passt zu diesen Filtern.',
      loading: 'Tool-Liste wird gelesen',
      unavailableLine: 'Tool-Liste nicht verfügbar.',
      needsAuthTitle: (name: string) => `Melden Sie sich bei ${name} an, um die Tools zu laden.`,
      needsAuthBody: 'Die Anmeldung bleibt auf diesem Computer. Nichts verlässt ihn.',
      retry: 'Erneut versuchen',
      goneTitle: (name: string) => `${name} ist nicht mehr im Katalog.`,
      goneBody:
        'Hermes kann ihn nicht mehr aufrufen. Die Zeile bleibt, bis Sie sie entfernen, damit nichts verschwindet.',
      remove: 'Entfernen',
      offTitle: (name: string) => `${name} ist aus.`,
      offBody: 'Schalten Sie ihn mit dem Schalter oben ein, um seine Tools zu laden.',
      signedOutTitle: 'Melden Sie sich bei Nous an, um die Tool-Liste zu laden.',
      signedOutBody: 'Ihre Server auf diesem Computer sind nicht betroffen.',
      conflictTitle: 'Jemand hat diese Regel geändert, während Sie sie bearbeitet haben.',
      conflictBody: (theyOff: number, theyOn: number) => {
        const they = [
          theyOff > 0 ? `${theyOff} Tool${theyOff === 1 ? '' : 's'} ausgeschaltet, die bei Ihnen an sind` : '',
          theyOn > 0 ? `${theyOn} Tool${theyOn === 1 ? '' : 's'} angelassen, die Sie ausgeschaltet haben` : ''
        ].filter(Boolean)

        return `${they.length > 0 ? `Die andere Person hat ${they.join(' und ')}. ` : ''}Ihre Änderungen bleiben auf dem Bildschirm; nichts wurde geschrieben.`
      },
      conflictReload: 'Deren Version neu laden',
      conflictSave: 'Deren Version überschreiben',
      saveFailed: 'Diese Tool-Regeln wurden nicht gespeichert.',
      footerDirty: (off: number, backOn: number) =>
        `${off} Tool${off === 1 ? '' : 's'} aus, ${backOn === 0 ? 'keines' : backOn} wieder an`,
      discard: 'Verwerfen',
      save: 'Änderungen speichern',
      saving: 'Wird gespeichert...'
    },
    vocabulary: {
      facetRead: {
        label: 'Lesen',
        long: 'Liest Daten aus dieser App. Ändert nichts.'
      },
      facetWrite: {
        label: 'Schreiben',
        long: 'Erstellt oder ändert etwas in dieser App.'
      },
      facetDestructive: {
        label: 'Destruktiv',
        long: 'Kann etwas in dieser App endgültig entfernen.'
      },
      facetUnclassified: {
        label: 'Unbekannte Wirkung',
        long: 'Die App hat nie angegeben, was dieses Tool tut.'
      },
      hintReadOnly: {
        label: 'Nur lesen',
        long: 'Das Tool gibt an, dass es nur liest.'
      },
      hintCreate: {
        label: 'Erstellt',
        long: 'Erstellt etwas Neues.'
      },
      hintUpdate: {
        label: 'Aktualisiert',
        long: 'Ändert etwas, das bereits existiert.'
      },
      hintDelete: {
        label: 'Löscht',
        long: 'Entfernt etwas.'
      },
      hintDestructive: {
        label: 'Destruktiv',
        long: 'Die Änderung lässt sich hier nicht rückgängig machen.'
      },
      hintIdempotent: {
        label: 'Wiederholbar',
        long: 'Zweimal ausgeführt bewirkt es dasselbe wie einmal.'
      },
      hintOpenWorld: {
        label: 'Extern',
        long: 'Greift auf etwas außerhalb dieser App zu.'
      }
    }
  },
  sessionImport: {
    title: 'Von einer anderen App fortfahren',
    subtitle: 'Holen Sie eine Konversation in Hermes und machen Sie dort weiter, wo Sie aufgehört haben.',
    action: 'Session importieren',
    readingFrom: 'Lesen von',
    connectedComputer: 'dem verbundenen Computer',
    destination: 'Importieren in',
    all: 'Alle',
    search: 'Geladene Sessions durchsuchen',
    scanning: 'Konversationen werden gesucht',
    scanError: 'Sessions konnten nicht gefunden werden',
    scanHelp:
      'Überprüfen Sie Ihre Backend-Verbindung und versuchen Sie es dann erneut. Ältere Backends benötigen eventuell ein Update.',
    empty: 'Keine Konversationen gefunden',
    emptyHelp: 'Claude Code- und Codex-Sessions auf diesem Backend werden hier angezeigt.',
    noMatches: 'Keine passenden Konversationen',
    searchHelp: 'Versuchen Sie es mit einem anderen Titel oder Ordner, oder laden Sie weitere Sessions.',
    skipped: 'Einige Protokolle waren leer, nicht lesbar oder zu groß für die Vorschau.',
    more: 'Weitere Sessions laden',
    messages: 'Nachrichten',
    choose: 'Eine Konversation, die sich lohnt',
    chooseHelp: 'Wählen Sie eine Session, um ihren Verlauf zu lesen, bevor Sie sie in Hermes übernehmen.',
    previewLoading: 'Vorschau wird geöffnet',
    previewError: 'Vorschau nicht verfügbar',
    previewHelp:
      'Die Quelle wurde möglicherweise verschoben oder geändert. Aktualisieren Sie die Liste und versuchen Sie es erneut.',
    previewLimit: 'Vorschau für bessere Lesbarkeit gekürzt. Die vollständige Konversation wird importiert.',
    you: 'Sie',
    snapshot: 'Diese Konversation ist bereits in Hermes. Öffnen Sie Ihre vorhandene Kopie, um weiterzumachen.',
    copyNotice:
      'Kopiert den Konversationstext. Quelldateien bleiben unverändert. Tool-Ausgaben und Überlegungen werden nicht übernommen.',
    importing: 'Importieren…',
    open: 'In Hermes öffnen',
    continue: 'In Hermes fortfahren',
    importError: 'Diese Konversation konnte nicht importiert werden.'
  },
  common: {
    apply: 'Übernehmen',
    back: 'Zurück',
    save: 'Speichern',
    saving: 'Speichern…',
    cancel: 'Abbrechen',
    change: 'Ändern',
    choose: 'Wählen',
    clear: 'Leeren',
    close: 'Schließen',
    collapse: 'Einklappen',
    confirm: 'Bestätigen',
    connect: 'Verbinden',
    connecting: 'Verbindung wird hergestellt…',
    continue: 'Weiter',
    bots: 'Bots',
    copied: 'Kopiert',
    copy: 'Kopieren',
    copyFailed: 'Kopieren fehlgeschlagen',
    delete: 'Löschen',
    docs: 'Doku',
    done: 'Fertig',
    error: 'Fehler',
    expand: 'Aufklappen',
    failed: 'Fehlgeschlagen',
    formatJson: 'JSON formatieren',
    free: 'Kostenlos',
    loading: 'Lädt…',
    notSet: 'Nicht gesetzt',
    refresh: 'Aktualisieren',
    remove: 'Entfernen',
    replace: 'Ersetzen',
    retry: 'Erneut versuchen',
    run: 'Ausführen',
    send: 'Senden',
    set: 'Setzen',
    skip: 'Überspringen',
    suggestions: 'Vorschläge',
    update: 'Aktualisieren',
    tryHint: term => `Versuchen Sie „${term}“`,
    on: 'An',
    off: 'Aus'
  },
  chatAgentChip: {
    hideAgentName: 'Agentennamen ausblenden',
    showAgentName: 'Agentennamen einblenden'
  },

  fileMenu: {
    revealFinder: 'Im Finder anzeigen',
    revealExplorer: 'Im Datei-Explorer anzeigen',
    revealFileManager: 'Enthaltenden Ordner öffnen',
    revealInSidebar: 'In Dateibaum anzeigen',
    copyPath: 'Pfad kopieren',
    copyRelativePath: 'Relativen Pfad kopieren',
    download: 'Herunterladen',
    downloadSaved: 'Gespeichert',
    downloadFailed: 'Download fehlgeschlagen',
    rename: 'Umbenennen…',
    delete: 'Löschen',
    renameTitle: 'Umbenennen',
    renameLabel: 'Neuer Name',
    deleteTitle: name => `„${name}“ löschen?`,
    deleteBody: 'Es wird in den Papierkorb verschoben – von dort können Sie es wiederherstellen.',
    pathCopied: 'Pfad kopiert',
    revealMissing: 'Dieser Ordner befindet sich nicht auf diesem Computer',
    revealUnavailable:
      'Dieser Pfad befindet sich nicht auf diesem Computer, sondern auf dem Backend-Rechner. Verwenden Sie „Im Dateibaum anzeigen“.'
  },
  boot: deBoot.boot,
  notifications: {
    region: 'Benachrichtigungen',
    providerAuth: {
      signInExpired: provider => `${provider}: Anmeldung abgelaufen. Bitte erneut anmelden.`
    },
    hide: 'Ausblenden',
    show: 'Anzeigen',
    more: count => `${count} weitere ${count === 1 ? 'Benachrichtigung' : 'Benachrichtigungen'}`,
    clearAll: 'Alle löschen',
    dismiss: 'Benachrichtigung schließen',
    details: 'Details',
    copyDetail: 'Detail kopieren',
    copyDetailFailed: 'Notification-Detail konnte nicht kopiert werden',
    backendOutOfDateTitle: 'Backend veraltet',
    backendOutOfDateMessage:
      'Ihr Hermes-Backend ist älter als dieser Desktop-Build und funktioniert möglicherweise nicht richtig. Aktualisieren Sie, um beide abzugleichen.',
    desktopOutOfDateTitle: 'Hermes-App veraltet',
    desktopOutOfDateMessage:
      'Diese Hermes-App ist älter als das verbundene Backend und funktioniert möglicherweise nicht richtig. Aktualisieren Sie die App, um beide abzugleichen.',
    updateDesktopApp: 'App aktualisieren',
    installMethodUnsupportedTitle: 'Nicht unterstützte Installationsmethode',
    updateHermes: 'Hermes aktualisieren',
    updateReadyTitle: 'Update bereit',
    updateReadyMessage: count => `${count} neue Änderung${count === 1 ? '' : 'en'} verfügbar.`,
    updateReadyMessageUnknown: 'Ein neues Update ist verfügbar.',
    seeWhatsNew: 'Neues ansehen',
    mcp: {
      needsAuthTitle: 'MCP-Server braucht erneute Authentifizierung',
      needsAuthMessage: name => `${name} MCP braucht erneute Authentifizierung.`,
      errorTitle: 'MCP-Server nicht erreichbar',
      errorMessage: name => `${name} MCP hat den Health-Check nicht bestanden.`,
      signIn: 'Anmelden',
      view: 'Anzeigen',
      disable: 'Deaktivieren',
      disabledMessage: name =>
        `${name} MCP deaktiviert. Sie können es jederzeit unter Fähigkeiten → MCP wieder aktivieren.`,
      disableFailed: name => `${name} MCP konnte nicht deaktiviert werden.`
    },
    configIssues: {
      title: 'Probleme in config.yaml',
      message: (count: number) => `Hermes hat ${count} ${count === 1 ? 'Problem' : 'Probleme'} in config.yaml gefunden. Diese Einstellungen werden bis zur Korrektur eventuell ignoriert.`
    },
    errors: {
      elevenLabsNeedsKey: 'ElevenLabs-STT braucht ELEVENLABS_API_KEY.',
      noSttProvider: 'Für diesen Agenten ist kein Speech-to-Text-Anbieter bereit. Wählen Sie einen unter Einstellungen → Stimme.',
      elevenLabsRejectedKey: 'ElevenLabs hat den API-Key abgelehnt (401).',
      diskFull: 'Festplatte voll – geben Sie Speicherplatz frei und versuchen Sie es dann erneut.',
      storageFailure:
        'Hermes konnte nicht in seinen Datenordner speichern. Öffnen Sie die Wartung, um das Problem zu prüfen und zu beheben.',
      gatewayAuthFailed: 'Gateway-Authentifizierung fehlgeschlagen – überprüfen Sie Ihren API_SERVER_KEY.',
      methodNotAllowed:
        'Das Desktop-Backend hat diese Anfrage abgelehnt (405 Method Not Allowed). Starten Sie Hermes Desktop neu.',
      microphonePermission: 'Die Mikrofonberechtigung wurde verweigert.',
      tooLarge: 'Die Fehlermeldung war zu groß, um sie anzuzeigen.',
      errorPage: (status: null | number) =>
        status === null
          ? 'Der Server hat einen Fehler zurückgegeben. Versuchen Sie es erneut.'
          : `Der Server hat einen Fehler zurückgegeben (${status}). Versuchen Sie es erneut.`,
      openaiRejectedApiKey:
        'OpenAI hat Ihren API-Key abgelehnt. Aktualisieren Sie ihn unter Einstellungen → Schlüssel und versuchen Sie es erneut.',
      openaiTtsNeedsKey: 'OpenAI-TTS braucht VOICE_TOOLS_OPENAI_KEY oder OPENAI_API_KEY.',
      codeSkewRestartRequired:
        'Dieses Backend läuft nach einem Update mit altem Code. Starten Sie es neu, um den neuen Code zu laden.',
      rpcOutOfSync: 'App und Backend laufen in unterschiedlichen Versionen. Aktualisieren Sie beide.',
      restartHermesFailed: 'Hermes konnte nicht neu gestartet werden',
      gatewayNoReply: 'Hermes braucht zu lange für eine Antwort. Vielleicht ist es ausgelastet; versuchen Sie es gleich noch einmal.',
      gatewayDisconnected: 'Die Verbindung zu Hermes ist abgebrochen. Sie wird automatisch wiederhergestellt; versuchen Sie es gleich noch einmal.',
      gatewayConnectionChanged: 'Hermes hat sich währenddessen neu verbunden. Versuchen Sie es erneut.',
      gatewayNotConnected: 'Hermes ist noch nicht verbunden. Versuchen Sie es gleich noch einmal.',
      gatewayUnreachable: 'Hermes ist nicht erreichbar. Prüfen Sie, ob es läuft, und versuchen Sie es dann erneut.',
      gatewayRestarting: 'Hermes startet neu. Versuchen Sie es gleich noch einmal.'
    },
    actions: {
      restartHermes: 'Hermes neu starten',
      openKeys: 'Schlüssel öffnen',
      openGateways: 'Gateways öffnen',
      openMaintenance: 'Wartung öffnen',
      undoArchive: 'Rückgängig'
    },
    voice: {
      configureSpeechToText: 'Richten Sie Speech-to-Text ein, um den Sprachmodus zu verwenden.',
      couldNotStartSession: 'Sprachsession konnte nicht gestartet werden',
      autoFallback: (engine, vendor, next) => `${engine} ist mit deinem ${vendor}-Konto nicht gestartet, daher nutzt Auto für diesen Anruf ${next}.`,
      authFallbackQuota: (engine, account, vendor) => `Dein ${account}-Sprachkontingent ist aufgebraucht, daher läuft dieser ${engine}-Anruf über deinen ${vendor}-API-Schlüssel (minutengenau abgerechnet).`,
      authFallbackRefused: (engine, account, vendor) => `Dein ${account}-Abo hat ${engine} abgelehnt, daher läuft dieser Anruf über deinen ${vendor}-API-Schlüssel (minutengenau abgerechnet).`,
      authFallbackToNous: (engine, account, vendor, fromKey) => (fromKey ? `Dein ${vendor}-API-Schlüssel konnte diesen ${engine}-Anruf nicht übernehmen, daher läuft er über deine Nous-Credits (sekundengenau abgerechnet).` : `Dein ${account}-Abo konnte diesen ${engine}-Anruf nicht übernehmen, daher läuft er über deine Nous-Credits (sekundengenau abgerechnet).`),
      subscriptionRefused: (engine, account, vendor, hasKey) => hasKey ? `${engine} konnte mit deinem ${account}-Abo nicht starten: Das Sprachkontingent ist aufgebraucht oder Sprache ist nicht enthalten. Stelle ${engine} auf deinen ${vendor}-API-Schlüssel um, um weiterzusprechen.` : `${engine} konnte mit deinem ${account}-Abo nicht starten: Das Sprachkontingent ist aufgebraucht oder Sprache ist nicht enthalten. Füge einen ${vendor}-API-Schlüssel hinzu, um weiterzusprechen.`,
      useApiKey: vendor => `${vendor}-API-Schlüssel nutzen`,
      microphoneAccessDenied: 'Mikrofonzugriff verweigert.',
      microphoneConstraintsUnsupported: 'Mikrofon-Einschränkungen werden von diesem Gerät nicht unterstützt.',
      microphoneFailed: 'Mikrofon fehlgeschlagen',
      microphoneInUse: 'Das Mikrofon wird bereits von einer anderen App verwendet.',
      microphoneNeedsHttps:
        'Das Mikrofon braucht eine sichere Verbindung. Öffne die Webapp über HTTPS oder über einen SSH-Tunnel zu 127.0.0.1, um es zu nutzen.',
      microphonePermissionDenied: 'Die Mikrofonberechtigung wurde verweigert.',
      microphoneBlockedByWindows: 'Windows blockiert das Mikrofon. Schalte Hermes Agent (oder Desktop-Apps) in den Windows-Einstellungen unter Datenschutz und Sicherheit > Mikrofon ein.',
      microphoneStartFailed: 'Mikrofonaufnahme konnte nicht gestartet werden.',
      microphoneUnsupported: 'Diese Laufzeitumgebung unterstützt keine Mikrofonaufnahme.',
      noMicrophone: 'Es wurde kein Mikrofon gefunden.',
      chosenMicrophoneMissing: name => `„${name}“ ist nicht angeschlossen. Dein Standardmikrofon wird verwendet.`,
      noSpeechDetected: 'Keine Sprache erkannt',
      playbackFailed: 'Sprachwiedergabe fehlgeschlagen',
      ackCode: 'Ich bin dran.',
      ackDefault: 'Einen Moment.',
      ackSteer: 'Alles klar, nehme ich mit auf.',
      ackWeb: 'Ich sehe gleich nach.',
      promptApproval: what => `Hermes möchte ${what}. Soll es weitermachen? Sag ja oder nein.`,
      promptChoices: list => `Deine Optionen: ${list}.`,
      promptNotChosen: 'Ich habe nichts ausgewählt.',
      fullAnswerInChat: 'Die vollständige Antwort steht im Chat.',
      progressCode: 'Ich bin noch dran und gehe die Details durch.',
      progressCodeLater: 'Ich arbeite noch und setze alles zusammen.',
      progressDefault: 'Ich arbeite noch daran.',
      progressDefaultLater: 'Ich bin noch dran, das dauert ein bisschen.',
      progressRead: 'Ich recherchiere noch und lese die Details.',
      progressReadLater: 'Ich lese noch und ziehe das Wichtigste heraus.',
      progressSearch: 'Ich recherchiere noch und gehe die Quellen durch.',
      progressSearchLater: 'Ich recherchiere noch und vergleiche, was ich gefunden habe.',
      speechFailed: p => `Antworten können nicht gesprochen werden: ${p} ist fehlgeschlagen. Antworten bleiben im Chat; prüfe Einstellungen > Stimme.`,
      speechKeyRejected: p => `Antworten können nicht gesprochen werden: ${p} hat den Schlüssel abgelehnt. Behebe das unter Einstellungen > Stimme.`,
      speechProviderUnknown: 'der Sprachanbieter',
      speechUnavailable: 'Antworten können nicht gesprochen werden: Für diesen Agenten ist keine Stimme eingerichtet. Antworten bleiben im Chat.',
      recordingFailed: 'Sprachaufnahme fehlgeschlagen',
      sayStopToEnd: phrase => `Sagen Sie „${phrase}“, um den Sprachchat zu beenden.`,
      transcriptionFailed: 'Sprachtranskription fehlgeschlagen',
      transcriptionUnavailable: 'Sprachtranskription ist noch nicht verfügbar.',
      tryRecordingAgain: 'Versuchen Sie die Aufnahme erneut.',
      unavailable: 'Sprache nicht verfügbar',
      liveEnded: 'Live-Sprach-Session beendet',
      liveEndedConnectionLost: 'Die Live-Sprach-Session hat die Verbindung verloren.',
      liveEndedClosed: 'Die Live-Sprach-Session wurde vom Dienst geschlossen.',
      liveEndedSessionLimit: 'Der Live-Sprachanruf hat das 10-Minuten-Limit des Dienstes erreicht.',
      liveCallAgain: 'Erneut anrufen',
      liveError: 'Live-Sprache',
      liveDelegationFailed: 'Anfrage konnte nicht an Hermes übergeben werden',
      liveUnavailable: reason =>
        `Live-Sprachchat ist nicht verfügbar: ${reason}. Stattdessen wird Sprache-zu-Text verwendet.`
    },
    native: {
      approvalTitle: 'Genehmigung erforderlich',
      approvalTitleNamed: session => `Freigabe erforderlich — ${session}`,
      approveAction: 'Genehmigen',
      rejectAction: 'Ablehnen',
      accessTitle: 'Ordnerzugriff erforderlich',
      accessTitleNamed: session => `Ordnerzugriff erforderlich — ${session}`,
      accessReadBody: folder => `Nur lesen: ${folder}`,
      accessReadWriteBody: folder => `Lesen und schreiben: ${folder}`,
      networkTitle: 'Website-Zugriff erforderlich',
      networkTitleNamed: session => `Website-Zugriff erforderlich — ${session}`,
      scheduleTitle: 'Hermes möchte einen Job planen',
      scheduleTitleNamed: session => `Hermes möchte einen Job planen — ${session}`,
      scheduleEditTitle: 'Hermes möchte einen geplanten Job ändern',
      scheduleEditTitleNamed: session => `Hermes möchte einen geplanten Job ändern — ${session}`,
      spendTitle: 'Hermes möchte ein kostenpflichtiges Video starten',
      spendTitleNamed: session => `Hermes möchte ein kostenpflichtiges Video starten — ${session}`,
      allowAction: 'Erlauben',
      denyAction: 'Ablehnen',
      inputTitle: 'Eingabe erforderlich',
      inputTitleNamed: session => `Eingabe erforderlich — ${session}`,
      inputBody: 'Hermes wartet auf Ihre Antwort.',
      turnDoneTitle: 'Hermes fertig',
      turnDoneBody: '',
      turnErrorTitle: 'Turn fehlgeschlagen',
      backgroundDoneTitle: 'Hintergrundaufgabe abgeschlossen',
      backgroundFailedTitle: 'Hintergrundaufgabe fehlgeschlagen',
      creditsTitle: 'Credits'
    }
  },
  ...deNotices,
  sendDiagnostics: {
    title: 'Diagnosedaten an Nous senden',
    privacyNotice:
      'Damit laden Sie ein Debug-Paket in den internen Nous-Speicher hoch (kein öffentliches Paste). Es enthält Systeminfos (Betriebssystem, Versionen, Provider, welche API-Keys konfiguriert sind – niemals die Keys selbst) sowie vollständige Agent-, Gateway- und Desktop-Logs (bis zu 512 KB je Datei), die sehr wahrscheinlich Gesprächsinhalte, Tool-Ausgaben und Dateipfade enthalten. Geheimnisse werden vor dem Upload geschwärzt. Das Paket ist nur für Nous-Mitarbeitende und freigeschaltete Discord-Moderatoren einsehbar und wird nach 14 Tagen automatisch gelöscht.',
    upload: 'Hochladen',
    uploading: 'Wird hochgeladen…',
    cancel: 'Abbrechen',
    close: 'Schließen',
    copyLink: 'Link kopieren',
    uploadIdFallback: id => `Kein Link zurückgegeben — zitiere die Upload-ID ${id} im Support`,
    doneTitle: 'Diagnosedaten gesendet',
    doneDescription:
      'Ihr Paket wurde privat hochgeladen. Teilen Sie den Link unten in Ihrem Support-Thread, damit das Team Ihre Logs sehen kann.',
    failedTitle: 'Hochladen fehlgeschlagen',
    failedHint:
      'Sie können auch `hermes debug share --nous` im Terminal ausführen oder `hermes debug share --local`, um den Bericht ohne Hochladen auszugeben.',
    handoffLead: 'Diskussion hier fortsetzen:',
    links: {
      github: 'GitHub Issues',
      portal: 'Nous-Portal-Support',
      discord: 'Discord'
    }
  },
  titlebar: {
    hideSidebar: 'Sidebar ausblenden',
    showSidebar: 'Sidebar einblenden',
    search: 'Suchen',
    searchTitle: 'Sessions, Ansichten und Aktionen durchsuchen',
    swapSidebarSides: 'Sidebar-Seiten tauschen',
    hideRightSidebar: 'Rechte Sidebar ausblenden',
    showRightSidebar: 'Rechte Sidebar einblenden',
    unreadSessions: count => (count === 1 ? '1 ungelesene Session' : `${count} ungelesene Sessions`),
    muteHaptics: 'Haptik stummschalten',
    unmuteHaptics: 'Haptik einschalten',
    openSettings: 'Einstellungen öffnen',
    openStarmap: 'Speicher-Graph öffnen',
    enterHud: 'HUD-Modus',
    exitHud: 'HUD-Modus beenden',
    resetHudLayout: 'HUD-Größe und -Position zurücksetzen',
    layoutEditor: 'Layout-Editor',
    layoutEditorTitle: mod => `Layout-Editor — ${mod}-Klick setzt das Layout zurück`
  },
  keybinds: {
    title: 'Tastaturkürzel',
    subtitle: open => `Klicken Sie auf ein Kürzel, um es neu zu belegen · ${open} öffnet dieses Panel erneut.`,
    search: 'Kürzel suchen…',
    rebind: 'Neu belegen',
    reset: 'Auf Standard zurücksetzen',
    resetAll: 'Alle zurücksetzen',
    pressKey: 'Taste drücken…',
    set: 'setzen',
    conflictWith: label => `Auch belegt mit „${label}“`,
    categories: {
      composer: 'Composer',
      profiles: 'Profile',
      session: 'Session',
      navigation: 'Navigation',
      view: 'Ansicht',
      editor: 'Dateieditor (feste Tasten)'
    },
    actions: {
      'keybinds.openPanel': 'Tastaturkürzel öffnen',
      'nav.commandPalette': 'Befehlspalette öffnen',
      'nav.commandCenter': 'Befehlszentrum öffnen',
      'nav.settings': 'Einstellungen öffnen',
      'nav.profiles': 'Profile öffnen',
      'nav.capabilities': 'Skills öffnen',
      'nav.messaging': 'Messaging öffnen',
      'nav.artifacts': 'Artefakte öffnen',
      'nav.cron': 'Geplante Jobs öffnen',
      'nav.agents': 'Agenten öffnen',
      'nav.back': 'Zurück',
      'nav.forward': 'Vorwärts',
      'session.new': 'Neue Session',
      'session.newTab': 'Neuer Session-Tab',
      'session.newWindow': 'Neues Fenster',
      'session.next': 'Nächste Session',
      'session.prev': 'Vorherige Session',
      'session.slot.1': 'Zu letzter Session 1 wechseln',
      'session.slot.2': 'Zu letzter Session 2 wechseln',
      'session.slot.3': 'Zu letzter Session 3 wechseln',
      'session.slot.4': 'Zu letzter Session 4 wechseln',
      'session.slot.5': 'Zu letzter Session 5 wechseln',
      'session.slot.6': 'Zu letzter Session 6 wechseln',
      'session.slot.7': 'Zu letzter Session 7 wechseln',
      'session.slot.8': 'Zu letzter Session 8 wechseln',
      'session.slot.9': 'Zu letzter Session 9 wechseln',
      'session.focusSearch': 'Sessions durchsuchen',
      'session.togglePin': 'Aktuelle Session anheften / lösen',
      'session.archive': 'Aktuelle Session archivieren',
      'session.undoArchive': 'Archivierung rückgängig machen',
      'workspace.newWorktree': 'Neues Worktree',
      'workspace.openFolder': 'Ordner als Projekt öffnen',
      'composer.focus': 'Composer fokussieren',
      'composer.modelPicker': 'Modellauswahl öffnen',
      'composer.voice': 'Sprachkonversation starten / stoppen',
      'composer.dictate': 'Diktat starten / stoppen',
      'composer.reasoningUp': 'Reasoning-Stufe erhöhen',
      'composer.reasoningDown': 'Reasoning-Stufe senken',
      'view.toggleSidebar': 'Session-Sidebar umschalten',
      'view.cycleSidebarGrouping': 'Session-Gruppierung wechseln',
      'view.toggleRightSidebar': 'Rechte Seitenleiste umschalten',
      'view.toggleReview': 'Review-Bereich umschalten',
      'view.toggleStatusbar': 'Statusleiste umschalten',
      'view.toggleTabStrip': 'Tabs umschalten',
      'view.toggleProfileRail': 'Profil-Leiste ein-/ausblenden',
      'view.toggleSimpleMode': 'Einfachen Modus umschalten',
      'view.showFiles': 'Dateibrowser anzeigen',
      'view.showBrowser': 'Browser umschalten',
      'view.toggleHud': 'HUD-Modus umschalten',
      'hud.snapToPointer': 'HUD zum Zeiger bewegen (global, während HUD offen ist)',
      'view.showTerminal': 'Terminal umschalten',
      'view.newTerminal': 'Neues Terminal',
      'view.nextTerminal': 'Nächstes Terminal',
      'view.prevTerminal': 'Vorheriges Terminal',
      'view.closeTerminal': 'Terminal schließen',
      'view.selectionToComposer': 'Auswahl an Composer senden',
      'view.terminalCopy': 'Terminal-Auswahl kopieren',
      'view.terminalPaste': 'In Terminal einfügen',
      'view.closeTab': 'Tab schließen',
      'view.reopenTab': 'Geschlossenen Tab wieder öffnen',
      'view.flipPanes': 'Sidebar-Seiten tauschen',
      'view.findInPage': 'Auf Seite suchen',
      'view.findNext': 'Nächsten Treffer suchen',
      'view.findPrevious': 'Vorherigen Treffer suchen',
      'view.editPreview': 'Datei in der Vorschau bearbeiten',
      'view.tabSlot.1': 'Zu Tab 1 wechseln',
      'view.tabSlot.2': 'Zu Tab 2 wechseln',
      'view.tabSlot.3': 'Zu Tab 3 wechseln',
      'view.tabSlot.4': 'Zu Tab 4 wechseln',
      'view.tabSlot.5': 'Zu Tab 5 wechseln',
      'view.tabSlot.6': 'Zu Tab 6 wechseln',
      'view.tabSlot.7': 'Zu Tab 7 wechseln',
      'view.tabSlot.8': 'Zu Tab 8 wechseln',
      'view.tabSlot.9': 'Zu Tab 9 wechseln',
      'appearance.toggleMode': 'Hell / dunkel umschalten',
      'profile.default': 'Zu Standardprofil wechseln',
      'profile.switch.1': 'Zu Profil 1 wechseln',
      'profile.switch.2': 'Zu Profil 2 wechseln',
      'profile.switch.3': 'Zu Profil 3 wechseln',
      'profile.switch.4': 'Zu Profil 4 wechseln',
      'profile.switch.5': 'Zu Profil 5 wechseln',
      'profile.switch.6': 'Zu Profil 6 wechseln',
      'profile.switch.7': 'Zu Profil 7 wechseln',
      'profile.switch.8': 'Zu Profil 8 wechseln',
      'profile.switch.9': 'Zu Profil 9 wechseln',
      'profile.switch.10': 'Zu Profil 10 wechseln',
      'profile.switch.11': 'Zu Profil 11 wechseln',
      'profile.switch.12': 'Zu Profil 12 wechseln',
      'profile.switch.13': 'Zu Profil 13 wechseln',
      'profile.switch.14': 'Zu Profil 14 wechseln',
      'profile.switch.15': 'Zu Profil 15 wechseln',
      'profile.switch.16': 'Zu Profil 16 wechseln',
      'profile.switch.17': 'Zu Profil 17 wechseln',
      'profile.switch.18': 'Zu Profil 18 wechseln',
      'profile.next': 'Nächstes Profil',
      'profile.prev': 'Vorheriges Profil',
      'profile.toggleAll': 'Alle-Profile-Ansicht umschalten',
      'profile.create': 'Profil erstellen',
      'agents.new': 'Neues Profil (Seite „Profile“)',
      'composer.send': 'Nachricht senden',
      'composer.newline': 'Neue Zeile einfügen',
      'composer.steer': 'Laufenden Turn steuern',
      'composer.queue': 'Nachricht in Warteschlange',
      'composer.sendQueued': 'Nächsten eingereihten Turn senden',
      'composer.mention': 'Dateien, Ordner, URLs referenzieren',
      'composer.slash': 'Slash-Befehlspalette',
      'composer.help': 'Schnellhilfe',
      'composer.history': 'Popover / Verlauf durchblättern',
      'composer.cancel': 'Popover schließen · Lauf abbrechen',
      'browser.reload': 'Browser-Seite: neu laden',
      'browser.hardReload': 'Browser-Seite: ohne Cache neu laden',
      'browser.address': 'Browser-Seite: zum Adressfeld',
      'browser.print': 'Browser-Seite: als PDF drucken',
      'editor.save': 'Datei speichern',
      'editor.comment': 'Zeilen ein-/auskommentieren',
      'editor.indent': 'Zeilen einrücken',
      'editor.outdent': 'Zeilen ausrücken',
      'editor.moveLine': 'Zeile nach oben / unten verschieben',
      'editor.deleteLine': 'Zeile löschen',
      'editor.undo': 'Rückgängig',
      'editor.redo': 'Wiederholen',
      'editor.cancel': 'Bearbeitung abbrechen'
    }
  },
  findInPage: {
    next: 'Nächster Treffer',
    previous: 'Vorheriger Treffer'
  },
  language: {
    label: 'Sprache',
    description: 'Wählen Sie die Sprache der Desktop-Oberfläche.',
    saving: 'Sprache wird gespeichert…',
    saveError: 'Sprachupdate fehlgeschlagen',
    switchTo: 'Sprache wechseln',
    searchPlaceholder: 'Sprachen suchen…',
    noResults: 'Keine Sprachen gefunden'
  },
  settings: {
    memoryLayers: deMemoryLayers,
    personalities: dePersonalities,
    subpages: {
      appearanceTheme: 'Design',
      appearanceTypography: 'Typografie',
      appearanceWindowLayout: 'Fenster & Layout',
      appearanceChatDisplay: 'Chat-Anzeige',
      appearancePet: 'Begleiter',
      appearanceGeneral: 'Allgemein',
      modelMain: 'Hauptmodell',
      modelAuxiliary: 'Hilfsmodelle',
      modelMoa: 'Mixture of Agents',
      modelFallbacks: 'Fallback-Modelle',
      chatBehavior: 'Verhalten',
      chatAttachments: 'Anhänge',
      workspaceProjects: 'Projekte & Erkennung',
      workspaceShell: 'Shell-Umgebung',
      workspaceFiles: 'Dateien & Ausführung',
      safetyApprovals: 'Freigaben',
      safetyPrivacy: 'Datenschutz & Netzwerk',
      safetyCheckpoints: 'Checkpoints',
      browserProfile: 'Browserprofil',
      browserNetwork: 'Lokale & private URLs',
      memoryPersistent: 'Dauerhaftes Gedächtnis',
      memoryContext: 'Kontext & Komprimierung',
      voiceConversation: 'Sprachunterhaltung',
      voiceTranscription: 'Sprache zu Text',
      voiceSpeech: 'Text zu Sprache',
      advancedRuntime: 'Agent-Limits',
      advancedTools: 'Tool-Zugriff',
      advancedTerminal: 'Terminal-Backend',
      advancedOutput: 'Ausgabelimits',
      advancedDelegation: 'Subagenten',
      advancedDesktop: 'Desktop & Start',
      gatewayConnection: 'Primäres Gateway',
      gatewayDevices: 'Gespeicherte Verbindungen',
      gatewayManagedUpdates: 'Remote-Updates',
      gatewayManagedUpdatesUnavailable:
        'Remote-Updates erfordern eine Desktop-Version mit Unterstützung für verwaltete SSH-Updates.',
      gatewayManagedUpdatesEmpty:
        'Fügen Sie unter „Gespeicherte Verbindungen“ eine SSH-Verbindung hinzu, um deren Updates hier zu verwalten.',
      keyboardShortcuts: 'Tastenbelegung',
      hudGesture: 'HUD-Geste',
      screenCapture: 'Bildschirmaufnahme',
      notificationAlerts: 'Desktop-Hinweise',
      notificationSounds: 'Töne',
      archivedSessions: 'Archiv & Aufbewahrung',
      defaultDirectory: 'Standard-Projektordner',
      vaultCredentials: 'Gespeicherte Zugangsdaten',
      vaultSources: 'Passwortmanager',
      appUpdates: 'Version & Updates',
      uninstall: 'Deinstallieren',
      billingOverview: 'Übersicht',
      billingPlans: 'Tarife'
    },
    closeSettings: 'Einstellungen schließen',
    exportConfig: 'Konfiguration exportieren',
    importConfig: 'Konfiguration importieren',
    resetToDefaults: 'Auf Standard zurücksetzen',
    resetConfirm: 'Alle Einstellungen auf Hermes-Standard zurücksetzen?',
    exportFailed: 'Export fehlgeschlagen',
    resetFailed: 'Zurücksetzen fehlgeschlagen',
    pluginPages: {
      blurb: 'Optionen installierter Plugins. Jedes Plugin hat eine eigene Seite, manche mit Unterseiten.',
      empty: 'Noch kein Plugin hat Einstellungen.',
      manage: 'Plugins verwalten',
      agentSettings: 'Agent-Einstellungen',
      pageCount: (n: number) => (n === 1 ? '1 Seite' : `${n} Seiten`),
      missing: 'Dieses Plugin hat keine Einstellungsseite. Es ist eventuell deaktiviert oder deinstalliert.'
    },
    nav: {
      providers: 'Anbieter',
      providerAccounts: 'Konten',
      providerApiKeys: 'API-Schlüssel',
      providerCustomEndpoints: 'Benutzerdefinierte Endpunkte',
      providerLocalModels: 'Lokale Modelle',
      gateway: 'Gateways',
      apiKeys: 'Tools & Schlüssel',
      keybinds: 'Tastaturkürzel',
      keysTools: 'Tools',
      keysSettings: 'Einstellungen',
      keysCustom: 'Eigene',
      mcp: 'MCP',
      archivedChats: 'Archivierte Chats',
      sessions: 'Sessions',
      usage: 'Nutzung',
      system: 'System',
      backup: 'Sicherung & Übertragung',
      backupOnly: 'Sicherung',
      about: 'Über',
      billing: 'Abrechnung',
      notifications: 'Benachrichtigungen',
      vault: 'Passwörter & Logins'
    },
    plugins: {
      title: 'Desktop-Plugins',
      openFolder: 'Ordner für Desktop-Plugins öffnen',
      rescan: 'Erneut scannen',
      reveal: 'Im Dateimanager anzeigen',
      failed: 'fehlgeschlagen',
      kinds: {
        bundled: 'gebündelt',
        disk: 'auf Datenträger',
        runtime: 'Laufzeit'
      },
      installModal: {
        runInBackground: 'Im Hintergrund ausführen',
        installFromGit: 'Von Git installieren',
        reviewRepository: 'Repository prüfen',
        repoPlaceholder: 'https://github.com/owner/repo',
        title: 'Plugin installieren',
        description: 'Prüfen Sie, was dieses Repository enthält, bevor Sie etwas installieren.',
        repoLabel: 'Repository',
        includesHeading: 'Dieses Paket enthält',
        agentLabel: 'Agent-Plugin',
        desktopLabel: 'Desktop-UI',
        profileLabel: 'Für Profil installieren',
        agentTargetLocal: (profile, dir) => `Wird in das Backend ${profile} installiert (${dir})`,
        agentTargetRemote: profile => `Installiert in das verbundene ${profile}-Backend`,
        toolsConnected: n => (n === 1 ? '1 Tool verbunden' : `${n} Tools verbunden`),
        skillsReady: names => (names.length === 1 ? `Skill ${names[0]} bereit` : `${names.length} Skills bereit`),
        nextChat: 'weitere Tools in Ihrem nächsten Chat verfügbar',
        serverNotConnected: (server, reason) =>
          `MCP-Server ${server} ist nicht verbunden${reason ? `: ${reason}` : '.'}`,
        missingEnvAction: 'Einrichten',
        alreadyInstalled: name => `${name} ist bereits installiert.`,
        desktopTarget: 'Installiert in den lokalen Desktop-Plugins-Ordner dieser App',
        desktopTargetFromPackage: 'Aus dem Paket oben in diese App geladen — gleich für jedes Profil',
        desktopOnlyNote: 'Nur-Desktop-Pakete installieren kein Backend-Agent-Plugin.',
        insecureWarning:
          'Diese URL verwendet ein unsicheres oder lokales Schema. Für Produktionsinstallationen bevorzuge https:// oder git@.',
        securityIntro:
          'Installieren Sie nur aus Quellen, denen Sie vertrauen – prüfen Sie das Repository unten, wenn Sie sehen möchten, was hinzugefügt wird.',
        sourceHeading: 'Quellcode',
        viewRepository: 'Repository ansehen',
        viewPluginFiles: 'Plugin-Dateien ansehen',
        enableAgent: 'Agent-Plugin nach der Installation aktivieren',
        forceReinstall: 'Neuinstallation erzwingen (ersetzen, falls bereits installiert)',
        pinToCommit: 'An Commit binden (optional)',
        pinToCommitPlaceholder: 'Vollständiger 40-stelliger Commit-SHA',
        pinToCommitHint:
          'Alle, die diesen SHA installieren, bekommen denselben Code; das Plugin lehnt danach Updates ab, bis es neu gepinnt wird. Leer lassen für den neuesten Commit.',
        pinToCommitInvalid:
          'Muss ein vollständiger 40-stelliger Commit-SHA sein (Branches und Tags werden nicht akzeptiert).',
        install: 'Installieren',
        installing: 'Wird installiert…',
        probing: 'Repository wird untersucht…',
        probeUnavailable: 'Die Plugin-Untersuchung ist in dieser Umgebung nicht verfügbar.',
        desktopUnavailable: 'Die Desktop-Plugin-Installation ist in dieser Umgebung nicht verfügbar.',
        selectComponent: 'Wählen Sie mindestens eine Komponente zur Installation aus.',
        agentSuccess: name => `Agent-Plugin ${name} installiert`,
        desktopSuccess: name => `Desktop-Plugin ${name} installiert`,
        agentFailed: 'Installation des Agent-Plugins fehlgeschlagen',
        installUncertain:
          'Hermes wartet nicht mehr auf das Installationsergebnis, aber das Plugin wird möglicherweise noch installiert. Schließe dieses Fenster und aktualisiere die Pluginliste, bevor du die Installation erneut startest.',
        desktopFailed: 'Installation des Desktop-Plugins fehlgeschlagen',
        missingEnv: (name, vars) =>
          `${name} ist installiert, benötigt aber einen Schlüssel, um zu funktionieren: ${vars}. Fügen Sie ihn jetzt hinzu, sonst schlagen die Tools des Plugins fehl.`,
        verified: 'Verifiziert',
        unverified: 'Nicht verifiziert',
        reviewedByNous: 'Von Nous geprüft.',
        installsAndEnables: profile => `Wird für ${profile} installiert und sofort eingeschaltet.`,
        installsOnly: profile => `Wird für ${profile} installiert.`,
        advanced: 'Erweitert',
        versionLabel: 'Version',
        reviewedPin: sha => (sha ? `Geprüfter Pin ${sha}` : 'Geprüfter Pin'),
        latestCommit: 'Neuester Commit',
        sourceMoved: sha =>
          sha
            ? `Das Repository hat sich seit deiner Prüfung geändert. Prüfe die neue Version (Commit ${sha}), bevor du sie installierst.`
            : 'Das Repository hat sich seit deiner Prüfung geändert. Die neue Version wird gelesen…',
        legacyBackendConfirm:
          'Dieses Backend ist älter als diese App und kann nicht garantieren, dass genau die geprüfte Version installiert wird: Hat sich das Repository seitdem geändert, wird stattdessen die neuere Version installiert. Aktualisiere das Backend, um diese Garantie zu bekommen.',
        installAnyway: 'Trotzdem installieren',
        partialInstall: sha =>
          sha
            ? `Das Plugin ist nur teilweise installiert: Der Agent-Teil ist mit Commit ${sha} installiert, der Desktop-Teil konnte nicht folgen, weil sich das Repository seit deiner Prüfung geändert hat. Aktiviere unter „Erweitert“ die erzwungene Neuinstallation, um beide Teile durch die angezeigte Version zu ersetzen, oder brich ab, um nur den Agent-Teil zu behalten.`
            : 'Das Plugin ist nur teilweise installiert: Der Agent-Teil ist installiert, der Desktop-Teil konnte nicht folgen, weil sich das Repository seit deiner Prüfung geändert hat. Aktiviere unter „Erweitert“ die erzwungene Neuinstallation, um beide Teile durch die angezeigte Version zu ersetzen, oder brich ab, um nur den Agent-Teil zu behalten.',
        nothingToInstall: 'Dieses Paket hat hier nichts zu installieren.'
      }
    },
    vault: {
      title: 'Passwörter & Logins',
      blurb:
        'Sagen Sie „melde mich bei GitHub an“, und der Agent meldet Sie an. Beim ersten Mal auf einer Anmeldeseite fragt er Sie direkt dort nach dem Login; danach läuft es einfach. Passwörter sind auf diesem Rechner verschlüsselt und werden direkt in die Seite eingetragen – das Modell sieht sie nie.',
      count: n => `${n} gespeichert`,
      loadFailed: 'Gespeicherte Einträge konnten nicht geladen werden',
      empty: 'Noch nichts gespeichert',
      emptyDesc:
        'Sie müssen hier nichts eintragen. Bitten Sie den Agenten, sich bei einer Seite anzumelden – er fragt Sie dann einmal direkt dort nach dem Login. Über „Hinzufügen“ können Sie einen Eintrag auch vorab anlegen.',
      add: 'Hinzufügen',
      addTitle: 'Login, Karte oder Adresse hinzufügen',
      addDescription: 'Verschlüsselt auf diesem Rechner gespeichert. Der Agent sieht das Passwort nie.',
      added: 'Gespeichert.',
      adding: 'Wird gespeichert…',
      addConfirm: 'Speichern',
      kindField: 'Art',
      kinds: {
        login: 'Login',
        payment: 'Zahlungskarte',
        address: 'Adresse'
      },
      labelField: 'Bezeichnung',
      labelPlaceholder: 'z. B. GitHub Firma',
      labelRequired: 'Eine Bezeichnung ist erforderlich.',
      originField: 'Ursprung der Seite',
      originPlaceholder: 'https://github.com',
      originPlaceholderCheckout: 'https://shop.example.com',
      originInvalid: 'Geben Sie eine gültige URL wie https://example.com ein.',
      identifierTypeField: 'Art der Kennung',
      identifierTypes: {
        email: 'E-Mail',
        phone: 'Telefon',
        username: 'Benutzername'
      },
      identifierField: 'Kennung',
      identifierShown: identifier => identifier,
      passwordField: 'Passwort',
      loginFieldsRequired: 'Kennung und Passwort sind erforderlich.',
      cardNumberField: 'Kartennummer',
      cardNameField: 'Name auf der Karte',
      expMonthField: 'Ablaufmonat',
      expYearField: 'Ablaufjahr',
      cvcField: 'CVC',
      postalField: 'Postleitzahl',
      addressLine1Field: 'Adresszeile 1',
      addressLine2Field: 'Adresszeile 2',
      cityField: 'Stadt',
      stateField: 'Bundesland / Region',
      countryField: 'Land',
      optional: '(optional)',
      createdOn: date => `Hinzugefügt am ${date}`,
      deleteAction: 'Gespeicherten Eintrag entfernen',
      editAction: 'Gespeicherten Eintrag bearbeiten',
      editTitle: 'Gespeicherten Eintrag bearbeiten',
      editDescription:
        'Gespeicherte Geheimnisse werden nie wieder angezeigt. Lassen Sie ein geheimes Feld leer, um den gespeicherten Wert zu behalten.',
      editConfirm: 'Änderungen speichern',
      saving: 'Wird gespeichert…',
      updated: 'Gespeicherter Eintrag aktualisiert',
      keepSecretPlaceholder: 'Leer lassen zum Beibehalten',
      editOutdated: 'Dieser Eintrag wurde geändert. Schließe ihn und öffne ihn erneut, um die aktuelle Version zu bearbeiten.',
      editUnsupported:
        'Diese Hermes-Version kann gespeicherte Einträge noch nicht bearbeiten. Aktualisieren Sie Hermes oder löschen Sie den Eintrag und fügen Sie ihn neu hinzu.',
      otpField: 'Authentifizierungsschlüssel',
      otpPlaceholder: 'Base32-Geheimnis oder otpauth://-Link',
      otpHint:
        'Der „Einrichtungsschlüssel", den die Seite beim Aktivieren von 2FA anzeigt. Ist er gespeichert, erzeugt Hermes die Codes selbst.',
      twoFactorBadge: '2FA automatisch',
      deleteTitle: 'Diesen Eintrag löschen?',
      deleteDescription: label => `„${label}" wird entfernt. Das kann nicht rückgängig gemacht werden.`,
      deleteConfirm: 'Löschen',
      sources: {
        title: 'Passwortmanager',
        blurb:
          'Installierte Passwortmanager werden automatisch erkannt. Der Agent bittet Sie, einen zu entsperren, wenn er zum ersten Mal einen Login daraus braucht (einmal pro Session); nur ein Session-Token bleibt im Speicher, und der Agent sieht weder Ihr Master-Passwort noch einen Login.',
        toggleFailed: 'Passwortmanager konnte nicht geändert werden',
        notInstalled: name =>
          `Nicht erkannt. Installieren Sie das ${name}-Kommandozeilenwerkzeug und melden Sie sich dort an; Hermes erkennt es automatisch.`,
        disabledDesc: 'Erkannt, aber für Hermes ausgeschaltet.',
        lockedDesc:
          'Erkannt. Der Agent bittet Sie, ihn zu entsperren, wenn er einen Login braucht – oder entsperren Sie ihn jetzt.',
        unlockedDesc:
          'Bleibt entsperrt, bis Sie „Sperren“ wählen oder Hermes beendet wird. So behalten geplante Aufgaben und Chats Zugriff. Interaktive 1Password-Sitzungen können früher ablaufen.',
        statusLocked: 'Gesperrt',
        statusNotDetected: 'Nicht erkannt',
        statusOff: 'Aus',
        statusUnlocked: 'Entsperrt',
        unlock: 'Entsperren',
        unlocking: 'Wird entsperrt…',
        lock: 'Sperren',
        unlocked: name => `${name} ist für diese Session entsperrt.`,
        unlockTitle: name => `${name} entsperren`,
        unlockDescription:
          'Geben Sie Ihr Master-Passwort ein. Es geht an den Passwortmanager auf diesem Rechner und wird danach verworfen – es wird nie gespeichert, protokolliert oder dem Agenten gezeigt.',
        masterPasswordPlaceholder: 'Master-Passwort'
      }
    },
    notifications: deNotifications,
    sections: {
      model: 'Modell',
      chat: 'Chat',
      appearance: 'Darstellung',
      workspace: 'Arbeitsbereich',
      safety: 'Sicherheit',
      memory: 'Speicher & Kontext',
      voice: 'Sprache',
      advanced: 'Erweitert'
    },
    searchPlaceholder: {
      about: 'Über Hermes Desktop',
      config: 'Einstellungen durchsuchen…',
      gateway: 'Gateway-Verbindung…',
      keys: 'API-Schlüssel durchsuchen…',
      mcp: 'MCP-Server durchsuchen…',
      sessions: 'Archivierte Sessions durchsuchen…'
    },
    modeOptions: {
      light: {
        label: 'Hell',
        description: 'Helle Desktop-Oberflächen'
      },
      dark: {
        label: 'Dunkel',
        description: 'Arbeitsbereich mit geringer Blendung'
      },
      system: {
        label: 'Automatisch',
        description: 'Der Darstellung des Systems folgen'
      }
    },
    appearance: {
      redesign: {
        toolViewTitle: 'Tool-Aufrufe',
        toolViewDesc: 'Einfach blendet rohe Tool-Payloads aus; Technisch zeigt die vollständige Ein-/Ausgabe.',
        product: 'Einfach',
        introSplashTitle: 'Willkommensbildschirm',
        embedsTitle: 'Link-Vorschauen'
      },
      chatTextScaleTitle: 'Chat-Textgröße',
      chatTextScaleDesc:
        'Skaliert Unterhaltungstext und Nachrichteneingabe relativ zur UI-Skalierung. Seitenleisten und Bedienelemente behalten ihre Größe.',
      title: 'Darstellung',
      intro: 'Nur für Desktop. Modus ist die Helligkeit; Theme ist Farbpalette und Chat-Design.',
      colorMode: 'Farbmodus',
      colorModeDesc: 'Wählen Sie einen festen Modus oder lassen Sie Hermes Ihrer Systemeinstellung folgen.',
      toolViewTitle: 'Tool-Aufruf-Anzeige',
      toolViewDesc: 'Produkt versteckt rohe Tool-Payloads; Technisch zeigt vollständige Ein-/Ausgabe.',
      hideCodeDiffsTitle: 'Code-Diffs ausblenden',
      hideCodeDiffsDesc:
        'Dateiänderungen als Tool-Zeilen mit Anzahl hinzugefügter/entfernter Zeilen anzeigen, ohne den Code.',
      hideThreadTimelineTitle: 'Zeitleistenbalken ausblenden',
      hideThreadTimelineDesc: 'Blendet die Navigationsbalken am rechten Rand jeder Unterhaltung aus.',
      reasoningCollapsedTitle: 'Gedanken standardmäßig einklappen',
      reasoningCollapsedDesc: 'Gestreamte Gedankengänge verfügbar halten, ohne sie aufzuklappen, bis Sie sie öffnen.',
      turnWorkFoldTitle: 'Beendete Turns in einer Zeile zusammenklappen',
      turnWorkFoldDesc:
        'Wenn ein Turn endet, werden seine Werkzeugzeilen und die Notizen dazwischen zu einer Zeile „Gearbeitet“ zusammengeklappt. Aus lassen, um das Arbeitsprotokoll in der Unterhaltung zu behalten.',
      uiScaleTitle: 'UI-Skalierung',
      uiScaleDesc: (percent: number) =>
        `Skaliert Text und Bedienelemente in der gesamten App. Cmd/Ctrl mit +, - und 0 funktioniert ebenfalls. Aktuell: ${percent}%.`,
      sessionDensityTitle: 'Dichte der Session-Liste',
      sessionDensityDesc: 'Wählen Sie, wie viel Kontext unter den Session-Titeln in der Seitenleiste erscheint.',
      sessionDensityCompact: 'Kompakt',
      sessionDensityComfortable: 'Komfortabel',
      sessionDensityDetailed: 'Detailreich',
      tabStripTitle: 'Tab-Leiste',
      tabStripDesc:
        'Zeigt Tabs über einer Zone. Blendet sie automatisch aus, wenn eine Zone nur einen einzelnen Bereich enthält.',
      tabStripAuto: 'Automatisch',
      tabStripAlways: 'Immer',
      tabStripNever: 'Nie',
      appActionsTitle: 'App-Aktionen',
      appActionsDesc:
        'Wo Einstellungen, Layout und HUD in der Titelleiste sitzen. Rechts lässt Platz für Tabs auf der linken Seite.',
      appActionsLeft: 'Links',
      appActionsRight: 'Rechts',
      terminalFontTitle: 'Terminalschrift',
      terminalFontDesc:
        'Wählen Sie eine installierte Schrift für Desktop-Terminals. Nerd Fonts rendern Powerlevel10k- und Shell-Icons; lassen Sie das Feld leer, um das gebündelte JetBrains Mono zu verwenden.',
      terminalFontPlaceholder: 'MesloLGS NF oder ein CSS-Font-Stack',
      terminalFontPreview: 'Glyph-Vorschau',
      terminalFontReset: 'Standard verwenden',
      chatFontTitle: 'Chat-Schrift',
      chatFontDesc:
        'Wählen Sie eine installierte Schrift für den Chat und den Rest der App. Praktisch für Lesbarkeitsschriften wie OpenDyslexic; lassen Sie das Feld leer, um die Schrift des Themes zu verwenden.',
      chatFontPlaceholder: 'OpenDyslexic oder ein CSS-Font-Stack',
      chatFontPreview: 'Vorschau',
      chatFontSample: 'Franz jagt im komplett verwahrlosten Taxi quer durch Bayern. 0123456789',
      chatFontReset: 'Theme-Schrift verwenden',
      translucencyTitle: 'Fenster-Transluzenz',
      translucencyDesc:
        'Sehen Sie Ihren Desktop durch das ganze Fenster hindurch, einschließlich Text. Für hell und dunkel separat abgestimmt.',
      translucencyGlassDesc:
        'Mattglas: Der Desktop scheint als weicher Blur durch, während der Text scharf bleibt. Für hell und dunkel separat abgestimmt.',
      translucencyModeClear: 'Klar',
      translucencyModeGlass: 'Glas',
      translucencyTintTitle: 'Tönung',
      translucencyFadeTitle: 'Verblassen',
      translucencyFrostTitle: 'Frost',
      translucencyFrost: {
        'under-window': 'Tief',
        popover: 'Weich',
        titlebar: 'Hell',
        header: 'Glanz'
      },
      translucencyScopeTitle: 'Bereich',
      translucencyScope: {
        window: 'Ganzes Fenster',
        sidebar: 'Nur Seitenleiste'
      },
      backdropTitle: 'Chat-Hintergrund',
      backdropDesc: 'Das zarte Statuenbild hinter der Konversation.',
      edgeHoverRevealTitle: 'Versteckte Seitenleisten beim Hover am Rand einblenden',
      edgeHoverRevealDesc: 'Beim Zeigen auf einen Fensterrand gleitet eine ausgeblendete Seitenleiste oder Dateien-Leiste ein. Ausgeschaltet bleiben sie zu, bis du die Schaltfläche oder Tastenkombination verwendest.',
      composerAutopredictTitle: 'Automatische Vorschläge im Eingabefeld',
      composerAutopredictDesc:
        'Beim Tippen Ergänzungen aus früheren Prompts und Vorschläge für die nächste Nachricht als blassen Text anzeigen.',
      userBubbleTitle: 'Nachrichten-Blase',
      userBubbleDesc:
        'Wie durchsichtig Ihre eigenen Nachrichten sind. Bei 0 deckend; bei 100 bleibt nur die Kontur übrig.',
      textDirectionTitle: 'Textrichtung',
      textDirectionDesc:
        'Legt die Schreibrichtung von Chatnachrichten und Eingabefeld fest. Auto richtet sich nach dem ersten Buchstaben jedes Absatzes; wählen Sie eine Richtung, wenn gemischter Text falsch ausgerichtet ist. Code bleibt immer linksläufig.',
      textDirection: { auto: 'Auto', rtl: 'Rechts nach links', ltr: 'Links nach rechts' },
      introSplashTitle: 'Intro-Splash',
      introSplashDesc: 'Das Logo und der Prompt, die bei einem leeren Chat angezeigt werden.',
      modelPricingTitle: 'Modellpreise',
      modelPricingDesc: 'Eingabe-, Ausgabe- und Cache-Lesepreise pro Million Tokens in der Modellauswahl anzeigen.',
      reactionsTitle: 'Nachrichten-Reaktionen',
      reactionsDesc:
        'Emoji-Tapbacks im iMessage-Stil – reagieren Sie auf Nachrichten, und Hermes kann auf Ihre reagieren.',
      tipsTitle: 'In-App-Tipps',
      tipsDesc:
        'Eine kleine Blase, die auf einen Teil der App zeigt und gelegentlich im Leerlauf sowie von Hermes erscheint, wenn es hilft. Beim Schließen wird sie für immer ausgeblendet.',
      tipsReset: (count: number) => `${count} geschlossene ${count === 1 ? 'Blase' : 'Blasen'} zurückholen`,
      toursTitle: 'Geführte Touren',
      toursDesc:
        'Lassen Sie sich von Hermes durch die App führen – der Bildschirm wird abgedunkelt und jeder Schritt hervorgehoben.',
      composerPopoutTitle: 'Schwebender Composer',
      composerPopoutDesc:
        'Erlaubt, den Composer aus seiner Ablage herauszuziehen. Wenn aus, bleibt er unten angedockt.',
      fileBrowserTitle: 'Dateibrowser',
      fileBrowserDesc:
        'Zeigt den Dateibrowser neben dem Chat, wenn ein Arbeitsbereich geöffnet ist. Der Schalter in der Titelleiste ändert diese Einstellung ebenfalls.',
      vibeHeartsTitle: 'Vibe-Herzen',
      vibeHeartsDesc:
        'Schwebende Herzen, wenn Sie danke, ilu, guter Bot sagen oder ein Herz senden. Unabhängig von den Nachrichten-Reaktionen oben.',
      embedsTitle: 'Inline-Embeds',
      embedsDesc:
        'Reichhaltige Vorschauen werden von Drittanbieter-Sites geladen (YouTube, X, …). „Fragen“ zeigt einen Platzhalter, bis Sie jede einzelne erlauben; „Immer“ lädt sie automatisch; „Aus“ belässt einfache Links.',
      embedsAsk: 'Fragen',
      embedsAlways: 'Immer',
      embedsOff: 'Aus',
      embedsReset: (count: number) => `${count} erlaubte ${count === 1 ? 'Aktivität' : 'Aktivitäten'} zurücksetzen`,
      resumeLastSessionTitle: 'Letzten Chat beim Start wieder öffnen',
      resumeLastSessionDesc:
        'Wenn aktiviert, öffnet die App beim Kaltstart Ihren letzten Chat wieder. Schalten Sie es aus, um immer mit einem frischen Chat zu starten.',
      product: 'Produkt',
      productDesc: 'Menschlich verständliche Tool-Aktivität mit knappen Zusammenfassungen.',
      technical: 'Technisch',
      technicalDesc: 'Rohe Tool-Argumente/-Ergebnisse und Low-Level-Details einbeziehen.',
      themeTitle: 'Theme',
      themeDesc: 'Nur Desktop-Paletten. Der gewählte Modus wird oben drauf angewendet.',
      themeSearchPlaceholder: 'Ihre Themes oder den VS Code Marketplace durchsuchen…',
      themeProfileNote: profile => `Für das Profil ${profile} gespeichert — jedes Profil behält sein eigenes Theme.`,
      installTitle: 'Aus VS Code installieren',
      installDesc:
        'Fügen Sie eine Marketplace-Erweiterungs-ID ein (z. B. dracula-theme.theme-dracula), um ihr Farbschema in eine Desktop-Palette umzuwandeln.',
      installPlaceholder: 'publisher.extension',
      installButton: 'Installieren',
      installing: 'Wird installiert…',
      installError: 'Dieses Theme konnte nicht installiert werden.',
      installed: name => `„${name}“ installiert.`,
      removeTheme: 'Theme entfernen',
      importedBadge: 'Importiert',
      pet: {
        title: 'Haustier',
        intro:
          'Adoptieren Sie ein animiertes Petdex-Maskottchen, das über der App schwebt und darauf reagiert, was Hermes gerade tut – es rennt, während Tools laufen, feiert bei Erfolg und schmollt bei Fehlern.',
        restartHint:
          'Haustiere erfordern einen kurzen Neustart – die laufende App wurde gestartet, bevor diese Funktion hinzugefügt wurde. Schließen Sie Hermes, öffnen Sie es erneut und kehren Sie dann hierher zurück.',
        scaleTitle: 'Größe',
        scaleDesc: 'Ändert die Größe des schwebenden Maskottchens. Wirkt überall sofort.',
        roamTitle: 'Herumstreifen',
        roamDesc: 'Das Haustier wandert im Leerlauf selbstständig durch das Fenster.',
        chooseTitle: 'Haustier auswählen',
        chooseDesc: 'Auswählen installiert eines (falls nötig) und macht es aktiv.',
        searchPlaceholder: 'Haustiere suchen…',
        unreachable:
          'Die Petdex-Galerie konnte nicht erreicht werden. Prüfen Sie Ihre Verbindung und öffnen Sie diese Seite erneut.',
        noMatch: query => `Keine Haustiere passen zu „${query}“.`,
        installedTag: 'installiert',
        generatedTag: 'Generiert',
        countCapped: (cap, total) => `${cap} von ${total} angezeigt – tippen Sie, um die Auswahl einzugrenzen.`,
        count: n => `${n} Haustier${n === 1 ? '' : 'er'}.`,
        uninstall: name => `${name} deinstallieren`,
        delete: name => `${name} löschen`,
        deleteTitle: name => `${name} löschen?`,
        deleteBody: 'Das löscht das Haustier endgültig — es kann nicht neu installiert werden.',
        deleteConfirm: 'Löschen',
        rename: name => `${name} umbenennen`,
        renameTitle: 'Haustier umbenennen',
        renamePlaceholder: 'Geben Sie Ihrem Haustier einen Namen',
        renameSave: 'Speichern',
        exportPet: name => `${name} exportieren`,
        adoptFailed: slug => `„${slug}“ konnte nicht adoptiert werden`,
        uninstallFailed: slug => `„${slug}“ konnte nicht deinstalliert werden`,
        renameFailed: slug => `„${slug}“ konnte nicht umbenannt werden`,
        exportFailed: slug => `„${slug}“ konnte nicht exportiert werden`,
        noneAvailable: 'Aktuell sind keine Haustiere verfügbar, die eingeschaltet werden können.',
        turnOnFailed: 'Das Haustier konnte nicht eingeschaltet werden.',
        turnOffFailed: 'Das Haustier konnte nicht ausgeschaltet werden.'
      }
    },
    fieldLabels: defineFieldCopy({
      'voice.clientDirect': 'Sprachanbieter direkt aufrufen',
      'stt.streaming': 'Live-Transkription',
      'stt.openai.streamingModel': 'OpenAI-Modell für Live-Transkription',
      'stt.xai.model': 'xAI-STT-Modell',
      'stt.deepinfra.model': 'DeepInfra-STT-Modell',
      model: 'Standardmodell',
      modelContextLength: 'Kontextfenster',
      fallbackProviders: 'Fallback-Modelle',
      toolsets: 'Aktivierte Toolsets',
      timezone: 'Zeitzone',
      display: {
        personality: 'Persönlichkeit',
        showReasoning: 'Denkblöcke'
      },
      desktop: {
        repoScanEnabled: 'Automatische Repository-Erkennung',
        repoScanRoots: 'Repository-Erkennungs-Wurzeln',
        repoScanExcludePaths: 'Ausgeschlossene Repository-Pfade'
      },
      agent: {
        maxTurns: 'Maximale Agent-Schritte',
        imageInputMode: 'Bildanhänge',
        apiMaxRetries: 'API-Wiederholungen',
        serviceTier: 'Service-Stufe',
        toolUseEnforcement: 'Tool-Nutzungs-Durchsetzung'
      },
      terminal: {
        cwd: 'Arbeitsverzeichnis',
        backend: 'Ausführungs-Backend',
        timeout: 'Befehls-Timeout',
        persistentShell: 'Persistente Shell',
        envPassthrough: 'Umgebungsvariablen-Durchreichung',
        dockerImage: 'Docker-Image',
        singularityImage: 'Singularity-Image',
        modalImage: 'Modal-Image',
        daytonaImage: 'Daytona-Image'
      },
      fileReadMaxChars: 'Datei-Lesegrenze',
      toolOutput: {
        maxBytes: 'Terminal-Ausgabelimit',
        maxLines: 'Datei-Seitenlimit',
        maxLineLength: 'Zeilenlängenlimit'
      },
      codeExecution: { mode: 'Code-Ausführungsmodus' },
      approvals: {
        mode: 'Genehmigungsmodus',
        timeout: 'Genehmigungs-Timeout',
        mcpReloadConfirm: 'MCP-Neuladen bestätigen'
      },
      commandAllowlist: 'Befehls-Whitelist',
      security: {
        redactSecrets: 'Geheimnisse schwärzen',
        allowPrivateUrls: 'Private URLs erlauben'
      },
      browser: {
        allowPrivateUrls: 'Private Browser-URLs',
        autoLocalForPrivateUrls: 'Lokaler Browser für private URLs',
        useRealProfile: 'Mein echtes Browser-Profil verwenden'
      },
      checkpoints: {
        enabled: 'Datei-Checkpoints',
        maxSnapshots: 'Checkpoint-Limit'
      },
      voice: {
        instructions: 'Sprachanweisungen',
        conciseResponses: 'Kurze gesprochene Antworten',
        maxRecordingSeconds: 'Maximale Aufnahmelänge',
        autoTts: 'Antworten vorlesen',
        voiceChatMode: 'Anrufart',
        gptLive: {
          model: 'GPT-Live-Modell',
          voice: 'GPT-Live-Stimme',
          instructions: 'GPT-Live-Persona'
        },
        greeting: 'Beim Verbinden begrüßen',
        grokLive: {
          model: 'Grok Voice-Modell',
          voice: 'Grok Voice-Stimme',
          instructions: 'Grok Voice-Persona'
        },
        elevenlabsLive: {
          model: 'ElevenLabs Realtime-Modell',
          voice: 'ElevenLabs Realtime-Stimme',
          instructions: 'ElevenLabs Realtime-Persona'
        },
        geminiLive: {
          model: 'Gemini-Live-Modell',
          voice: 'Gemini-Live-Stimme',
          instructions: 'Gemini-Live-Persona',
          googleSearch: 'Gemini-Live Google-Suche',
          turnDetection: 'Gemini-Live Sprecherkennung'
        }
      },
      stt: {
        language: 'Gesprochene Sprache',
        enabled: 'Spracherkennung',
        echoTranscripts: 'Transkripte wiedergeben',
        provider: 'Spracherkennungs-Anbieter',
        local: {
          model: 'Lokales Transkriptionsmodell',
          language: 'Transkriptionssprache'
        },
        openai: {
          model: 'OpenAI-STT-Modell'
        },
        groq: {
          model: 'Groq-STT-Modell'
        },
        mistral: {
          model: 'Mistral-STT-Modell'
        },
        elevenlabs: {
          modelId: 'ElevenLabs-STT-Modell',
          languageCode: 'ElevenLabs-Sprache',
          tagAudioEvents: 'Audio-Ereignisse markieren',
          diarize: 'Sprecher-Diarisierung'
        }
      },
      tts: {
        provider: 'Text-zu-Sprache-Anbieter',
        edge: {
          voice: 'Edge-Stimme'
        },
        openai: {
          model: 'OpenAI-TTS-Modell',
          voice: 'OpenAI-Stimme'
        },
        elevenlabs: {
          voiceId: 'ElevenLabs-Stimme',
          modelId: 'ElevenLabs-Modell'
        },
        xai: {
          voiceId: 'xAI (Grok) Stimme',
          language: 'xAI-Sprache',
          speed: 'xAI-Wiedergabegeschwindigkeit',
          autoSpeechTags: 'xAI automatische Sprach-Tags',
          optimizeStreamingLatency: 'xAI Streaming-Latenz-Optimierung',
          sampleRate: 'xAI-Abtastrate',
          bitRate: 'xAI-Bitrate'
        },
        minimax: {
          model: 'MiniMax-TTS-Modell',
          voiceId: 'MiniMax-Stimme'
        },
        mistral: {
          model: 'Mistral-TTS-Modell',
          voiceId: 'Mistral-Stimme'
        },
        gemini: {
          model: 'Gemini-TTS-Modell',
          voice: 'Gemini-Stimme'
        },
        neutts: {
          model: 'NeuTTS-Modell',
          device: 'NeuTTS-Gerät'
        },
        kittentts: {
          model: 'KittenTTS-Modell',
          voice: 'KittenTTS-Stimme'
        },
        piper: {
          voice: 'Piper-Stimme'
        },
        deepinfra: {
          model: 'DeepInfra-TTS-Modell',
          voice: 'DeepInfra-Stimme'
        }
      },
      memory: {
        memoryEnabled: 'Persistentes Gedächtnis',
        userProfileEnabled: 'Benutzerprofil',
        memoryCharLimit: 'Gedächtnis-Budget',
        userCharLimit: 'Profil-Budget',
        provider: 'Gedächtnis-Anbieter'
      },
      context: {
        engine: 'Kontext-Engine'
      },
      compression: {
        enabled: 'Auto-Kompression',
        threshold: 'Kompression-Schwelle',
        codexGpt55Autoraise: 'Automatische Codex-Komprimierungsanhebung',
        targetRatio: 'Kompression-Ziel',
        protectLastN: 'Geschützte letzte Nachrichten'
      },
      auxiliary: {
        compression: {
          timeout: 'Timeout des Komprimierungsmodells (s)'
        }
      },
      delegation: {
        model: 'Subagent-Modell',
        provider: 'Subagent-Anbieter',
        maxIterations: 'Subagent-Rundenlimit',
        maxConcurrentChildren: 'Parallele Subagenten',
        childTimeoutSeconds: 'Subagent-Timeout',
        reasoningEffort: 'Subagent-Denkanstrengung'
      },
      updates: {
        nonInteractiveLocalChanges: 'Lokale Änderungen bei In-App-Update'
      }
    }),
    fieldDescriptions: defineFieldCopy({
      'voice.clientDirect':
        'Ist die App mit einem entfernten Rechner verbunden, ruft sie die Sprache-zu-Text- und Text-zu-Sprache-Anbieter selbst mit dessen Einstellungen und Schlüssel auf, statt das Audio über den Rechner zu leiten. Aus: Alles Audio läuft über den Rechner.',
      'stt.streaming':
        'Zeigt Text, während du sprichst (OpenAI, xAI, ElevenLabs). Bei einem Fehler wird die Aufnahme verwendet.',
      model: 'Wird für neue Chats verwendet, sofern Sie im Composer kein anderes Modell wählen.',
      modelContextLength: 'Auf 0 lassen, um das erkannte Kontextfenster des gewählten Modells zu verwenden.',
      fallbackProviders: 'Backup-Anbieter:Modell-Einträge, die versucht werden, wenn das Standardmodell fehlschlägt.',
      display: {
        personality: 'Standard-Assistentenstil für neue Sessions.',
        showReasoning: 'Denkabschnitte anzeigen, wenn das Backend sie liefert.'
      },
      desktop: {
        repoScanEnabled: 'Lokale Ordner nach Git-Repositories durchsuchen, die in Projekten angezeigt werden.',
        repoScanRoots: 'Zu durchsuchende Ordner. Leer lassen, um Ihr Home-Verzeichnis zu durchsuchen.',
        repoScanExcludePaths: 'Ordner und deren Unterordner, die bei der Repository-Erkennung übersprungen werden.'
      },
      timezone: 'IANA-Zeitzonenkennung. Leer verwendet die Systemzeitzone.',
      browser: {
        useRealProfile:
          'Lokales Browsen nutzt Ihre echten Anmeldungen. Hermes kopiert das Profil Ihres Standardbrowsers (Cookies, Anmeldungen, Einstellungen) in einen verwalteten Schnappschuss und steuert ihn mit seinem gebündelten Chromium – Ihr Live-Profil wird nie direkt geöffnet, und die Kopie wird bei jedem Lauf daraus aktualisiert. Erlaubt dem Agenten außerdem, auf Anfrage eine lokale Session mit echtem Profil zu öffnen, selbst wenn ein Cloud-Browser-Backend konfiguriert ist. Nur Chromium-Browser (Chrome, Edge, Brave, Brave Origin, Chromium) werden unterstützt; ein Nicht-Chromium-Standard schlägt mit einer klaren Meldung fehl. Standardmäßig aus.'
      },
      agent: {
        imageInputMode: 'Steuert, wie Bildanhänge an das Modell gesendet werden.',
        maxTurns: 'Obergrenze für Tool-Aufruf-Runden, bevor Hermes einen Lauf stoppt.'
      },
      terminal: {
        cwd: 'Standard-Projektordner für Tool- und Terminal-Arbeit.',
        persistentShell: 'Shell-Zustand zwischen Befehlen beibehalten, wenn das Backend es unterstützt.',
        envPassthrough: 'Umgebungsvariablen, die in die Tool-Ausführung durchgereicht werden.',
        dockerImage: 'Container-Image, das verwendet wird, wenn das Ausführungs-Backend Docker ist.',
        singularityImage: 'Image, das verwendet wird, wenn das Ausführungs-Backend Singularity ist.',
        modalImage: 'Image, das verwendet wird, wenn das Ausführungs-Backend Modal ist.',
        daytonaImage: 'Image, das verwendet wird, wenn das Ausführungs-Backend Daytona ist.'
      },
      codeExecution: {
        mode: 'Wie streng die Code-Ausführung auf das aktuelle Projekt begrenzt ist.'
      },
      fileReadMaxChars: 'Maximale Zeichenzahl, die Hermes aus einer Dateianfrage lesen kann.',
      approvals: {
        mode: 'Wie Hermes Befehle behandelt, die eine explizite Genehmigung benötigen.',
        timeout: 'Wie lange Genehmigungsaufforderungen warten, bevor sie ablaufen.'
      },
      security: {
        redactSecrets: 'Erkannte Geheimnisse nach Möglichkeit aus modellsichtbarem Inhalt ausblenden.'
      },
      checkpoints: {
        enabled: 'Rollback-Schnappschüsse vor Dateibearbeitungen erstellen.'
      },
      memory: {
        memoryEnabled: 'Dauerhafte Erinnerungen speichern, die zukünftigen Sessions helfen können.',
        userProfileEnabled: 'Ein kompaktes Profil der Benutzerpräferenzen pflegen.',
        memoryCharLimit: 'Was Hermes sich über seine Arbeit und Ihre Umgebung notiert. In Zeichen gezählt.',
        userCharLimit: 'Was Hermes über Sie weiß. In Zeichen gezählt.'
      },
      context: {
        engine: 'Strategie zur Verwaltung langer Gespräche nahe der Kontextgrenze.'
      },
      compression: {
        enabled: 'Älteren Kontext zusammenfassen, wenn Gespräche groß werden.',
        codexGpt55Autoraise: 'Komprimierung bei unterstützten ChatGPT-Codex-OAuth-Modellen auf 85 % anheben.'
      },
      auxiliary: {
        compression: {
          timeout:
            'Sekunden, die pro Aufruf auf das Hilfsmodell für Komprimierung gewartet wird (Standard 120). Für langsame lokale Modelle erhöhen.'
        }
      },
      voice: {
        instructions: 'Wie Hermes in jedem Sprachgespräch mit Ihnen reden soll, in Ihren eigenen Worten (Sprache, Detailgrad, Aussprache). Wird mit jedem gesprochenen Zug gesendet und der GPT-Live-Persona hinzugefügt; getippte Nachrichten sehen sie nie.',
        conciseResponses: 'Bittet um wenige kurze, sprechbare Sätze (keine Tabellen oder Codeblöcke), wenn die Antwort vorgelesen wird. Ausschalten, um Diktat wie getippte Eingabe zu behandeln.',
        autoTts: 'Assistentenantworten automatisch vorlesen.',
        voiceChatMode:
          'chained: Sprache zu Text → Hermes → Text zu Sprache mit den Anbietern unten. gpt-live: Ein Vollduplex-Sprachmodell von OpenAI hört zu und spricht und übergibt jede echte Anfrage an Hermes – das von Ihnen gewählte Modell antwortet mit allen Tools. Läuft über deine ChatGPT-Anmeldung oder einen OpenAI-API-Schlüssel (die Sprachschicht kostet dann 0,05 $ pro Minute); die Konten unten legen fest, was genutzt wird. Unter Auto läuft gpt-live zuerst über die Anmeldung, dann über den Schlüssel und zuletzt über dein Nous-Guthaben (Nous-Konto mit bezahltem Zugang, sekundengenau abgerechnet), auch wenn die anderen den Anruf nicht übernehmen können.',
        gptLive: {
          model:
            'OpenAI-Live-Sprachmodell. Leer lassen, um mit Nous-Guthaben gpt-live-1.2 und mit einem OpenAI-API-Schlüssel gpt-live-1.1 zu nutzen; eine ChatGPT-Anmeldung nutzt immer ihr eigenes Modell. gpt-live-1 ist veraltet.',
          voice: 'Stimme für den GPT-Live-Modus. Eigene Stimm-IDs werden akzeptiert.',
          instructions:
            'Zusätzliche Sätze für die Live-Sprachpersona (Ton, Tempo, Sprache). Hermes behält seinen eigenen System-Prompt.'
        },
        greeting: 'Die Live-Stimme sagt ein kurzes Hallo („Hey, was kann ich tun?“), sobald ein Anruf verbunden ist.',
        grokLive: {
          model: 'xAI-Echtzeit-Sprachmodell für Vollduplex-Sprachchat.',
          voice: 'Stimme für den Grok Voice-Modus.',
          instructions: 'Zusätzliche Sätze für die Grok Voice-Persona (Ton, Tempo, Sprache). Hermes behält seinen eigenen Systemprompt.'
        },
        elevenlabsLive: {
          model: 'ElevenLabs-Realtime-Modell: Mini ist am schnellsten und günstigsten, Max denkt vor der Antwort nach.',
          voice: 'Stimme für den ElevenLabs-Realtime-Modus (ein ElevenLabs-Realtime-Stimmenname).',
          instructions: 'Zusätzliche Sätze für die ElevenLabs-Persona (Ton, Tempo, Sprache). Hermes behält seinen eigenen Systemprompt.'
        },
        geminiLive: {
          model: 'Natives Gemini-Live-Audiomodell für den Vollduplex-Sprachchat.',
          voice: 'Stimme für den Gemini-Live-Modus.',
          instructions:
            'Zusätzliche Sätze für die Gemini-Live-Sprachpersona (Ton, Tempo, Sprache). Hermes behält seinen eigenen System-Prompt.',
          googleSearch: 'Erlaubt Gemini Live, schnelle gesprochene Antworten mit der Google-Suche zu fundieren.',
          turnDetection: 'Empfindlichkeit der Sprachaktivitätserkennung für Gemini-Live-Beiträge.'
        }
      },
      tts: {
        xai: {
          voiceId: 'xAI-Stimm-ID (z. B. eve) oder eine benutzerdefinierte Stimm-ID.',
          language: 'Sprachcode (z. B. en, pt-BR) oder „auto“ für automatische Erkennung.',
          speed: 'Wiedergabegeschwindigkeit. 0,7 = langsamer, 1,0 = normal, 1,5 = schneller.',
          autoSpeechTags:
            'Ein LLM expressive Audio-Tags ([laughing], [sighs]) vor der Synthese in das Skript einfügen lassen.',
          optimizeStreamingLatency: 'Latenz- vs. Qualitäts-Abwägung. 0 = beste Qualität, 2 = niedrigste Latenz.',
          sampleRate: 'Audio-Abtastrate in Hz. Höher = bessere Qualität, größere Dateien.',
          bitRate: 'MP3-Bitrate in bps. Gilt nur, wenn der Codec mp3 ist.'
        },
        neutts: {
          device: 'Lokales Inferenzgerät für NeuTTS.'
        }
      },
      stt: {
        language: 'Die Sprache, die Sie sprechen; wird jedem Transkriptionsanbieter als Hinweis gesendet (en, es, …). Leer lassen für automatische Erkennung.',
        enabled: 'Lokale oder anbieterbasierte Sprachtranskription aktivieren.',
        echoTranscripts: 'Das rohe 🎙️-Transkript von Sprachnachrichten zurück in den Chat posten.',
        elevenlabs: {
          languageCode: 'Optionaler ISO-639-3-Sprachcode. Leer lässt ElevenLabs automatisch erkennen.'
        }
      },
      updates: {
        nonInteractiveLocalChanges:
          'Wenn Hermes sich aus der App selbst aktualisiert (ohne Terminal-Aufforderung), lokale Quellcode-Änderungen behalten (stash) oder verwerfen (discard). Terminal-Updates fragen immer nach.'
      }
    }),
    uninstallSection: {
      dangerZone: 'Gefahrenzone',
      checkingInstalled: 'Installierte Komponenten werden geprüft…',
      uninstallHermes: 'Hermes deinstallieren',
      chooseHowMuch:
        'Wählen Sie, wie viel entfernt werden soll. Die App wird zum Abschluss geschlossen; Sie können das Installationsprogramm jederzeit erneut öffnen, um zurückzukehren.',
      confirmUninstall: 'Deinstallation bestätigen',
      confirmBody: what => `Dadurch wird Folgendes entfernt: ${what}. Dies kann nicht rückgängig gemacht werden.`,
      appLabel: 'App:',
      couldNotStart: 'Die Deinstallation konnte nicht gestartet werden.',
      uninstalling: 'Wird deinstalliert…',
      yesUninstall: 'Ja, deinstallieren',
      options: {
        gui: {
          title: 'Nur die Chat-Oberfläche deinstallieren',
          description:
            'Entfernt diese Desktop-App. Der Hermes-Agent, Ihre Konfiguration und Ihre Chats bleiben erhalten.',
          consequence: 'die Desktop-Chat-Oberfläche (diese App und ihre Daten)'
        },
        lite: {
          title: 'Oberfläche + Agent deinstallieren, Daten behalten',
          description:
            'Entfernt die App und den Hermes-Agent, behält aber Konfiguration, Chats und Geheimnisse für eine spätere Neuinstallation.',
          consequence:
            'die Chat-Oberfläche und den Hermes-Agent (Konfiguration, Chats und Geheimnisse bleiben erhalten)'
        },
        full: {
          title: 'Alles deinstallieren',
          description:
            'Entfernt die App, den Agent und alle Benutzerdaten – Konfiguration, Chats, geplante Jobs, Geheimnisse, Logs.',
          consequence:
            'ALLES – die Chat-Oberfläche, den Hermes-Agent sowie Ihre gesamte Konfiguration, Chats, Geheimnisse und Logs'
        }
      }
    },
    customEndpoints: {
      active: 'Aktiv',
      apiKeySet: 'API-Schlüssel gesetzt',
      use: 'Verwenden',
      editTitle: 'Endpunkt bearbeiten',
      addTitle: 'Endpunkt hinzufügen',
      fields: {
        name: 'Name',
        providerId: 'Anbieter-ID',
        endpointUrl: 'Endpunkt-URL',
        defaultModel: 'Standardmodell',
        context: 'Kontext',
        apiKey: 'API-Schlüssel',
        apiKeyNewPlaceholder: 'Leer lassen, um den aktuellen Schlüssel zu behalten',
        apiKeyPlaceholder: 'Optional',
        useNewChats: 'Für neue Chats verwenden',
        discoverModels: 'Modelle ermitteln'
      },
      test: 'Testen',
      save: 'Speichern',
      newEndpoint: 'Neuer Endpunkt',
      apiMode: 'API-Modus',
      autoDetect: 'Automatisch erkennen',
      couldNotLoad: 'Benutzerdefinierte Endpunkte konnten nicht geladen werden',
      endpointSaved: 'Benutzerdefinierter Endpunkt gespeichert.',
      saveFailed: 'Speichern fehlgeschlagen',
      endpointReachable: 'Der Endpunkt ist erreichbar.',
      endpointReachableTransport: transport => `Der Endpunkt ist erreichbar (${transport}-Route bedient).`,
      endpointReachableModels: (reachable, count) => `${reachable} ${count} Modell${count === 1 ? '' : 'e'} gefunden.`,
      endpointValidationFailed: 'Die Validierung des Endpunkts ist fehlgeschlagen.',
      validationFailed: 'Validierung fehlgeschlagen',
      activationFailed: 'Aktivierung fehlgeschlagen',
      deleteConfirm: name => `${name} löschen?`,
      deleteFailed: 'Löschen fehlgeschlagen',
      title: 'Eigene Endpunkte',
      deleteEndpoint: 'Endpunkt löschen',
      emptyDescription:
        'Jeder Agent hat eigene benutzerdefinierte Endpunkte. Fügen Sie unten einen OpenAI-kompatiblen Endpunkt hinzu.',
      emptyTitle: 'Keine eigenen Endpunkte',
      namePlaceholder: 'Axet Proxy',
      contextPlaceholder: 'Automatisch'
    },
    computerUse: {
      accessibility: 'Bedienungshilfen',
      screenRecording: 'Bildschirmaufnahme',
      driverHealth: 'Treiberstatus'
    },
    about: {
      updates: 'Updates',
      channel: deUpdateChannel,
      prestageTitle: 'Updates im Hintergrund vorbereiten',
      prestageDesc: 'App-Updates herunterladen und vorbereiten, während Hermes läuft, damit der Neustart nur Sekunden dauert.',
      prestageFailed: 'Hintergrund-Update-Einstellung konnte nicht gespeichert werden'
    },
    config: {
      minimizeToTrayTitle: 'In den Infobereich minimieren',
      minimizeToTrayDesc:
        'Beim Minimieren von Fenstern oder Schließen des Hauptfensters werden diese im Infobereich (Menüleiste unter macOS) ausgeblendet und Hermes läuft weiter. Beenden Sie über „Hermes beenden“ im Infobereich-Menü oder mit Cmd+Q. Standardmäßig aus; gilt nur für dieses Gerät.',
      minimizeToTrayUnavailable:
        'Der Infobereich ist nicht verfügbar. Fenster werden normal minimiert und geschlossen. Schalten Sie die Option aus und wieder ein, um es erneut zu versuchen.',
      none: 'Keine',
      noneParen: '(keine)',
      builtinEngine: 'Eingebaut',
      builtinOnly: 'Nur eingebaut',
      notSet: 'Nicht festgelegt',
      commaSeparated: 'durch Komma getrennte Werte',
      searchPlaceholder: 'Suchen…',
      noResults: 'Keine Ergebnisse gefunden',
      systemDefault: 'Systemstandard',
      loading: 'Hermes-Konfiguration wird geladen...',
      emptyTitle: 'Nichts zu konfigurieren',
      emptyDesc: 'Dieser Bereich hat keine einstellbaren Optionen.',
      failedLoad: 'Einstellungen konnten nicht geladen werden',
      autosaveFailed: 'Autospeichern fehlgeschlagen',
      imported: 'Konfiguration importiert',
      invalidJson: 'Ungültige Konfigurations-JSON',
      toolsetsWipeConfirm:
        'Alle aktivierten Toolsets entfernen? Das deaktiviert Speicher, Terminal, Websuche, Delegation und die meisten anderen Tools, bis Sie sie wieder aktivieren.',
      keepAwakeTitle: 'Computer wach halten',
      keepAwakeDesc:
        'Verhindert, dass dieser Rechner in den Ruhezustand wechselt. „Während der Arbeit“ gilt nur, solange ein Durchlauf läuft: Läufe über Nacht laufen weiter, ohne den Laptop die ganze Woche wach zu halten. Der Bildschirm kann trotzdem abdunkeln.',
      keepAwakeOff: 'Aus',
      keepAwakeWhileWorking: 'Während der Arbeit',
      keepAwakeAlways: 'Immer',
      disableF12Title: 'F12-DevTools deaktivieren',
      disableF12Desc:
        'Verhindert, dass F12 die Entwicklertools öffnet. Strg+Umschalt+I (bzw. Cmd+Opt+I auf dem Mac) funktioniert weiterhin.',
      attachmentSizeTitle: 'Maximale Vorschau-/Bildladegröße',
      attachmentSizeDesc:
        'Wie groß eine lokale Datei sein darf, die Desktop für Vorschauen und Bildanhänge lädt, in MB. Standard ist 16. Remote-Anhänge ohne Bild verwenden ein eigenes Limit von 256 MB. Ein sehr hoher Wert lädt die gesamte Datei in den Speicher, was die App einfrieren oder abstürzen lassen kann.',
      attachmentSizeUnit: 'MB',
      attachmentSizeLabel: 'Maximale Vorschau-/Bildladegröße in Megabyte',
      voiceShortcutHintTitle: 'Tastenkürzel für Sprachaufnahme',
      voiceShortcutHintDesc:
        'Lege das Tastenkürzel für die Sprachaufnahme unter Einstellungen → Tastaturkürzel fest („Sprachkonversation starten / stoppen“). Der Konfigurationswert voice.record_key gilt nur für CLI und TUI.',
      desktopReadAloudTitle: 'Antworten in dieser App vorlesen',
      desktopReadAloudDesc:
        'Liest jede fertige Antwort in Desktop vor. Derselbe Schalter wie im Eingabefeld; er gilt für alle offenen Fenster, und Ausschalten stoppt eine Antwort mitten im Satz. „Antworten vorlesen“ unten gilt für Messaging und die CLI.',
      showOptions: 'Optionen anzeigen'
    },
    hudModifier: {
      title: 'Tippen, um das HUD aufzurufen',
      description:
        'Tippen Sie kurz auf ⌘ + Option (Mac) bzw. Strg + Alt (Windows/Linux), um das HUD aus jeder App nach vorn zu holen. Standardmäßig aus; gilt nur für dieses Gerät.',
      permission:
        'Erlauben Sie Hermes unter Systemeinstellungen → Datenschutz & Sicherheit → Eingabeüberwachung und versuchen Sie es erneut. Diese Geste zeichnet keine Tastenanschläge auf und nimmt Ihren Bildschirm nicht auf.',
      unavailable:
        'Das Hilfsprogramm für die HUD-Geste konnte nicht starten oder wurde unerwartet beendet. Versuchen Sie es erneut oder starten Sie Hermes neu. Das bestehende HUD-Tastenkürzel funktioniert innerhalb von Hermes weiterhin.',
      missingHelper:
        'In dieser Hermes-Installation fehlt das Hilfsprogramm für die HUD-Geste. Aktualisieren oder installieren Sie Hermes neu und versuchen Sie es erneut.',
      unsupportedSession:
        'Diese Desktop-Session unterstützt keine globalen Modifikator-Taps. Linux erfordert X11; Wayland wird nicht unterstützt.'
    },
    screenshot: {
      enabledTitle: 'Screenshot-Kurzbefehl',
      enabledDesc:
        'Drücken Sie in einer beliebigen App beide Befehlstasten gleichzeitig, um deren vorderstes Fenster aufzunehmen und an Ihren aktuellen Hermes-Entwurf anzuhängen. Es wird nie automatisch gesendet. Standardmäßig aus; gilt nur für diesen Mac. Fensterinhalte können vertraulich sein – prüfen Sie den Anhang vor dem Senden.',
      statusTitle: 'Status des Screenshot-Kurzbefehls',
      checking: 'Screenshot-Kurzbefehl wird geprüft…',
      disabled: 'Der Screenshot-Kurzbefehl ist aus.',
      starting: 'Der Kurzbefehl-Listener wird gestartet. Er ist noch nicht bereit.',
      ready:
        'Der Kurzbefehl ist bereit. Screenshots werden an Ihren aktuellen Entwurf angehängt, ohne gesendet zu werden.',
      inputPermission:
        'Mit der Berechtigung „Eingabeüberwachung“ kann Hermes beide Befehlstasten erkennen, während eine andere App aktiv ist. Erlauben Sie Hermes unter Systemeinstellungen → Datenschutz & Sicherheit → Eingabeüberwachung, kehren Sie dann hierher zurück und versuchen Sie es erneut.',
      screenPermission:
        'Mit der Berechtigung „Bildschirmaufnahme“ kann Hermes das vorderste App-Fenster aufnehmen, wenn Sie diesen Kurzbefehl verwenden. Erlauben Sie Hermes unter Systemeinstellungen → Datenschutz & Sicherheit → Bildschirmaufnahme, kehren Sie dann hierher zurück und versuchen Sie es erneut. Starten Sie Hermes neu, wenn macOS dazu auffordert.',
      openSettings: 'Systemeinstellungen öffnen',
      retry: 'Erneut versuchen',
      unavailable: 'Der Screenshot-Kurzbefehl ist nicht verfügbar. Versuchen Sie es erneut oder schalten Sie ihn aus.',
      errorTitle: 'Fehler beim Screenshot-Kurzbefehl',
      loadFailed:
        'Der Status des Kurzbefehls konnte nicht gelesen werden. Versuchen Sie es erneut, um die aktuelle Einstellung zu prüfen.',
      saveFailed:
        'Die Änderung am Kurzbefehl konnte nicht bestätigt werden. Versuchen Sie es erneut, um die aktuelle Einstellung zu prüfen.',
      permissionFailed:
        'Die Systemeinstellungen konnten nicht geöffnet werden. Öffnen Sie „Datenschutz & Sicherheit“ manuell und versuchen Sie es erneut.',
      captureFailed: 'Das vorderste Fenster konnte nicht aufgenommen werden. Es wurde nichts angehängt oder gesendet.',
      contextChanged:
        'Der aktuelle Entwurf hat sich während der Aufnahme geändert. Der Screenshot wurde weder angehängt noch gesendet.'
    },
    quickEntry: {
      enabledTitle: 'Schnelleingabe',
      enabledDesc:
        'Öffnen Sie mit einem globalen Tastaturkürzel von überall einen kleinen Eingabebereich und senden Sie einen Prompt, ohne Hermes zu öffnen.',
      shortcutTitle: 'Tastaturkürzel der Schnelleingabe',
      shortcutDesc: 'Benötigt mindestens eine Zusatztaste, z. B. CommandOrControl+Shift+Leertaste.',
      active: 'Das Tastaturkürzel ist aktiv.',
      takenBy: 'Eine andere App verwendet dieses Tastaturkürzel bereits — wählen Sie ein anderes.',
      invalidShortcut: 'Kein gültiges Tastaturkürzel. Fügen Sie mindestens eine Zusatztaste hinzu.',
      ask: 'Hermes fragen…',
      disconnected: 'Nicht verbunden – öffne Hermes zum erneuten Verbinden',
      sendTo: 'Senden an',
      targetSession: 'Zielsitzung',
      currentChat: 'Aktueller Chat',
      newSession: 'Neue Sitzung',
      captureExpired: 'Die Fensteraufnahme ist abgelaufen.',
      unconfirmed: 'Versand unbestätigt. Prüfe vor dem erneuten Senden den Chat. Esc zum Schließen.',
      sendFailed: 'Die Nachricht konnte nicht gesendet werden.',
      wrongChat: 'Die Nachricht ist möglicherweise in einem anderen Chat angekommen. Prüfe das vor dem erneuten Senden.',
      attachWindow: 'Fenster…',
      windowSearch: 'Fenster nach Namen suchen',
      windowNone: 'Kein offenes Fenster passt.',
      windowRemove: 'Fenster entfernen',
      windowCaptureFailed: 'Dieses Fenster ist geschlossen oder konnte nicht aufgenommen werden. Nichts wurde angehängt.',
      windowExpired: 'Diese Fensterliste ist veraltet. Suchen Sie erneut.',
      windowPermission: 'Erlauben Sie Hermes die Bildschirmaufnahme, um das Fenster einer anderen App aufzunehmen.',
      windowOwnerUnavailable: 'Die zugehörige App konnte nicht ermittelt werden. Versuche es mit einem Fenster einer anderen App.',
      windowX11FrameUnavailable: 'X11-Fensterrahmen nicht überprüfbar. Verwende einen Fenstermanager mit eigenem Rahmen pro Fenster oder sende nur Text.',
      windowX11Unavailable: 'Fenster können nicht aufgelistet werden. Prüfe, ob X11 oder XWayland läuft und xprop und xwininfo installiert sind.',
      windowListFailed: 'Offene Fenster konnten nicht aufgelistet werden.',
      windowReattach: 'Das Fensterbild wurde nicht gesendet. Hänge das Fenster erneut an, um es mitzuschicken.'
    },
    credentials: {
      pasteKey: 'Schlüssel einfügen',
      pasteLabelKey: label => `Schlüssel für ${label} einfügen`,
      optional: 'Optional',
      enterValueFirst: 'Geben Sie zuerst einen Wert ein.',
      couldNotSave: 'Die Anmeldedaten konnten nicht gespeichert werden.',
      remove: 'Entfernen',
      getKey: 'Einen Schlüssel erhalten',
      saving: 'Wird gespeichert'
    },
    envActions: {
      actions: 'Aktionen',
      manageInKeys: 'Unter API-Schlüssel verwalten',
      docs: 'Doku',
      hideValue: 'Wert ausblenden',
      revealValue: 'Wert anzeigen',
      replace: 'Ersetzen',
      set: 'Setzen',
      clear: 'Leeren'
    },
    connections: {
      title: 'Registrierte Gateways',
      intro:
        'Verwalten Sie dieses Gerät und jedes Hermes Gateway, das es über Remote-, SSH- oder Cloud-Verbindungen erreichen kann.',
      stagedNote:
        'Jedes Gateway bleibt verbunden. Profile, Chats, Nachrichten und Cron-Jobs bleiben bei ihrem Gateway, und Sessions kann alle gleichzeitig anzeigen.',
      launchModeTitle: 'Beim Start zu Sessions auf dem zuletzt verwendeten Gateway zurückkehren',
      launchModeDesc: 'Wenn deaktiviert, öffnet Sessions auf dem primären Gateway.',
      searchPlaceholder: 'Gateways durchsuchen…',
      noSearchResults: 'Keine Gateways entsprechen Ihrer Suche.',
      loadFailed: 'Verbindungen konnten nicht geladen werden',
      currentPill: 'Aktuell',
      primaryPill: 'Primär',
      managedPill: 'Von der App verwaltet',
      addConnection: 'Verbindung hinzufügen',
      editConnection: 'Bearbeiten',
      removeConnection: 'Entfernen',
      removeConfirmTitle: 'Diese Verbindung entfernen?',
      removeConfirmDesc: (label: string) =>
        `„${label}“ wird aus dieser App entfernt. Die Instanz selbst bleibt unberührt – Sie können sie jederzeit wieder hinzufügen.`,
      makePrimary: 'Als primär festlegen',
      testConnection: 'Testen',
      testOk: 'Erreichbar',
      testFailed: 'Verbindungstest fehlgeschlagen',
      saveFailed: 'Die Verbindung konnte nicht gespeichert werden',
      removeFailed: 'Die Verbindung konnte nicht entfernt werden',
      updateAll: 'Alle Instanzen aktualisieren',
      updateAllRunning: 'Alle Instanzen werden aktualisiert…',
      updateAllDone: 'Updates versendet',
      updateAllFailed: 'Update-Verteilung fehlgeschlagen',
      updateAllConfirmTitle: 'Hermes überall aktualisieren?',
      updateAllConfirmDesc:
        'Hermes wird auf jedem dieser Systeme aktualisiert und neu gestartet. Laufende Turns stoppen, bis es wieder da ist.',
      updateSkippedCloud: 'Wird von Hermes Cloud verwaltet',
      updateSkippedRunningWork: 'Noch nicht aktualisiert: Hier läuft noch Arbeit',
      updateSkippedTargetChanged: 'Nicht aktualisiert: Die Verbindung zeigt jetzt auf eine andere Adresse als die bestätigte',
      updateUpToDate: 'Aktuell',
      updateAvailableShort: 'Update verfügbar',
      updateAllNothing: 'Alle Instanzen sind aktuell.',
      updateAllUnknown: 'Konnte nicht geprüft werden, bleibt unverändert',
      kindLocal: 'Lokal',
      kindRemote: 'Remote-Gateway',
      kindCloud: 'Hermes Cloud',
      kindSsh: 'SSH',
      kindLocalDesc: 'Die Hermes-Laufzeitumgebung, die von dieser App verwaltet wird.',
      kindRemoteDesc: 'Ein Hermes Gateway, das über HTTP(S) erreichbar ist – LAN, Tailscale oder das Internet.',
      kindCloudDesc: 'Eine Hermes-Cloud-Maschine, die nach der Anmeldung automatisch gespeichert wird.',
      kindSshDesc: 'Eine Hermes-Installation, die über SSH erreicht wird.',
      labelTitle: 'Name',
      labelDesc:
        'Pflichtfeld. Wird überall angezeigt, wo diese Instanz erscheint; muss eindeutig sein (z. B. „Homelab“, „Arbeitslaptop“).',
      labelPlaceholder: 'Homelab',
      urlTitle: 'Gateway-URL',
      sshHostTitle: 'SSH-Host',
      headersTitle: 'Zusätzliche Gateway-Header',
      headersDesc:
        'Wird mit jeder HTTP- und WebSocket-Anfrage an dieses Gateway gesendet – für Zugriffs-Proxys wie Cloudflare Access (CF-Access-Client-Id / CF-Access-Client-Secret). Werte werden verschlüsselt gespeichert. Header, die Hermes verwaltet (Authorization, Cookie, Host…), werden ignoriert.',
      headerValuePlaceholder: 'Wert',
      headerValueSaved: 'Gespeichert – leer lassen, um zu behalten',
      headerAdd: 'Header hinzufügen',
      headerRemove: 'Entfernen',
      duplicateLocal: 'Diese App verwaltet bereits eine lokale Verbindung – es kann nur eine geben.',
      duplicateUrl: (label: string) => `Eine Verbindung zu dieser Gateway-URL existiert bereits („${label}“).`,
      duplicateSsh: (label: string) => `Eine Verbindung zu diesem SSH-Host existiert bereits („${label}“).`,
      sameBackendHint: (label: string) => `Gleiches Backend wie „${label}“`,
      localAddHint: 'Lokal ist nicht verfügbar: Die verwaltete lokale Verbindung existiert bereits (es gibt nur eine).',
      cloudAddHint:
        'Tipp: Die Anmeldung unter Hermes Cloud oben fügt Ihre Maschinen automatisch hinzu – verwenden Sie dieses Formular nur, um eine bekannte Maschinen-URL manuell zu registrieren.',
      save: 'Verbindung speichern',
      saving: 'Wird gespeichert…',
      cancel: 'Abbrechen',
      empty: 'Noch keine Verbindungen registriert.'
    },
    managedUpdates: {
      title: 'Verwaltete Updates',
      intro:
        'Aktualisiert von Desktop verwaltete SSH-Installationen transaktional: Sessions werden beendet, das Remote-Repository wird aktualisiert und jedes Profil wird mit einer zugehörigen Quittung wiederhergestellt.',
      sshConnection: 'Desktop-verwaltete SSH-Installation',
      update: 'Aktualisieren',
      updating: 'Wird aktualisiert…',
      progress:
        'Sessions werden beendet, die Remote-Installation wird aktualisiert und Profile werden wiederhergestellt…',
      updated: 'Aktualisiert',
      partial: 'Aktualisiert – Wiederherstellung fehlgeschlagen',
      refused: 'Verweigert',
      failed: 'Update fehlgeschlagen',
      alreadyRunning: 'Update läuft bereits',
      receipt: (id: string, outcome: string) => `Quittung ${id} · ${outcome}`,
      receiptVersions: (pre: string, post: string) => `${pre} → ${post}`,
      scopesRestored: (profiles: string) => `Wiederhergestellte Profile: ${profiles}`,
      scopeNotRestored: (profile: string, error: string) => `Profil „${profile}“ nicht wiederhergestellt: ${error}`
    },
    gateway: {
      loading: 'Gateway-Einstellungen werden geladen…',
      ...deGatewayHost,
      title: 'Gateway-Verbindung',
      envOverride: 'ENV-Überschreibung',
      intro:
        'Standardmäßig lokal. Verwenden Sie Remote, wenn diese App ein Hermes-Backend an einem anderen Ort steuern soll. Gateway-Verbindungen gelten pro Gerät; Profile werden von den Gateways ermittelt, mit denen Sie sich verbinden.',
      envOverrideTitle: 'Umgebungsvariablen steuern diese Desktop-Session.',
      envOverrideDesc:
        'Entfernen Sie HERMES_DESKTOP_REMOTE_URL und HERMES_DESKTOP_REMOTE_TOKEN, um die unten gespeicherte Einstellung zu verwenden.',
      modeTitle: 'Verbindungsmodus',
      localTitle: 'Lokales Gateway',
      localDesc: 'Startet ein privates Hermes-Backend auf localhost. Das ist der Standard und funktioniert offline.',
      remoteTitle: 'Remote-Gateway',
      remoteDesc: 'Verbindet diese Desktop-Shell mit einem entfernten Hermes-Backend.',
      remoteAuthHint:
        'Gehostete Gateways verwenden OAuth oder Benutzername und Passwort; selbst gehostete können ein Session-Token verwenden.',
      cloudTitle: 'Hermes Cloud',
      cloudDesc:
        'Melden Sie sich einmal bei Hermes Cloud an und wählen Sie aus den Agents in Ihrem Konto – ohne eine URL einzufügen.',
      ...deCloudSignIn,
      cloudConnectFailed: 'Keine Verbindung zu diesem Agent möglich',
      cloudSignInFailed: 'Anmeldung bei Hermes Cloud fehlgeschlagen',
      remoteUrlTitle: 'Remote-URL',
      remoteUrlDesc: 'Basis-URL für das Remote-Dashboard-Backend. Pfad-Präfixe werden unterstützt, z. B. /hermes.',
      probing: 'Authentifizierungsmethode dieses Gateways wird geprüft…',
      probeError:
        'Dieses Gateway ist noch nicht erreichbar. Prüfen Sie die URL – die Authentifizierungsmethode erscheint, sobald es antwortet.',
      signedIn: 'Angemeldet',
      signIn: 'Anmelden',
      signOut: 'Abmelden',
      signInWith: provider => `Mit ${provider} anmelden`,
      authTitle: 'Authentifizierung',
      authSignedInPassword:
        'Dieses Gateway verwendet Benutzername und Passwort. Sie sind angemeldet; die Session wird automatisch aktualisiert.',
      authSignedInOauth:
        'Dieses Gateway verwendet OAuth. Sie sind angemeldet; die Session wird automatisch aktualisiert.',
      authNeedsPassword:
        'Dieses Gateway verwendet Benutzername und Passwort. Melden Sie sich an, um diese Desktop-App zu autorisieren.',
      authNeedsOauth: provider =>
        `Dieses Gateway verwendet OAuth. Melden Sie sich mit ${provider} an, um diese Desktop-App zu autorisieren.`,
      tokenTitle: 'Session-Token',
      tokenDesc:
        'Das Dashboard-Session-Token für REST- und WebSocket-Zugriff. Leer lassen, um das gespeicherte Token zu behalten.',
      existingToken: value => `Bestehendes Token ${value}`,
      savedToken: 'gespeichert',
      pasteSessionToken: 'Session-Token einfügen',
      plainTextConfirmTitle: 'Gateway-Token im Klartext speichern?',
      plainTextConfirmDesc:
        'Auf diesem Gerät wurde kein Schlüsselbund-Dienst des Betriebssystems gefunden. Das Token würde daher unverschlüsselt in der Verbindungseinstellungsdatei der App gespeichert und wäre für jeden Prozess dieses Benutzers lesbar. Installieren oder aktivieren Sie GNOME Keyring oder KWallet für verschlüsselte Speicherung.',
      plainTextConfirmAction: 'Als Klartext speichern',
      plainTextStoredTitle: 'Token im Klartext gespeichert',
      plainTextStoredDesc:
        'Sichere Speicherung ist nicht verfügbar, daher wird das gespeicherte Token unverschlüsselt in der Verbindungseinstellungsdatei der App auf diesem Gerät gespeichert. Installieren oder aktivieren Sie GNOME Keyring oder KWallet, um es zu verschlüsseln.',
      keychainEncryptionTitle: 'Gespeicherte Geheimnisse mit dem OS-Keychain verschlüsseln',
      keychainEncryptionDesc:
        'Standardmäßig aus. Wenn aktiv, werden Gateway-Tokens und Anmeldedaten mit dem Schlüsselbund Ihres Systems verschlüsselt (Schlüsselbundverwaltung, GNOME Keyring oder Windows DPAPI) – Ihr System fragt möglicherweise nach einer Erlaubnis oder einem Passwort. Wenn aus, werden sie als Klartextdateien gespeichert, die nur Ihr Benutzerkonto lesen kann.',
      keychainEncryptionFailed: 'Geheimnis-Verschlüsselung konnte nicht geändert werden',
      testRemote: 'Remote testen',
      saveForRestart: 'Für den nächsten Neustart speichern',
      saveAndReconnect: 'Speichern und neu verbinden',
      diagnostics: 'Diagnose',
      diagnosticsDesc: 'Zeigt desktop.log in Ihrem Dateimanager an – nützlich, wenn das Gateway nicht startet.',
      openLogs: 'Protokolle öffnen',
      incompleteTitle: 'Remote-Gateway unvollständig',
      incompleteSignIn: 'Geben Sie eine Remote-URL ein und melden Sie sich an, bevor Sie zu Remote wechseln.',
      incompleteToken: 'Geben Sie eine Remote-URL und ein Session-Token ein, bevor Sie zu Remote wechseln.',
      incompleteSignInTest: 'Geben Sie eine Remote-URL ein und melden Sie sich an, bevor Sie testen.',
      incompleteTokenTest: 'Geben Sie eine Remote-URL und ein Session-Token ein, bevor Sie testen.',
      enterUrlFirst: 'Geben Sie zuerst eine Remote-URL ein.',
      restartingTitle: 'Gateway-Verbindung wird neu gestartet',
      savedTitle: 'Gateway-Einstellungen gespeichert',
      restartingMessage:
        'Hermes Desktop stellt mit den gespeicherten Einstellungen die Verbindung wieder her — die Shell bleibt offen.',
      savedMessage: 'Für den nächsten Neustart gespeichert.',
      connectedTo: (baseUrl, version) => `Verbunden mit ${baseUrl}${version ? ` · Hermes ${version}` : ''}`,
      reachableTitle: 'Remote-Gateway erreichbar',
      signedOutTitle: 'Abgemeldet',
      signOutUnconfirmed: 'Lokal abgemeldet. Die Abmeldung auf dem entfernten Rechner wurde nicht bestätigt.',
      signedOutMessage: 'Die Remote-Gateway-Session wurde geleert.',
      failedLoad: 'Gateway-Einstellungen konnten nicht geladen werden',
      signInFailed: 'Anmeldung fehlgeschlagen',
      signOutFailed: 'Abmeldung fehlgeschlagen',
      testFailed: 'Remote-Gateway-Test fehlgeschlagen',
      applyFailed: 'Gateway-Einstellungen konnten nicht angewendet werden',
      saveFailed: 'Gateway-Einstellungen konnten nicht gespeichert werden',
      sshTitle: 'Über SSH verbinden',
      sshDesc:
        'Hermes wird per SSH auf dem Remote-Gerät gestartet und in diese App getunnelt – Sie müssen nichts selbst starten oder freigeben. Erfordert funktionierenden, schlüsselbasierten SSH-Zugriff auf den Host.',
      sshTrustHint: 'Der erste präsentierte Host-Key wird vertraut und gepinnt; spätere Änderungen schlagen fehl.',
      sshHostTitle: 'Host',
      sshHostDesc: 'user@host oder ein Host-Alias aus ~/.ssh/config.',
      sshHostPick: 'Host auswählen…',
      sshHostPickTitle: 'Host',
      sshHostPickDesc: 'Ein Host-Alias aus ~/.ssh/config oder Custom zum manuellen Eingeben.',
      sshHostCustom: 'Custom (manuell eingeben)…',
      sshUserTitle: 'Benutzer',
      sshUserDesc: 'Leer = ~/.ssh/config oder Ihr aktueller Benutzer.',
      sshUserPlaceholder: 'aus ~/.ssh/config',
      sshPortTitle: 'Port',
      sshPortDesc: 'Leer = 22 oder der Port aus ~/.ssh/config.',
      sshKeyTitle: 'Identitätsdatei',
      sshKeyDesc: 'Pfad zum privaten Schlüssel. Leer = ssh-agent oder ~/.ssh/config.',
      sshHermesPathTitle: 'Hermes-Pfad (optional)',
      sshHermesPathDesc: 'Vollständiger Pfad zum Remote-Hermes-Binary. Leer = automatisch erkennen.',
      sshHermesPathPlaceholder: 'automatisch erkennen',
      sshTestConnection: 'SSH testen',
      sshConnect: 'Verbinden',
      sshButtonsHint: 'Speichern wird beim nächsten Start angewendet. Verbinden verbindet sofort neu.',
      sshReachable: (host, platform) => `Erreichbar: ${host} (${platform}) — Hermes gefunden`,
      sshIncompleteHost: 'Geben Sie einen SSH-Host ein, bevor Sie sich verbinden.',
      sshErrUnreachable: 'Dieser Host ist über SSH nicht erreichbar. Prüfen Sie Host, Port und Ihr Netzwerk.',
      sshErrAuth:
        'SSH-Authentifizierung fehlgeschlagen. Laden Sie Ihren Schlüssel in den ssh-agent (ssh-add) oder setzen Sie eine IdentityFile in ~/.ssh/config – Hermes führt ssh nicht interaktiv aus.',
      sshErrHostKey:
        'Der Host-Key hat sich seit Ihrer letzten Verbindung GEÄNDERT. Prüfen Sie, ob das erwartet ist, führen Sie dann ssh-keygen -R <host> aus und verbinden Sie sich erneut.',
      sshErrNotInstalled:
        'Hermes ist auf dem Remote-Host nicht installiert. Installieren Sie es dort (curl -fsSL https://hermes-agent.nousresearch.com/install.sh | sh) oder legen Sie den Hermes-Pfad fest.',
      sshErrPlatform:
        'Nicht unterstützte Remote-Plattform. Der Desktop-SSH-Modus von Hermes unterstützt Linux-, macOS- und Windows-Remote-Hosts.',
      sshRetryPaused: (seconds: number) => `Erneuter Versuch für ${seconds} Sek. pausiert.`,
      sshErrTimeout:
        'SSH-Verbindung ist ausgelaufen. Der Host ist möglicherweise nicht erreichbar oder schläft. Falls Ihr SSH-Schlüssel eine Freigabe erfordert, prüfen Sie, ob eine Anfrage aussteht.',
      sshErrUpdateRequired: 'Aktualisieren Sie Hermes auf dem Remote-Host, bevor Sie sich mit Desktop-SSH verbinden.',
      sshErrInteractiveAuth:
        'Tailscale SSH erfordert eine interaktive Browser-Prüfung. Führen Sie im Terminal `ssh <host> true` aus, schließen Sie die Prüfung ab und versuchen Sie es erneut – Hermes führt SSH nicht interaktiv aus.',
      sshErrUnknown: 'SSH-Verbindung fehlgeschlagen.'
    },
    keys: {
      loading: 'API-Schlüssel und Anmeldedaten werden geladen…',
      failedLoad: 'API-Schlüssel konnten nicht geladen werden',
      empty: 'In dieser Kategorie ist noch nichts konfiguriert.',
      customTitle: 'Eigene Schlüssel',
      customHint:
        'Umgebungsvariablen in der .env, die Hermes nicht selbst definiert. Nutze sie für Skills, Skripte, MCP-Server oder eigene Tools.',
      addCustomKey: 'Eigenen Schlüssel hinzufügen',
      customKeyName: 'Variablenname',
      customKeyNamePlaceholder: 'z. B. MY_SERVICE_API_KEY',
      customKeyExists: 'Eine Variable mit diesem Namen existiert bereits.',
      invalidKeyName: 'Nur Buchstaben, Ziffern und Unterstriche (muss mit einem Buchstaben oder Unterstrich beginnen).',
      add: 'Hinzufügen'
    },
    search: {
      placeholder: 'Alle Einstellungen durchsuchen…',
      pill: 'Suchen',
      menuPlaceholder: 'Einstellungen durchsuchen…',
      menuLabel: 'Einstellungen durchsuchen',
      appearancePlaceholder: 'Darstellung durchsuchen…',
      advancedPlaceholder: 'Erweitert durchsuchen…',
      noResults: query => `Keine Einstellungen passen zu „${query}“.`,
      searchAll: 'Alle Einstellungen durchsuchen',
      agentPrefix: 'Agent'
    },
    profileScope: {
      appliesTo: 'Gilt für',
      editsProfile: profile => `Änderungen auf dieser Seite gelten für das Profil „${profile}“.`
    },
    mcp: {
      loading: 'MCP-Server werden geladen…',
      invalidJson: 'Ungültiges MCP-JSON',
      saveFailed: 'Speichern fehlgeschlagen',
      removeFailed: 'Entfernen fehlgeschlagen',
      reloadFailed: 'MCP-Neuladen fehlgeschlagen',
      savedTitle: 'MCP-Server gespeichert',
      savedMessage: name => `${name} wird nach MCP-Neuladen angewendet.`,
      disabled: 'deaktiviert',
      name: 'Name',
      serverJson: 'Server-JSON',
      remove: 'Entfernen',
      test: 'Verbindung testen',
      capabilitySummary: (tools, prompts, resources) =>
        `${[`${tools} Tools`, ...(prompts ? [`${prompts} Prompts`] : []), ...(resources ? [`${resources} Ressourcen`] : [])].join(', ')} aktiviert`,
      costTokens: tokens => `~${tokens} Tok/Aufruf`,
      usage30d: uses => `${uses} Nutzungen/30d`,
      statusConnecting: 'Verbindung wird hergestellt…',
      statusNeedsAuth: 'Authentifizierung nötig',
      statusError: 'Fehler',
      statusOff: 'Aus',
      allServers: 'Alle Server',
      authenticatedTitle: 'Authentifiziert',
      authenticatedMessage: (server, count) => `${server}: ${count} Tools`,
      authenticate: 'Authentifizieren',
      signInKept: server => `Ihre bisherige Anmeldung bei ${server} wird weiter verwendet.`,
      keepSignIn: 'Behalten',
      signedOut: server => `Von ${server} abgemeldet.`,
      noOutput: 'Noch keine Ausgabe.',
      deepLinkTitle: 'MCP-Server hinzufügen?',
      deepLinkDescription:
        'Ein Link möchte diesen MCP-Server zu Hermes hinzufügen. Prüfen Sie die genaue Konfiguration unten – sie stammt vom Link, nicht von Hermes.',
      deepLinkStdioWarning:
        'Dieser Server führt mit dem unten angezeigten Befehl einen lokalen Prozess auf Ihrem Rechner aus. Fahren Sie nur fort, wenn Sie seiner Quelle vertrauen.',
      deepLinkConfirm: 'Server hinzufügen',
      deepLinkNameInvalid: 'Namen verwenden 1–64 Buchstaben, Ziffern, Punkte, Striche oder Unterstriche.',
      deepLinkNameConflict: name =>
        `Ein Server namens ${name} existiert bereits — wählen Sie einen anderen Namen oder brechen Sie ab.`,
      deepLinkErrorTitle: 'MCP-Installationslink abgelehnt',
      deepLinkErrorName: 'Der Servername des Links fehlt oder ist ungültig.',
      deepLinkErrorConfig: 'Die Config des Links ist kein gültiges base64-kodiertes JSON.',
      deepLinkErrorShape: 'Die Config muss ein JSON-Objekt mit einem String-Feld `url` oder `command` sein.',
      deepLinkErrorUrl: 'Nur http:// und https:// Server-URLs sind erlaubt.',
      deepLinkErrorTooLarge: 'Die Config-Payload überschreitet das 32-KB-Limit.'
    },
    model: deModelSettings,
    localModels: deLocalModels,
    billing: {
      perMonth: (amount: string) => `${amount}/Monat`,
      creditsPerMonth: (amount: string) => `${amount} Credits/Monat`,
      usageLabel: (label: string) => `${label}-Nutzung`,
  freeTier: {
        signIn: 'Anmelden',
        title: 'Sie nutzen den kostenlosen Nous-Tarif',
        message: 'Melden Sie sich mit einem Nous-Konto an, um weitere Modelle und Tools freizuschalten.',
        caption:
          'Läuft mit nous/welcome, Konnektoren inklusive. Nach der Anmeldung bleiben Ihre Konnektoren erhalten, und Sie erhalten die kontopflichtigen Tools sowie alle weiteren Modelle.',
        name: 'Nous · kostenloser Tarif',
        footnote:
          'Der kostenlose Tarif hat kein Guthaben und nichts zu bezahlen. Zahlung und Nutzung werden angezeigt, sobald Sie sich mit einem Nous-Konto anmelden.',
        plan: 'Kostenloser Tarif',
        model: 'Modell',
        connectors: 'Konnektoren',
        included: 'Inklusive'
      },
      amountValidation: {
        reloadTo: 'Aufladen auf',
        greaterThanThreshold: 'Der Aufladebetrag muss größer als der Schwellenwert sein.',
        decimal: (label: string) => `${label}: Geben Sie einen Dollarbetrag mit höchstens 2 Nachkommastellen ein.`,
        positive: (label: string) => `${label}: Der Betrag muss größer als 0 $ sein.`,
        minimum: (label: string, amount: string) => `${label}: Minimum ist ${amount}.`,
        maximum: (label: string, amount: string) => `${label}: Maximum ist ${amount}.`
      },
      stepUp: {
        openVerification: 'Verifizierungsseite öffnen',
        dismiss: 'Schließen',
        waiting: 'Warten auf Verifizierungslink…',
        verify: 'Zum Fortfahren verifizieren',
        deniedTitle: 'Die Verifizierung wurde nicht genehmigt',
        deniedBody: 'Die Verifizierung wurde abgeschlossen, ohne Remote-Ausgaben für dieses Terminal zu erlauben.',
        successTitle: 'Verifizierung abgeschlossen',
        successBody: 'Remote-Ausgaben sind für dieses Terminal erlaubt.'
      },
      charge: {
        added: (amount?: string) => (amount ? `${amount} $ hinzugefügt.` : 'Credits hinzugefügt.'),
        failedTitle: 'Abbuchung fehlgeschlagen',
        unconfirmedTitle: 'Ergebnis der Abbuchung unbestätigt',
        unconfirmedBody: (message: string) =>
          `${message} Das Ergebnis Ihrer letzten Abbuchung ist unbestätigt - prüfen Sie Guthaben/Verlauf, bevor Sie es erneut versuchen.`,
        checkTitle: 'Abbuchung konnte nicht geprüft werden',
        checkBody: 'Die Abbuchung konnte nicht geprüft werden.',
        untrackedTitle: 'Abbuchung konnte nicht verfolgt werden',
        untrackedBody: 'Der Abrechnungsdienst hat die Anfrage angenommen, aber keine Abbuchungs-ID zurückgegeben.',
        timeoutTitle: 'Nach 5 Minuten noch in Bearbeitung',
        timeoutBody:
          'Die Abbuchung kann noch abgeschlossen werden. Prüfen Sie das Portal, bevor Sie es erneut versuchen.',
        authenticationRequired:
          'Ihre Bank verlangt eine Verifizierung (3DS). Schließen Sie sie im Portal ab, um diesen Kauf abzuschließen.',
        expired: 'Ihre Karte ist abgelaufen. Aktualisieren Sie sie im Portal.',
        declined: 'Ihre Karte wurde abgelehnt. Versuchen Sie im Portal eine andere Karte.',
        failedBody: (reason: string) => `Die Abbuchung ist nicht durchgegangen (${reason}).`
      },
      title: 'Abrechnung',
      preview: 'Vorschau',
      summary: {
        balance: 'Guthaben',
        plan: 'Tarif',
        autoRefill: 'Automatisch aufladen'
      },
      sections: {
        invoices: 'Rechnungen',
        plan: 'Tarif',
        paymentAndCredits: 'Zahlung & Credits',
        usage: 'Tariflimits'
      },
      usage: {
        title: 'Tariflimits'
      },
      buyCredits: {
        customAmount: 'Eigener Credit-Betrag',
        title: 'Jetzt Credits kaufen',
        buyButton: 'Kaufen',
        processing: 'Wird verarbeitet… Abrechnung wird geprüft',
        added: (amount: string) => `${amount} hinzugefügt. Guthaben wird aktualisiert.`,
        retry: 'Erneut versuchen',
        openPortal: 'Portal öffnen'
      },
      plan: {
        title: 'Tarife',
        changePlan: 'Tarif ändern',
        viewPlans: 'Tarife ansehen',
        backAria: 'Zurück zur Abrechnung',
        current: 'Aktueller Tarif',
        scheduled: 'Geplant',
        empty: 'Derzeit sind keine Tarife zum Wechseln verfügbar.',
        undo: 'Rückgängig',
        undoing: 'Wird rückgängig gemacht…',
        downgrade: 'Herabstufen',
        confirmDowngrade: 'Herabstufung bestätigen',
        tryAgain: 'Erneut versuchen',
        checkingChange: 'Änderung wird geprüft…',
        cannotChange: 'Diese Änderung ist hier nicht möglich.',
        alreadyOn: (name: string) => `Sie nutzen bereits ${name} – nichts zu ändern.`,
        notScheduleable: 'Diese Änderung kann hier nicht geplant werden.',
        scheduling: 'Wird geplant…',
        cancel: 'Abbrechen',
        effectScheduled: (targetName: string, effectiveAt: string, creditsDelta?: string) =>
          `Wechsel zu ${targetName} – wirksam ${effectiveAt}. Jetzt keine Abbuchung; bis dahin behalten Sie Ihren aktuellen Tarif.${creditsDelta ? ` Änderung der monatlichen Credits: ${creditsDelta}.` : ''}`
      },
      keepGoingOnCredits: {
        title: 'Mit Credits weitermachen',
        description:
          'Nutzt Ihre Credits, wenn die enthaltene Nutzung aufgebraucht ist. Aus: Hermes wartet auf das Zurücksetzen.',
        approveInBrowser:
          'Bestätige Remote Spending im Browser, um das zu ändern. Es wird übernommen, sobald du bestätigst.',
        openAgain: 'Erneut öffnen',
        cancel: 'Abbrechen',
        approvedRetry: 'Remote Spending ist bestätigt, aber die Änderung wurde nicht gespeichert.',
        tryAgain: 'Erneut versuchen'
      },
      autoReload: {
        threshold: 'Schwellenwert',
        thresholdAria: 'Schwellenwert für automatisches Aufladen',
        reloadTo: 'Aufladen auf',
        reloadToAria: 'Zielbetrag für automatisches Aufladen',
        turnOffConfirm: 'Automatisches Aufladen deaktivieren?',
        turnOff: 'Ausschalten',
        disable: 'Deaktivieren',
        updated: 'Automatisches Aufladen aktualisiert.',
        turnedOff: 'Automatisches Aufladen deaktiviert.',
        manage: 'Verwalten',
        save: 'Speichern',
        saving: 'Wird gespeichert…',
        cancel: 'Abbrechen'
      },
      state: {
        notice: {
          loggedOut: {
            title: 'Nous-Konto verbinden',
            message: 'Melden Sie sich mit Ihrem Nous-Konto an, um hier Guthaben, Tarif und Nutzung zu sehen.',
            action: 'Anmelden'
          },
          openPortal: 'Portal öffnen ↗',
          noCard: {
            title: 'Keine Zahlungsmethode hinterlegt',
            message:
              'Der Kauf von Credits und das automatische Aufladen bleiben deaktiviert, bis eine Karte hinterlegt ist. Fügen Sie im Portal eine hinzu.',
            action: 'Karte hinzufügen ↗'
          }
        },
        paymentMethod: {
          title: 'Zahlungsmethode',
          description: 'Verwalten Sie die Karte für Aufladungen und Abo-Verlängerungen.',
          addAction: 'Zahlungsmethode hinzufügen',
          updateAction: 'Aktualisieren',
          provenance: {
            autoRefill: 'Karte für automatisches Aufladen',
            customerDefault: 'Standardkarte des Kunden',
            subPin: 'Abo-Karte',
            suffix: (label: string) => ` - ${label}`
          }
        },
        buyCredits: {
          description: 'Eine einmalige Abbuchung von Ihrer Karte, die noch heute Ihrem Guthaben gutgeschrieben wird.'
        },
        autoRefill: {
          title: 'Bei niedrigem Guthaben aufladen',
          genericDescription: 'Hält Ihr Guthaben aufgeladen, wenn es unter Ihren Schwellenwert fällt.',
          offPill: 'Aus',
          enabledPill: 'Aktiviert',
          notAvailablePill: '—',
          manageCaption: 'Automatisches Aufladen im Portal verwalten.',
          turnOnCaption: 'Automatisches Aufladen im Portal aktivieren',
          chargesDescription: (reloadTo: string, threshold: string) =>
            `Bucht automatisch ${reloadTo} ab, wenn Ihr Guthaben unter ${threshold} fällt.`,
          distinctCardCaption: (cardLabel: string) =>
            `Automatisches Aufladen belastet ${cardLabel} – im Portal abgleichen`,
          distinctCardFallback: 'eine andere Karte',
          reconcileAction: 'Abgleichen ↗'
        },
        usage: {
          subscriptionCredits: {
            title: 'Abo-Credits',
            barLabel: 'Verbleibende Abo-Credits',
            captionResets: (date: string) => `Wird zurückgesetzt: ${date}`,
            valueOf: (remaining: string, monthly: string) => `${remaining} von ${monthly} übrig`,
            valueOver: (remaining: string, monthly: string, over: string) =>
              `${remaining} von ${monthly} übrig · ${over} darüber`
          },
          topupCredits: {
            title: 'Aufgeladene Credits',
            caption: 'Verfallen nicht'
          },
          monthlyCap: {
            title: 'Monatliches Ausgabenlimit',
            barLabel: 'Genutztes monatliches Ausgabenlimit',
            captionDefault: 'Standardobergrenze',
            captionSpending: 'Monatliche Remote-Ausgaben',
            valueUsed: (spent: string, limit: string) => `${spent} von ${limit} genutzt`
          },
          window: {
            today: 'Heute',
            week: 'Diese Woche',
            month: 'Dieser Monat',
            topTier: 'Große Modelle (monatlich)',
            barLabel: (title: string) => `${title}: genutztes Inklusivvolumen`,
            captionPaused: 'Pausiert: Abo-Zahlung fehlgeschlagen',
            captionPausedOther: 'Pausiert: siehe Abrechnung im Portal',
            captionTopTierUsedUp: 'Monatskontingent aufgebraucht, Credits decken den Rest',
            captionTopTierUsedUpKeepGoingOff:
              'Monatskontingent aufgebraucht, andere enthaltene Modelle funktionieren weiter',
            captionResetsIn: (duration: string) => `Wird in ${duration} zurückgesetzt`,
            captionIncluded: 'Inklusivvolumen',
            valueUsed: (percent: string) => `${percent} genutzt`
          }
        },
        planCard: {
          freeTier: 'Kostenlos',
          chooseAction: 'Auswählen ↗',
          adjustPlanAction: 'Tarif anpassen ↗',
          unavailableCaption: 'Abo-Details sind nicht verfügbar; das Portal kann weiterhin geöffnet werden.',
          downgradeCaption: (tierName: string, when: string) => `Wechselt am ${when} zu ${tierName}.`,
          cancellationCaption: (when: string) => `Endet am ${when}.`,
          renewsCaption: (date: string) => `Verlängert sich ${date}`,
          noSubscriptionCaption: 'Kein aktives Abo – kostenpflichtige Modelle verbrauchen aufgeladene Credits.'
        }
      },
      errors: {
        consentRequired: {
          title: 'Kartenbestätigung erforderlich',
          message: 'Bestätigen Sie diese Karte im Portal für Terminal-Abbuchungen'
        },
        insufficientScope: {
          title: 'Remote-Ausgaben müssen genehmigt werden',
          message:
            'Dafür müssen Remote-Ausgaben erlaubt sein. Starten Sie eine Aufladung, um sie zu erlauben, und versuchen Sie es erneut.'
        },
        remoteSpendingRevoked: {
          title: 'Remote-Ausgaben wurden gestoppt',
          messageByAdmin: 'Ein Administrator hat Remote-Ausgaben für dieses Terminal gestoppt.',
          messageBySelf: 'Sie haben Remote-Ausgaben für dieses Terminal gestoppt.'
        },
        remoteSpendingReconnect: (who: string) =>
          `${who} Verbinden Sie sich unter Einstellungen -> Gateway erneut, um dieses Gerät neu zu autorisieren.`,
        sessionRevoked: {
          title: 'Session abgemeldet',
          message: 'Ihre Session wurde abgemeldet. Melden Sie sich unter Einstellungen → Gateway erneut an.'
        },
        cliBillingDisabled: {
          title: 'Remote-Ausgaben sind deaktiviert',
          message:
            'Remote-Ausgaben sind für dieses Konto deaktiviert – ein Abrechnungsadministrator kann sie auf der Hermes-Agent-Seite des Portals aktivieren.'
        },
        roleRequired: {
          title: 'Administratorrolle erforderlich',
          message:
            'Zum Aufladen ist ein Org-Administrator oder -Inhaber nötig. Fragen Sie einen Administrator oder verwalten Sie es im Portal.'
        },
        idempotencyConflict: {
          title: 'Neue Aufladung starten',
          message:
            '🔴 Dieser Abbuchungsschlüssel wurde bereits für einen anderen Betrag verwendet. Starten Sie eine neue Aufladung.'
        },
        noPaymentMethod: {
          title: 'Keine gespeicherte Karte',
          message:
            '💳 Noch keine gespeicherte Karte für Terminal-Abbuchungen. Richten Sie im Portal eine ein ' +
            '(einmalige Credit-Käufe speichern keine wiederverwendbare Karte).'
        },
        orgAccessDenied: {
          title: 'Org-Zugriff verweigert',
          message: 'Dieses Token ist an keine Organisation gebunden, die Sie verwalten können'
        },
        monthlyCapExceeded: {
          title: 'Monatliches Ausgabenlimit erreicht',
          messageReached: '🔴 Monatliches Ausgabenlimit erreicht.',
          messageHeadroom: (remaining: string) =>
            `🔴 Monatliches Ausgabenlimit erreicht – ${remaining} $ Spielraum übrig.`
        },
        rateLimited: {
          title: 'Zu viele Abbuchungen im Moment',
          message: (mins: number) =>
            mins > 0
              ? `🟡 Zu viele Abbuchungen im Moment (erneut versuchen in ~${mins} Min.). Das ist kein Zahlungsfehler.`
              : '🟡 Zu viele Abbuchungen im Moment. Das ist kein Zahlungsfehler.'
        },
        stripeUnavailable: {
          title: 'Stripe hat Probleme',
          message: (mins: number) =>
            mins > 0
              ? `Stripe hat Probleme – erneut versuchen in ~${mins} Min.`
              : 'Stripe hat Probleme – versuchen Sie es gleich erneut'
        },
        upgradeCapExceeded: {
          title: 'Tägliches Limit für Tarifwechsel erreicht',
          message: 'Tägliches Limit für Tarifwechsel erreicht – versuchen Sie es morgen erneut'
        },
        endpointUnavailable: {
          title: 'Abrechnungs-Endpunkt nicht verfügbar',
          message:
            'Der Abrechnungs-Endpunkt hat eine Nicht-JSON-Antwort zurückgegeben (er ist in diesem Deployment möglicherweise nicht verfügbar).'
        },
        timeout: {
          title: 'Zeitüberschreitung bei der Abrechnungsanfrage',
          message: 'Zeitüberschreitung bei der Abrechnungsanfrage.'
        },
        transport: {
          title: 'Abrechnungsverbindung fehlgeschlagen',
          message: 'Die Abrechnungsanfrage ist fehlgeschlagen, bevor sie das Gateway erreicht hat.'
        },
        default: {
          title: 'Abrechnungsanfrage fehlgeschlagen',
          message: 'Die Abrechnungsanfrage ist fehlgeschlagen.'
        }
      }
    },
    providers: {
      connectAccount: 'Ein Konto verbinden',
      signInCheckFailed: 'Diese Anmeldung konnte nicht geprüft werden',
      haveApiKey: 'Haben Sie stattdessen einen API-Key?',
      intro:
        'Melden Sie sich mit einem Abo an – kein API-Key zum Kopieren. Hermes übernimmt die Browser-Anmeldung für Sie, direkt hier in der App.',
      connected: 'Verbunden',
      collapse: 'Einklappen',
      connectAnother: 'Weiteren Provider verbinden',
      otherProviders: 'Weitere Provider',
      disconnect: 'Trennen',
      disconnectInTerminal: 'Trennen (führt den Entfernungsbefehl im Terminal aus)',
      removeConfirm: provider => `${provider} entfernen?`,
      removeExternalGeneric: provider => `${provider} wird von einer eigenen CLI verwaltet – entfernen Sie ihn dort.`,
      openDefaultProfile: 'Konten des Standardprofils öffnen',
      removeInherited: (provider, command) =>
        `${provider} ist über das Standardprofil angemeldet – trennen Sie die Verbindung dort. \`${command}\` gibt diesem Profil einen eigenen Login.`,
      removeKeyManaged: provider =>
        `${provider} ist über einen API-Key konfiguriert. Entfernen Sie ihn unter API-Keys.`,
      removeTerminalConfirm: (provider, command) =>
        `${provider} trennen? Dadurch wird "${command}" im Terminal ausgeführt, um die Zugangsdaten zu löschen.`,
      removeTerminalRunning: provider => `${provider}-Trennung wird im Terminal ausgeführt…`,
      removedTitle: 'Konto entfernt',
      removedMessage: provider => `${provider} wurde entfernt.`,
      revokeFailedTitle: 'Lokale Anmeldedaten entfernt – Widerruf auf dem Server fehlgeschlagen',
      revokeFailedMessage: provider => `Die lokale Anmeldung für ${provider} wurde entfernt, aber der Widerruf auf dem Server ist fehlgeschlagen.`,
      revokeFailedMessageWithUrl: (provider, url) => `Die lokale Anmeldung für ${provider} wurde entfernt, aber der Widerruf auf dem Server ist fehlgeschlagen. Entziehe den Zugriff unter ${url}.`,
      manageConnections: 'Verbundene Apps verwalten',
      signOutLocal: 'Auf diesem Gerät abmelden',
      disconnectAccount: 'Konto trennen',
      signOutConfirm: 'Andere mit diesem Konto angemeldete Geräte bleiben verbunden.',
      disconnectConfirm: 'Dadurch wird der Zugriff von Hermes beim Anbieter widerrufen und die Anmeldedaten auf diesem Gerät werden entfernt.',
      failedRemove: provider => `${provider} konnte nicht entfernt werden`,
      noProviderKeys: 'Keine Provider-API-Keys verfügbar.',
      searchKeys: 'Provider suchen…',
      noKeysMatch: 'Keine Provider entsprechen Ihrer Suche.',
      localEndpoint: {
        title: 'Lokaler / eigener Endpoint',
        description:
          'Verbinden Sie Hermes mit einem beliebigen OpenAI-kompatiblen Endpunkt (Zyphra, vLLM, llama.cpp, Ollama usw.).'
      },
      loading: 'Provider werden geladen…'
    },
    sessions: {
      loading: 'Archivierte Sessions werden geladen…',
      archivedTitle: 'Archivierte Sessions',
      archivedIntro:
        'Archivierte Chats sind in der Seitenleiste ausgeblendet, behalten aber alle Nachrichten. Alt/⌥+Umschalt/⇧-Klick auf einen Chat in der Seitenleiste archiviert ihn.',
      emptyArchivedTitle: 'Nichts archiviert',
      emptyArchivedDesc: 'Archivieren Sie einen Chat, um ihn hier auszublenden.',
      unarchive: 'Archivierung aufheben',
      deletePermanently: 'Endgültig löschen',
      messages: count => `${count} ${count === 1 ? 'Nachricht' : 'Nachrichten'}`,
      restored: 'Wiederhergestellt',
      deleteConfirm: title => `"${title}" endgültig löschen? Das kann nicht rückgängig gemacht werden.`,
      autoArchiveTitle: 'Veraltete Chats automatisch archivieren',
      autoArchiveDesc:
        'Archiviert automatisch Chats, die Sie eine Weile nicht verwendet haben. Angeheftete Chats werden nie archiviert, und nichts wird gelöscht – archivierte Chats landen nur hier.',
      autoArchiveDaysLabel: 'Archivieren nach',
      autoArchiveDaysUnit: 'Tagen Inaktivität',
      autoArchiveFailed: 'Auto-Archivierung konnte nicht aktualisiert werden',
      defaultDirTitle: 'Standard-Projektordner',
      defaultDirDesc:
        'Neue Sessions starten in diesem Ordner, sofern Sie keinen anderen wählen. Nicht festlegen, um Ihr Home-Verzeichnis zu verwenden.',
      defaultDirUpdated: shortcut =>
        `Standard-Projektordner aktualisiert – starten Sie einen neuen Chat${shortcut ? ` (${shortcut})` : ''}, damit er wirksam wird`,
      defaultsTo: label => `Standardmäßig ${label}.`,
      change: 'Ändern',
      choose: 'Auswählen',
      clear: 'Löschen',
      notSet: 'Nicht festgelegt',
      failedLoad: 'Archivierte Sessions konnten nicht geladen werden',
      unarchiveFailed: 'Archivierung aufheben fehlgeschlagen',
      deleteFailed: 'Löschen fehlgeschlagen',
      updateDirFailed: 'Standardordner konnte nicht aktualisiert werden',
      clearDirFailed: 'Standardordner konnte nicht geleert werden'
    },
    backup: {
      sourceChanged: 'Die Quelladresse hat sich geändert oder konnte nicht geprüft werden. Beginne von vorn, um die Quelle vor der Übertragung zu bestätigen.',
      allowAccessTitle: 'Zugriff auf deine Hermes-Cloud-Maschinen erlauben',
      allowAccessHelp: 'Du bist bei Nous Portal angemeldet. Erlaube diesem Hermes einmal, deine Hermes-Cloud-Maschinen zu öffnen, dann erscheinen sie hier.',
      allowAccess: 'Zugriff auf deine Hermes-Cloud-Maschinen erlauben',
      machinesNotListed: 'Deine Cloud-Maschinen konnten noch nicht aufgelistet werden.',
      newAgentTitle: 'Neue Cloud-Maschine',
      pitchTitle: 'Warum zu Hermes Cloud wechseln?',
      pitchPoints: [
        'Immer an: Deine Agenten arbeiten, antworten und führen Routinen aus, auch wenn dieser Computer schläft oder aus ist.',
        'Nahtlos in der Mobile-App: Chatte mit denselben Agenten samt Verlauf auf deinem Handy.',
        'Überall dieselben Agenten: Desktop, Web und Mobil sprechen mit einem Ort.',
        'Dein Computer bleibt, wie er ist: Das kopiert deine Agenten, es nimmt sie nicht weg.'
      ],
      agentsTitle: 'Zu kopierende Agenten',
      collision: (cloud, name) => `${cloud} hat bereits einen Agenten namens ${name}. Wähle einen neuen Namen für diesen.`,
      invalidName: 'Verwende Kleinbuchstaben, Ziffern, - und _ (nicht „default“).',
      duplicateName: 'Ein anderer Agent hier bekommt bereits diesen Namen.',
      renameLabel: agent => `Neuer Name für ${agent}`,
      copyAgents: (count, cloud) => `${count} ${count === 1 ? 'Agenten' : 'Agenten'} nach ${cloud} kopieren`,
      doneAgents: (count, cloud) =>
        `${count} ${count === 1 ? 'Agent ist' : 'Agenten sind'} jetzt auf ${cloud}, neben den bereits vorhandenen.`,
      signInsAgain: (providers, cloud) =>
        `Melde dich auf ${cloud} erneut bei ${providers} an: Anmeldungen verlassen diesen Computer nie.`,
      notAdded: (name, error) => `Nicht hinzugefügt: ${name}. ${error}`,
      unavailableHere:
        'Für diesen Agenten nicht verfügbar: Seine Einstellungen liegen in einer Remote-Konfiguration statt in einer Einstellungsdatei auf seinem Rechner, und Sicherung und Übertragung kopieren diese Datei.'
    },
    toolsets: {
      loadingConfig: 'Konfiguration wird geladen',
      savedTitle: 'Zugangsdaten gespeichert',
      savedMessage: key => `${key} aktualisiert.`,
      removedTitle: 'Zugangsdaten entfernt',
      removedMessage: key => `${key} entfernt.`,
      failedSave: key => `${key} konnte nicht gespeichert werden`,
      failedRemove: key => `${key} konnte nicht entfernt werden`,
      failedReveal: key => `${key} konnte nicht angezeigt werden`,
      removeConfirm: key => `${key} aus der .env entfernen?`,
      set: 'Festgelegt',
      notSet: 'Nicht festgelegt',
      selectedTitle: 'Provider ausgewählt',
      selectedMessage: provider => `${provider} ist jetzt aktiv.`,
      failedSelect: provider => `${provider} konnte nicht ausgewählt werden`,
      failedLoad: 'Tool-Konfiguration konnte nicht geladen werden',
      noProviderOptions:
        'Dieses Toolset hat keine Provider-Optionen – aktivieren Sie es, und es funktioniert mit Ihrem aktuellen Setup.',
      noProviders: 'Für dieses Toolset sind gerade keine Provider verfügbar.',
      ready: 'Bereit',
      needsSignIn: 'Anmeldung erforderlich',
      needsSetup: 'Setup erforderlich',
      activeBackend: 'Aktiv',
      activeBackendHint: 'Das ist Ihr aktives Backend',
      useBackend: 'Dieses Backend verwenden',
      nousIncluded: 'In einem Nous-Abo enthalten – melden Sie sich im Nous Portal an, um es zu aktivieren.',
      nousAuthNeededTitle: 'Im Nous Portal anmelden',
      nousAuthNeededMessage: provider =>
        `${provider} ist gespeichert, wird aber erst aktiviert, wenn Sie sich im Nous Portal anmelden.`,
      nousAuthSignIn: 'Anmelden',
      nousAuthDoneTitle: 'Nous Portal verbunden',
      nousAuthDoneMessage: 'Ihre Abo-Backends sind jetzt aktiv.',
      nousAuthFailed: 'Die Nous-Portal-Anmeldung wurde nicht abgeschlossen',
      nousAuthFailedMessage: 'Versuchen Sie es erneut.',
      nousAuthTryAgain: 'Erneut versuchen',
      oauthAuthDoneTitle: provider => `${provider} verbunden`,
      oauthAuthDoneMessage: 'Anmeldung abgeschlossen. Dieses Backend ist einsatzbereit.',
      oauthAuthFailed: provider => `Anmeldung bei ${provider} wurde nicht abgeschlossen`,
      noApiKeyRequired: 'Kein API-Key erforderlich.',
      postSetupHint: step =>
        `Dieses Backend braucht eine einmalige Installation (${step}). Läuft auf diesem Rechner – kann ein paar Minuten dauern.`,
      postSetupInstalledHint: 'Installiert. Führen Sie das Setup nur erneut aus, wenn etwas nicht funktioniert.',
      postSetupRun: 'Setup ausführen',
      postSetupRerun: 'Setup erneut ausführen',
      postSetupInstalled: 'Installiert',
      postSetupRunning: 'Wird installiert…',
      postSetupStarting: 'Wird gestartet…',
      postSetupCompleteTitle: 'Setup abgeschlossen',
      postSetupCompleteMessage: step => `${step} installiert.`,
      postSetupErrorTitle: 'Setup mit Fehlern abgeschlossen',
      postSetupErrorMessage: step => `Prüfen Sie das ${step}-Protokoll.`,
      postSetupOpenLogs: 'Logs öffnen',
      postSetupRunAgain: 'Erneut ausführen',
      postSetupFailed: step => `Das ${step}-Setup konnte nicht ausgeführt werden`,
      webSearchActive: backend => `Suche: ${backend}`,
      webExtractActive: backend => `Extrahieren: ${backend}`,
      webCapabilityUnset: 'nicht festgelegt',
      webUseForSearch: 'Für die Suche verwenden',
      webUseForExtract: 'Für Extrahieren verwenden',
      webUsedForSearch: 'Such-Backend',
      webUsedForExtract: 'Extraktions-Backend',
      webCapabilitySelectedMessage: (provider, capability) =>
        `${provider} übernimmt jetzt ${capability === 'search' ? 'die Websuche' : 'das Extrahieren von Webinhalten'}.`,
      failedSelectCapability: provider => `${provider} konnte nicht festgelegt werden`,
      loadingModels: 'Modellkatalog wird geladen…',
      modelSectionTitle: 'Modell',
      modelCount: count => `${count} Modell${count === 1 ? '' : 'e'}`,
      modelInUse: 'In Verwendung',
      modelDefault: 'Standard',
      modelInactiveHint: 'Wählen Sie zuerst dieses Backend aus, um sein Modell zu ändern.',
      modelSelectedTitle: 'Modell ausgewählt',
      modelSelectedMessage: model => `${model} gilt für neue Sessions.`,
      failedSelectModel: model => `${model} konnte nicht ausgewählt werden`,
      terminalBackend: {
        sectionTitle: 'Ausführungs-Backend',
        loading: 'Ausführungs-Backends werden geprüft…',
        failedLoad: 'Terminal-Backends konnten nicht geladen werden',
        ready: 'Bereit',
        needsSetup: 'Setup erforderlich',
        unavailable: 'Nicht verfügbar',
        inUse: 'In Verwendung',
        selectedTitle: 'Backend ausgewählt',
        selectedMessage: backend => `Terminal-Befehle laufen jetzt über ${backend}. Gilt für neue Sessions.`,
        failedSelect: backend => `${backend} konnte nicht ausgewählt werden`,
        needsSetupHint:
          'Sie können dieses Backend jetzt auswählen – Befehle schlagen fehl, bis das Setup abgeschlossen ist.',
        needsSetupConfirmTitle: (backend: string) => `${backend} trotzdem auswählen?`,
        needsSetupConfirmDescription: (detail: string) =>
          `${detail} Sessions, die nach dieser Änderung starten, haben keine Terminal- oder Datei-Tools, bis die Einrichtung abgeschlossen ist.`,
        needsSetupConfirmDescriptionGeneric:
          'Dieses Backend ist noch nicht eingerichtet. Sessions, die nach dieser Änderung starten, haben keine Terminal- oder Datei-Tools, bis die Einrichtung abgeschlossen ist.',
        needsSetupConfirmAction: 'Trotzdem auswählen',
        unavailableTitle: 'Terminalbefehle sind nicht verfügbar',
        unavailableMessage: backend =>
          `Hermes kann gerade keine Shell-Befehle ausführen: ${backend} ist nicht bereit. Wechseln Sie zu Lokal oder schließen Sie die Einrichtung von ${backend} ab und versuchen Sie es erneut.`,
        openBackendSettings: 'Terminal-Einstellungen öffnen',
        useLocal: 'Lokal verwenden',
        switchedToLocal: 'Terminalbefehle laufen jetzt lokal. Gilt für neue Sessions.'
      },
      browserRealProfile: {
        unavailable:
          'Nicht verfügbar: Auf dem Rechner, auf dem Hermes läuft, ist weder Chrome, Edge, Brave noch Chromium als Standardbrowser eingestellt, daher gibt es kein Profil zum Kopieren. Cloud-Agenten haben nie eines.',
        unavailableNoProfile:
          'Noch nicht verfügbar: Der Standardbrowser auf dem Rechner, auf dem Hermes läuft, wurde noch nie geöffnet und hat daher kein Profil zum Kopieren. Öffnen Sie ihn einmal, um eines anzulegen, und kommen Sie dann zurück.',
        label: 'Mein echtes Browser-Profil verwenden',
        description:
          'Kopiert die Anmeldungen und Cookies Ihres Browsers in einen verwalteten Schnappschuss, mit dem der Agent browst, und meldet auch den In-App-Browser damit an. Ihr Live-Profil wird nie direkt geöffnet. Gilt für neue Sessions.',
        enabledTitle: 'Echtes Profil-Browsen aktiv',
        enabledMessage: 'Neue Sessions browsen mit einem Schnappschuss Ihres Browserprofils.',
        disabledTitle: 'Echtes Profil-Browsen deaktiviert',
        disabledMessage:
          'Der Profil-Schnappschuss wird gelöscht und der In-App-Browser davon abgemeldet; neue Sessions verwenden einen sauberen Browser.',
        failedSave: 'Die Echtes-Profil-Einstellung konnte nicht gespeichert werden',
        reimportSignins: 'Anmeldungen erneut importieren',
        importingSignins: 'Anmeldungen werden importiert…',
        signinsImportedTitle: 'Anmeldungen im In-App-Browser',
        signinsImported: count =>
          `In-App-Browser mit ${count} Cookie${count === 1 ? '' : 's'} aus Ihrem Browserprofil angemeldet.`,
        signinsRemote:
          'Dieses Backend läuft auf einem anderen Rechner, daher wird sein Browserprofil nicht in den In-App-Browser importiert.',
        signinsFailed: 'Anmeldungen konnten nicht in den In-App-Browser importiert werden',
        picker: {
          browserLabel: 'Browser',
          browserDescription: 'Der installierte Browser, dessen Anmeldungen der Agent verwendet.',
          profileLabel: 'Browserprofil',
          profileDescription: 'Das Profil in diesem Browser. Seine Cookies bestimmen, als wer der Agent angemeldet ist.',
          systemDefault: 'Systemstandard',
          systemDefaultNamed: (browser: string) => `Systemstandard (${browser})`,
          lastUsed: 'Zuletzt verwendet',
          lastUsedNamed: (profile: string) => `Zuletzt verwendet (${profile})`,
          notInstalled: 'Nicht installiert',
          noProfile: 'Nie geöffnet',
          noAccess: 'Kein Zugriff',
          noAccessHelp: (browser: string) =>
            `Hermes kann die Dateien von ${browser} nicht lesen. Korrigieren Sie die Berechtigungen oder wählen Sie einen anderen Browser.`,
          failedLoad: 'Die Browser auf diesem Rechner konnten nicht aufgelistet werden',
          browsingAs: (target: string) => `Browst als ${target}`
        },
        prompt: {
          title: 'Auf Ihren Websites angemeldet bleiben',
          body: 'Lassen Sie Hermes mit einem Schnappschuss Ihres Browserprofils browsen, damit Websites bereits angemeldet öffnen, für den Agenten und im In-App-Browser.',
          bulletSnapshot: 'Cookies und Anmeldungen werden in einen verwalteten Schnappschuss kopiert.',
          bulletLiveProfile: 'Ihr Live-Browserprofil wird nie direkt geöffnet.',
          bulletLocal: 'Nichts verlässt diesen Computer.',
          bulletTarget: (target: string) => `Verwendet ${target}. Jederzeit in den Einstellungen änderbar.`,
          dontShowAgain: 'Nicht mehr anzeigen',
          notNow: 'Jetzt nicht',
          enable: 'Mein Profil verwenden'
        }
      }
    }
  },
  skills: {
    inventoryScopeHint:
      'Installationen gelten für den ausgewählten Agenten und Rechner. Agentenspezifische Tool-Aktivierung und Anpassungen finden Sie in den Agenten-Einstellungen. Gehostete Connector-Konten werden von Agenten geteilt, die dasselbe Nous-Konto verwenden.',
    agentScopeHint:
      'Änderungen gelten nur für diesen Agenten. Bestehende Unterhaltungen behalten ihre aktuellen Tools.',
    toolSecretsHint:
      'API-Schlüssel, Endpunkte und Anbieter, die dieser Agent nutzt. Anbieter-Anmeldungen können zwischen Agenten geteilt werden; gehostete Connector-Konten werden von Agenten geteilt, die dasselbe Nous-Konto verwenden.',
    openAgentSettings: 'Profileinstellungen',
    openToolLibrary: 'Tool-Bibliothek durchsuchen',
    remotePluginHint:
      'Öffnen Sie dieses Profil auf seinem Gateway, um seine Plugins zu verwalten. Die Plugin-Installation verwendet das verbundene Gateway.',
    showAllToolsets: (count: number) => `Alle ${count} anzeigen`,
    tabSkills: 'Skills',
    tabToolsets: 'Tools',
    configuringProfile: 'Konfiguriert:',
    all: 'Alle',
    searchSkills: 'Skills durchsuchen...',
    searchToolsets: 'Tools durchsuchen...',
    refresh: 'Skills aktualisieren',
    refreshing: 'Skills werden aktualisiert',
    loading: 'Fähigkeiten werden geladen...',
    noSkillsTitle: 'Keine Skills gefunden',
    noSkillsDesc: 'Versuchen Sie eine breitere Suche oder eine andere Kategorie.',
    noToolsetsTitle: 'Keine Toolsets gefunden',
    noToolsetsDesc: 'Versuchen Sie eine breitere Suchanfrage.',
    noDescription: 'Keine Beschreibung.',
    configured: 'Konfiguriert',
    needsKeys: 'Benötigt Keys',
    visionModelHint:
      'Vision verwendet Ihre Hilfsmodell-Konfiguration – das bildfähige Modell wird dort gewählt, nicht hier pro Provider.',
    visionModelLink: 'Vision-Modell in Einstellungen → Modelle wählen',
    toolsetsEnabled: (enabled, total) => `${enabled}/${total} Toolsets aktiviert`,
    configureToolset: label => `${label} konfigurieren`,
    toggleToolset: (label, enabled) => `Toolset ${label} ${enabled ? 'einschalten' : 'ausschalten'}`,
    skillsLoadFailed: 'Skills konnten nicht geladen werden',
    toolsetsRefreshFailed: 'Toolsets konnten nicht aktualisiert werden',
    skillEnabled: 'Skill aktiviert',
    skillDisabled: 'Skill deaktiviert',
    toolsetEnabled: 'Toolset aktiviert',
    toolsetDisabled: 'Toolset deaktiviert',
    appliesToNewSessions: name => `${name} gilt für neue Sessions.`,
    failedToUpdate: name => `${name} konnte nicht aktualisiert werden`,
    sortMostUsed: 'Am häufigsten genutzt',
    sortAlpha: 'A–Z',
    sortMostUsedDesc: '↓ Am häufigsten genutzt',
    sortLeastUsedAsc: '↑ Am seltensten genutzt',
    enableAll: 'Alle aktivieren',
    disableAll: 'Alle deaktivieren',
    disableUnused: 'Unbenutzte deaktivieren',
    bulkUpdated: count => `${count} ${count === 1 ? 'Element' : 'Elemente'} für neue Sessions aktualisiert.`,
    bulkNoChange: 'Nichts zu ändern.',
    usageCount: count => `${count}× verwendet`,
    provenance: {
      agent: 'Gelernt',
      bundled: 'Integriert',
      hub: 'Hub'
    },
    emptyNoneFound: noun => `Kein ${noun} gefunden`,
    emptyNothingMatches: query => `Nichts passt zu “${query}”.`,
    emptyNoneAvailable: noun => `Noch kein ${noun} verfügbar.`,
    changesApplyNewSessions: 'Änderungen gelten für neue Sessions.',
    skillUpdated: 'Skill aktualisiert',
    edit: 'Bearbeiten',
    lock: 'Sperren',
    locked: 'Gesperrt',
    lockHint:
      'Der Agent kann diesen Skill nicht ändern, solange er gesperrt ist. Du kannst ihn weiterhin selbst bearbeiten.',
    unlockedHint: 'Sperren, damit der Agent diesen Skill nicht ändert. Du kannst ihn weiterhin selbst bearbeiten.',
    archive: 'Archivieren',
    skillArchivedTitle: 'Skill archiviert',
    skillArchivedMessage: 'Wiederherstellbar über „hermes curator restore“.',
    tabPlugins: 'Plugins',
    plugins: {
      agentTitle: 'Agent-Plugins',
      agentBlurb: 'Erweitert den Agenten für das gewählte Profil — Tools, Hooks, Anbieter. Wirkt nach einem Gateway-Neustart.',
      pageBlurb: 'Ein Plugin kann diese App, den Agent oder beides erweitern – jede Hälfte hat einen eigenen Schalter.',
      halfDesktop: 'Desktop',
      halfDesktopHint: 'diese App, gleich für jedes Profil',
      halfAgent: 'Agent',
      halfAgentIn: profile => `Agent in ${profile}`,
      defaultProfile: 'Hermes (Standard)',
      kindAgent: 'Agent',
      kindDesktop: 'Desktop',
      kindBoth: 'Agent + Desktop',
      installAgentHere: 'Hier installieren',
      installAgentHereTip: profile =>
        `Die Desktop-Hälfte ist in dieser App geladen, aber die Agent-Hälfte ist in ${profile} nicht installiert. Installieren Sie sie dort.`,
      installAgentHereNoOrigin:
        'Die Agent-Hälfte ist in diesem Profil nicht installiert, und dieses Paket wurde von Hand hineinkopiert (kein Katalogeintrag und kein Git-Remote), daher kann es nicht von hier aus installiert werden. Kopieren Sie seinen Ordner ins Profil oder installieren Sie es neu aus Git.',
      desktopHalfPending: 'wird kopiert…',
      desktopHalfPendingTip:
        'Dieses Paket enthält eine Desktop-Hälfte, die noch nicht in die App kopiert wurde. Verwenden Sie „Erneut scannen“ oder starten Sie die App neu.',
      desktopHalfRemote: 'nicht verfügbar (Remote-Backend)',
      desktopHalfRemoteTip:
        'Die Desktop-Hälfte dieses Pakets liegt auf der Festplatte des Remote-Backends, die diese App nicht lesen kann. Um sie hier zu nutzen, führen Sie „Aus Git installieren“ mit der Repository-URL des Pakets und aktiviertem Desktop-Ziel aus – dadurch wird die Desktop-Hälfte auf diesen Rechner geklont.',
      emptyAll: 'Noch keine Plugins.',
      empty: 'Für dieses Profil sind keine Agent-Plugins installiert.',
      emptyHint: 'Durchsuchen Sie unten den Katalog und installieren Sie ein geprüftes Plugin mit einem Klick.',
      loadFailed: 'Agent-Plugins konnten nicht geladen werden',
      toggleFailed: name => `${name} konnte nicht umgeschaltet werden`,
      restartRequired: 'Neustart erforderlich',
      restartRequiredTip: 'Starten Sie Hermes neu, damit dieses Plugin wirksam wird.',
      restartRequiredToast: (name: string) => `${name} ist aktiviert. Starten Sie Hermes neu, damit es wirksam wird.`,
      restartRequiredBanner: (count: number, names: string) =>
        count === 1
          ? `${names} erfordert einen Neustart von Hermes, um wirksam zu werden.`
          : `${count} Plugins erfordern einen Neustart von Hermes, um wirksam zu werden: ${names}.`,
      toolsetOn: (name: string, profile: string) => `${name}-Agent-Tools für ${profile} aktiviert`,
      toolsetOff: (name: string, profile: string) => `${name}-Agent-Tools für ${profile} deaktiviert`,
      toolsetToggleFailed: (name: string) =>
        `Die ${name}-Agent-Tools konnten nicht umgeschaltet werden; das Desktop-Panel bleibt unverändert`,
      legacyBackend:
        'Dieses Backend ist älter als schlüsseladressierte Plugin-Schalter — aktualisieren Sie Hermes, um es hier zu verwalten.',
      portableBadge: 'tragbar',
      serverStates: {
        connected: 'verbunden',
        app_not_running: 'App läuft nicht',
        hermes_not_connected: 'MCP-Verbindung fehlt',
        endpoint_unavailable: 'Endpunkt nicht verfügbar',
        no_interactive_session: 'keine interaktive Session',
        version_too_old: 'Version zu alt',
        missing_app: 'App fehlt',
        unsupported_gpu: 'GPU nicht unterstützt',
        unknown: 'Status unbekannt'
      },
      alreadyInstalled: name => `${name} ist in diesem Profil bereits installiert.`,
      catalogProvenance: sha => `Aus dem Hermes-Katalog installiert${sha ? ` am Pin ${sha}` : ''}.`,
      pinnedProvenance: sha =>
        `An Commit ${sha} gepinnt. Updates werden abgelehnt, bis es mit einem neuen Pin neu installiert wird.`,
      pinnedBadge: sha => `gepinnt @ ${sha}`,
      ...dePluginUpdate,
      ...dePluginUpdateAll,
      ...deDesktopHalf,
      ...dePluginPreviewAccess,
      uninstall: 'Deinstallieren',
      uninstallTip: (name: string, profile: string) => `${name} aus ${profile} deinstallieren`,
      uninstallConfirmTitle: (name: string) => `${name} deinstallieren?`,
      uninstallConfirmBody: (name: string, profile: string) =>
        `Dadurch werden die Dateien des Plugins aus dem Profil ${profile} gelöscht. Eine mitgelieferte Desktop-Hälfte wird ebenfalls entfernt. Sie können es jederzeit aus dem Katalog oder aus Git neu installieren.`,
      uninstallFailed: (name: string) => `${name} konnte nicht deinstalliert werden`,
      uninstalled: (name: string) => `${name} deinstalliert. Starten Sie das Gateway neu, um es zu entladen.`,
      uninstallDesktopTip: (name: string) => `${name} aus dieser App deinstallieren`,
      uninstallDesktopConfirmBody: (name: string) =>
        `Dadurch wird ${name} aus dem Ordner desktop-plugins auf diesem Computer gelöscht und sofort entladen. Sie können es jederzeit aus Git neu installieren oder den Ordner zurücklegen.`,
      uninstalledDesktop: (name: string) => `${name} deinstalliert.`,
      deepLinkErrorTitle: 'Plugin-Installationslink abgelehnt',
      deepLinkCatalogInvalidName: 'Der Katalogname im Link fehlt oder ist ungültig.',
      deepLinkCatalogUnknown: (name: string) =>
        `\u201E${name}\u201C ist nicht im Hermes-Plugin-Katalog. Es wurde nichts installiert.`,
      deepLinkCatalogUnavailable:
        'Der Hermes-Plugin-Katalog konnte nicht geladen werden. Prüfen Sie Ihre Verbindung und öffnen Sie den Link erneut.',
      settingsToggle: (name: string) => `Einstellungen: ${name}`,
      settingsForm: {
        save: 'Einstellungen speichern',
        saved: (name: string) => `Einstellungen von ${name} gespeichert.`,
        saveFailed: (name: string) => `Einstellungen von ${name} konnten nicht gespeichert werden`,
        required: 'Erforderlich',
        secretSet: '•••••••• (gesetzt)',
        secretStoredAs: (env: string) =>
          `Wird in der .env des Profils als ${env} gespeichert, nie in config.yaml; leer lassen, um den aktuellen Wert zu behalten.`
      }
    },
    officialCatalog: 'Verfügbar zum Installieren',
    officialPill: 'Offiziell',
    hub: {
      searchPlaceholder: 'Skill-Hub durchsuchen',
      search: 'Suchen',
      searching: 'Wird gesucht...',
      connectingHubs: 'Verbindung zu Skill-Hubs wird hergestellt…',
      connectedHubs: 'Verbundene Hubs:',
      featured: 'Empfohlene Skills',
      landingHint:
        'Durchsuchen Sie den Hub nach installierbaren Skills aus dem offiziellen Index, von GitHub und aus Community-Quellen.',
      noResults: 'Im Hub wurden keine passenden Skills gefunden.',
      resultCount: (count, ms) => `${count} Result${count === 1 ? '' : 'ate'}${ms !== null ? ` in ${ms}ms` : ''}`,
      timedOut: sources => `Zeitüberschreitung: ${sources}`,
      installed: 'Installiert',
      install: 'Installieren',
      installing: 'Wird installiert...',
      uninstall: 'Deinstallieren',
      uninstalling: 'Wird deinstalliert...',
      updateAll: 'Installierte aktualisieren',
      updating: 'Wird aktualisiert...',
      preview: 'Vorschau',
      scan: 'Scannen',
      scanning: 'Wird gescannt...',
      close: 'Schließen',
      files: 'Dateien',
      noReadme: 'Dieser Skill hat keine SKILL.md-Vorschau.',
      trust: {
        builtin: 'integriert',
        trusted: 'vertraut',
        community: 'Community'
      },
      verdictSafe: 'Sicher',
      verdictCaution: 'Vorsicht',
      verdictDangerous: 'Gefährlich',
      policyAllow: 'Installation erlaubt',
      policyAsk: 'Vor der Installation prüfen',
      policyBlock: 'Installation durch Richtlinie blockiert',
      findings: count => `${count} Befund${count === 1 ? '' : 'e'}`,
      noFindings: 'Keine Sicherheitsbefunde.',
      installStarted: name => `${name} wird installiert...`,
      uninstallStarted: name => `${name} wird deinstalliert...`,
      uninstallConfirmTitle: name => `${name} entfernen?`,
      uninstallConfirmBody: name =>
        `${name} wird von diesem Agenten entfernt. Du kannst es später erneut aus dem Skill-Hub installieren.`,
      updateOneUnsupported:
        'Das Hermes, auf dem dieser Agent läuft, ist zu alt, um einen einzelnen Skill zu aktualisieren. Verwende „Installierte aktualisieren“ oder aktualisiere dieses Hermes.',
      updateSkillStarted: name => `${name} wird aktualisiert...`,
      updateStarted: 'Installierte Skills werden aktualisiert...',
      actionFailed: 'Skill-Aktion fehlgeschlagen',
      installBlockedTitle: name => `${name} konnte nicht installiert werden`,
      installBlockedMessage: (findings, unverified) =>
        `Der Sicherheitsscan hat ${findings > 0 ? `${findings} Punkt${findings === 1 ? '' : 'e'}` : 'riskante Muster'} zur Prüfung markiert${unverified ? ' und der Skill stammt aus einer unbestätigten Quelle' : ''}. Lesen Sie den Scan, bevor Sie dem Autor vertrauen.`,
      viewScan: 'Scan ansehen',
      openLog: 'Log öffnen',
      actionLog: 'Aktionsprotokoll',
      alreadyInstalled: (name: string) => `"${name}" ist bereits installiert`,
      loadFailed: 'Skill-Hub konnte nicht geladen werden',
      previewFailed: 'Skill-Vorschau fehlgeschlagen',
      scanFailed: 'Sicherheitsscan fehlgeschlagen',
      searchFailed: 'Hub-Suche fehlgeschlagen'
    }
  },
  starmap: {
    title: 'Speichergraph',
    subtitle: (nodes, clusters) => `${nodes} Skills in ${clusters} Kategorien`,
    close: 'Speichergraph schließen',
    refresh: 'Aktualisieren',
    memory: 'Speicher',
    filterAll: 'Alle',
    filterUsed: 'Verwendet',
    filterLearned: 'Gelernt',
    viewGraph: 'Graph',
    loadFailed: 'Speichergraph konnte nicht geladen werden',
    loading: 'Wird geladen…',
    emptyTitle: 'Noch nichts gelernt',
    emptyDesc: 'Sobald Hermes Skills und Erinnerungen zu Ihrer Arbeit aufbaut, erscheinen sie hier.',
    share: 'Map teilen',
    shareHint:
      'Kopieren Sie den Code, um diese Map zu teilen, oder fügen Sie einen ein, um sie zu laden. Er enthält nur das Layout, nicht Ihren Speicher oder Skill-Text.',
    shareTitle: 'Map importieren / exportieren',
    sharePlaceholder: 'Einen Map-Code einfügen…',
    copy: 'Map-Code kopieren',
    copied: 'Kopiert!',
    importMap: 'Eine Map importieren',
    importBtn: 'Laden',
    importEmpty: 'Fügen Sie einen Map-Code ein, um ihn zu laden.',
    importSuccess: nodes => `Eine Map mit ${nodes} ${nodes === 1 ? 'Knoten' : 'Knoten'} geladen.`,
    importedBadge: 'importierte Map',
    resetToMine: 'Zurück zu meiner Map'
  },
  agents: {
    extendedTranscript: 'Extended Transcript',
    transcriptTruncated: 'Zeigt die letzten 16 KiB',
    transcriptUnavailable: 'Live-Transcript nicht verfügbar',
    close: 'Agents schließen',
    title: 'Spawn-Baum',
    subtitle: 'Live-Subagent-Aktivität für die aktuelle Runde.',
    emptyTitle: 'Keine Live-Subagents',
    emptyDesc: 'Sobald eine Runde Arbeit delegiert, streamen die Unter-Agents ihren Fortschritt hierher.',
    running: 'Läuft',
    failed: 'Fehlgeschlagen',
    done: 'Fertig',
    streaming: 'Streaming',
    files: 'Dateien',
    moreFiles: count => `+${count} weitere Dateien`,
    moreAgents: count => `+${count} weitere Agents`,
    queued: 'In der Warteschlange',
    waitingActivity: 'Warten auf Aktivität',
    steer: 'Steuern',
    steerPlaceholder: 'Anweisungen für diesen Subagent',
    steerQueued: 'Für den nächsten Checkpoint eingereiht',
    stopRequested: 'Stopp angefordert',
    requestRejected: 'Der Subagent hat die Anfrage nicht angenommen',
    requestUnconfirmed: 'Zustellung unbestätigt. Prüfe den Fortschritt des Subagenten, bevor du die Anfrage erneut sendest.',
    steerUnavailable: 'Hermes kann auf dem Rechner dieses Chats keine Subagenten steuern. Aktualisiere es dort, wo dieser Chat läuft.',
    stopUnavailable: 'Hermes kann auf dem Rechner dieses Chats keinen einzelnen Subagenten stoppen. Aktualisiere es dort, wo dieser Chat läuft, oder stoppe den ganzen Durchlauf.',
    delegation: index => `Delegation ${index}`,
    workers: count => `${count} Worker`,
    workersActive: count => `${count} aktiv`,
    agentsCount: count => `${count} ${count === 1 ? 'Agent' : 'Agents'}`,
    activeCount: count => `${count} aktiv`,
    failedCount: count => `${count} fehlgeschlagen`,
    toolsCount: count => `${count} ${count === 1 ? 'Tool' : 'Tools'}`,
    filesCount: count => `${count} Dateien`,
    updatedAgo: age => `vor ${age} aktualisiert`,
    ageNow: 'jetzt',
    ageSeconds: seconds => `vor ${seconds}s`,
    ageMinutes: minutes => `vor ${minutes}m`,
    ageHours: hours => `vor ${hours}h`,
    ageDays: days => `vor ${days}d`,
    durationSeconds: seconds => `${seconds}s`,
    durationMinutes: (minutes, seconds) => `${minutes}m ${seconds}s`,
    tokens: value => `${value} Tok`
  },
  commandCenter: {
    close: 'Command Center schließen',
    paletteTitle: 'Befehlspalette',
    back: 'Zurück',
    searchPlaceholder: 'Sessions, Ansichten und Aktionen durchsuchen',
    goTo: 'Wechseln zu',
    goToSession: 'Zur Session gehen',
    branches: 'Branches',
    projects: 'Projekte',
    openFolder: 'Ordner als Projekt öffnen…',
    openFolderAt: path => `Ordner als Projekt öffnen — ${path}`,
    newSessionInProject: project => `Neue Session in ${project}`,
    commands: 'Befehle',
    startInBranch: branch => `Neue Konversation in ${branch}`,
    commandCenter: 'Command Center',
    appearance: 'Darstellung',
    settings: 'Einstellungen',
    allAgents: 'Alle Agenten',
    agentLabel: 'Agent',
    portalBilling: 'Abrechnung und Guthaben werden im Portal verwaltet',
    status: 'Status',
    troubleshooting: 'Fehlerbehebung',
    logs: 'Protokolle',
    thisDevice: 'Dieses Gerät',
    activeChats: 'Aktive Chats',
    versionLabel: 'Version',
    changeTheme: 'Design wechseln',
    changeColorMode: 'Farbmodus wechseln…',
    pets: {
      title: 'Pets',
      placeholder: 'Pets suchen…',
      loading: 'Petdex-Galerie wird geladen…',
      error: 'Die Petdex-Galerie konnte nicht erreicht werden.',
      staleBackend: 'Starten Sie Hermes neu, um Pets zu verwenden – das Backend ist älter als diese Funktion.',
      empty: 'Keine passenden Pets.',
      turnOff: 'Ausschalten',
      turnOn: 'Einschalten',
      installed: 'Installiert',
      generatedTag: 'Generiert',
      adoptFailed: 'Dieses Pet konnte nicht adoptiert werden.',
      toggleFailed: enabled => `Das Pet konnte nicht ${enabled ? 'eingeschaltet' : 'ausgeschaltet'} werden.`,
      noneAvailable: 'Keine Pets verfügbar — wählen Sie weiter unten eines zum Installieren aus.',
      otherConnection: machine => `Dieser Chat läuft auf ${machine}. Wechseln Sie zu ${machine}, um dessen Pet zu ändern.`,
      unclearConnection: 'Es ist nicht klar, auf welchem Rechner dieser Chat läuft. Öffnen Sie einen anderen Chat, um das Pet zu ändern.',
      madeElsewhere: machine => `Dieses Pet wurde auf ${machine} erstellt. Wechseln Sie zu ${machine}, um es fertigzustellen.`
    },
    generatePet: {
      title: 'Ein Pet generieren',
      placeholder: 'Beschreiben Sie ein Pet zum Generieren…',
      promptHint: 'Geben Sie eine Beschreibung ein und drücken Sie dann Enter, um vier Designs zu entwerfen.',
      readyHint: 'Drücken Sie Enter, um aus Ihrer Beschreibung vier Designs zu entwerfen.',
      generate: 'Generieren',
      generating: 'Wird generiert…',
      retry: 'Erneut versuchen',
      hatch: 'Schlüpfen',
      spawning: 'Wird erzeugt…',
      hatching: 'Ihr Pet schlüpft…',
      hatchingSub: 'Wir erwecken es zum Leben…',
      hatched: 'Es ist geschlüpft!',
      hatchRow: (_state, done, total) => `Frame ${done} von ${total} wird gezeichnet…`,
      hatchComposing: 'Es wird zusammengesetzt…',
      hatchSaving: 'Fast geschafft…',
      namePlaceholder: 'Geben Sie Ihrem Pet einen Namen',
      staleBackend: 'Aktualisieren Sie Hermes, um Pets zu generieren.',
      backgroundHint: 'Sie können dieses Fenster schließen – Hermes benachrichtigt Sie, wenn es fertig ist.',
      slowProviderHint: 'Das kann mehrere Minuten dauern',
      remix: 'Remixen',
      remixConfirmTitle: 'Dieses Design remixen?',
      remixConfirmBody:
        'Das erzeugt einen neuen Satz an Entwürfen und verwendet dieses als Ausgangspunkt. Das kann mehrere Minuten dauern.',
      genericError: 'Generierung fehlgeschlagen – versuchen Sie es erneut oder wählen Sie einen Vorschlag.',
      referenceImageTooLarge: 'Das Referenzbild ist zu groß. Verwenden Sie eines unter 16 MB.',
      referenceImageInvalid: 'Das Referenzbild konnte nicht gelesen werden. Probieren Sie ein PNG, JPG, WebP oder GIF.',
      adopt: 'Adoptieren',
      startOver: 'Neu beginnen'
    },
    installTheme: {
      title: 'Design installieren…',
      pageTitle: 'Design installieren',
      placeholder: 'VS Code Marketplace durchsuchen...',
      loading: 'Marketplace wird durchsucht...',
      error: 'Der Marketplace konnte nicht erreicht werden.',
      empty: 'Keine passenden Designs.',
      install: 'Installieren',
      installing: 'Wird installiert...',
      installed: 'Installiert',
      installs: count => `${count} Installationen`
    },
    settingsFields: 'Einstellungsfelder',
    mcpServers: 'MCP-Server',
    archivedChats: 'Archivierte Chats',
    sections: {
      maintenance: 'Wartung',
      sessions: 'Sessions',
      system: 'System',
      usage: 'Nutzung'
    },
    nav: {
      newChat: {
        title: 'Neue Session',
        detail: 'Eine neue Session starten'
      },
      settings: {
        title: 'Einstellungen',
        detail: 'Hermes Desktop konfigurieren'
      },
      capabilities: {
        title: 'Fähigkeiten',
        detail: 'Skills, Tools, MCP-Server und Plugins'
      },
      messaging: {
        title: 'Messaging',
        detail: 'Telegram, Slack, Discord und mehr einrichten'
      },
      artifacts: {
        title: 'Artefakte',
        detail: 'Generierte Ausgaben durchstöbern'
      }
    },
    sectionEntries: {
      sessions: {
        title: 'Sessions-Bereich',
        detail: 'Sessions durchsuchen, anpinnen und verwalten'
      },
      system: {
        title: 'System-Bereich',
        detail: 'Gateway-Status, Logs, Neustart/Update'
      },
      usage: {
        title: 'Nutzungs-Bereich',
        detail: 'Token- und Skill-Aktivität'
      }
    },
    providerNavigate: 'Navigieren',
    providerSessions: 'Sessions',
    refresh: 'Aktualisieren',
    refreshing: 'Wird aktualisiert...',
    noResults: 'Keine passenden Ergebnisse gefunden.',
    pinSession: 'Session anpinnen',
    unpinSession: 'Session lösen',
    exportSession: 'Session exportieren',
    deleteSession: 'Session löschen',
    noSessions: 'Noch keine Sessions.',
    gatewayRunning: 'Messaging-Gateway läuft',
    gatewayStopped: 'Messaging-Gateway gestoppt',
    hermesActiveSessions: (version, count) => `Hermes ${version} · Aktive Sessions ${count}`,
    restartGateway: 'Gateway neu starten',
    openBrowser: 'Browser umschalten',
    toggleBrowser: 'Browser umschalten',
    gatewayRestartFailed: 'Gateway-Neustart fehlgeschlagen.',
    sharedGatewayRestartTitle: 'Gemeinsames Gateway neu starten?',
    sharedGatewayRestartDescription: bots => `Alle Bots auf diesem Gerät verbinden sich neu: ${bots}`,
    sharedGatewayRestartConfirm: 'Alle neu starten',
    sharedGatewayRestarted: count => `Gemeinsames Gateway neu gestartet (${count} ${count === 1 ? 'Bot' : 'Bots'})`,
    updateHermes: 'Hermes aktualisieren',
    reloadWindow: 'Fenster neu laden',
    actionRunning: 'läuft',
    actionDone: 'fertig',
    actionFailed: 'fehlgeschlagen',
    actionStartedWaiting: 'Aktion gestartet, wartet auf Status…',
    loadingStatus: 'Status wird geladen...',
    recentLogs: 'Letzte Logs',
    noLogs: 'Noch keine Logs geladen.',
    days: count => `${count} T`,
    statSessions: 'Sessions',
    statApiCalls: 'API-Aufrufe',
    statTokens: 'Token ein/aus',
    loadingUsage: 'Nutzung wird geladen...',
    noUsage: period => `In den letzten ${period} Tagen keine Nutzung.`,
    retry: 'Erneut versuchen',
    dailyTokens: 'Tägliche Token',
    input: 'Eingang',
    output: 'Ausgang',
    noDailyActivity: 'Keine Tagesaktivität.',
    topModels: 'Top-Modelle',
    noModelUsage: 'Noch keine Model-Nutzung.',
    topSkills: 'Top-Skills',
    noSkillActivity: 'Noch keine Skill-Aktivität.',
    actions: count => `${count} Aktionen`,
    logFile: 'Logdatei',
    logLevel: 'Stufe',
    logSearchPlaceholder: 'Logs durchsuchen…',
    maintenance: {
      runOps: 'Diagnose',
      doctor: 'Doctor ausführen',
      doctorDesc: 'Installation, Konfiguration und Provider auf Fehler prüfen',
      securityAudit: 'Sicherheitsaudit',
      securityAuditDesc: 'Konfiguration und Skills auf riskante Einstellungen scannen',
      backup: 'Backup erstellen',
      backupDesc: 'Konfiguration, Memories, Skills und Sessions als ZIP packen',
      debugShare: 'Debug-Freigabe',
      debugShareDesc:
        'Ein Debug-Paket mit vollständigen Logs privat an das Nous-Team senden (kein öffentliches Paste; wird nach 14 Tagen automatisch gelöscht)',
      debugShareConfirm: 'Debug-Bericht privat an das Nous-Team senden?',
      debugShareConfirmDesc:
        'Lädt ein Debug-Paket in den internen Speicher von Nous hoch, nicht in ein öffentliches Paste. Es enthält Systeminformationen (Betriebssystem, Python- und Hermes-Version, Anbieter, welche API-Schlüssel konfiguriert sind, nie die Schlüssel selbst) sowie die vollständigen Logs des Agenten, des Hermes-Dienstes und der Desktop-App (je bis zu 512 KB, dazu Update-Logs, falls vorhanden), die wahrscheinlich Gesprächsinhalte, Tool-Ausgaben und Dateipfade enthalten. Geheimnisse werden vor dem Hochladen geschwärzt. Nur Nous-Mitarbeitende und freigeschaltete Discord-Moderatoren können es ansehen; es wird nach 14 Tagen automatisch gelöscht.',
      debugShareSend: 'An Nous senden',
      debugShareRunning: 'Wird an Nous gesendet...',
      debugShareSent: 'Privat an das Nous-Team gesendet',
      debugShareSentDesc:
        'Nur Nous-Mitarbeitende können diesen Link öffnen. Teilen Sie ihn oder die Referenz-ID in Ihrem Support-Thread. Das Paket wird nach 14 Tagen automatisch gelöscht.',
      debugShareViewLink: 'Link für Mitarbeitende',
      debugShareReference: 'Referenz-ID',
      debugShareFailed: 'Debug-Freigabe fehlgeschlagen',
      debugShareBackendTooOld:
        'Nicht gesendet: Das verbundene Hermes ist zu alt für die private Debug-Freigabe. Aktualisieren Sie Hermes auf diesem Rechner und versuchen Sie es erneut.',
      copyLink: 'Link kopieren',
      linkCopied: 'Link kopiert',
      copyId: 'ID kopieren',
      idCopied: 'Referenz-ID kopiert',
      curator: 'Skill-Curator',
      curatorDesc: 'Hintergrundprüfung, die veraltete, von Agenten erstellte Skills archiviert',
      curatorPaused: 'Pausiert',
      curatorActive: 'Aktiv',
      curatorDisabled: 'Deaktiviert',
      curatorLastRun: when => `Zuletzt ausgeführt ${when}`,
      curatorNeverRan: 'Nie ausgeführt',
      pause: 'Pausieren',
      resume: 'Fortsetzen',
      runNow: 'Jetzt ausführen',
      memoryData: 'Memory-Daten',
      memoryFile: 'Agent-Memory (MEMORY.md)',
      userFile: 'Benutzerprofil (USER.md)',
      bytes: size => size,
      empty: 'leer',
      resetMemory: 'Memory zurücksetzen',
      resetUser: 'Profil zurücksetzen',
      resetAll: 'Beide zurücksetzen',
      resetConfirm: target => `${target} löschen? Das kann nicht rückgängig gemacht werden.`,
      resetDone: files => `${files} gelöscht.`,
      resetFailed: 'Memory-Zurücksetzen fehlgeschlagen',
      actionStarted: name => `${name} gestartet — Log wird verfolgt...`,
      actionFailed: name => `${name} konnte nicht gestartet werden`,
      running: 'Läuft...',
      viewLog: 'Aktionslog'
    }
  },
  messaging: {
    sections: { setUp: 'Eingerichtet', notSetUp: 'Nicht eingerichtet' },
    manage: 'Verwalten',
    setUp: 'Einrichten',
    filter: 'Filter',
    filterShow: 'Anzeigen',
    clearSearch: 'Suche löschen',
    waitingChip: count => `${count} wartend`,
    turnOn: name => `${name} einschalten`,
    noChanges: 'Keine Änderungen zum Speichern',
    emptyTitle: 'Keine Messaging-Plattformen gefunden',
    emptyQuery: query => `Keine Plattformen passen zu „${query}“.`,
    emptyBody: 'Versuche eine andere Suche oder einen anderen Filter.',
    catalog: {
      sectionTitle: 'Zum Installieren verfügbar',
      badges: { official: 'Offiziell', verified: 'Geprüft' },
      notInstalled: 'Nicht installiert',
      intro: (name: string) => `${name} ist ein Plugin aus dem Hermes-Katalog. Die Installation aktiviert es, danach kannst du hier die Zugangsdaten eingeben.`,
      disclosure: 'Offenlegung:',
      install: 'Installieren',
      installing: 'Wird installiert…',
      installed: (name: string) => `${name} installiert`,
      installedDetail: 'Gib die Zugangsdaten ein, um es zu verbinden.',
      installFailed: (name: string) => `${name} konnte nicht installiert werden`,
      lazyOff: 'Automatische Plugin-Installationen sind aus (security.allow_lazy_installs), daher installiert Hermes es nicht von hier.',
      pluginNeedsPackage: module => `Dieses Plugin benötigt das Python-Paket ${module}, das nicht installiert ist. Aktualisieren oder installieren Sie das Plugin neu und starten Sie dann das Gateway neu.`,
      pluginNotLoaded: 'Dieses Plugin konnte nicht geladen werden. Die Ursache steht im Gateway-Log.',
      runCommand: 'Im Terminal installieren:',
    },
    search: 'Messaging durchsuchen...',
    statusFilter: {
      all: 'Alle',
      bad: 'Fehler',
      good: 'Verbunden',
      muted: 'Inaktiv',
      warn: 'Handlungsbedarf'
    },
    loading: 'Messaging-Plattformen werden geladen...',
    loadFailed: 'Messaging-Plattformen konnten nicht geladen werden',
    states: {
      connected: 'Verbunden',
      connecting: 'Verbindung wird hergestellt',
      disabled: 'Deaktiviert',
      fatal: 'Fehler',
      gateway_stopped: 'Messaging-Gateway gestoppt',
      not_configured: 'Einrichtung nötig',
      pending_restart: 'Neustart nötig',
      retrying: 'Neuer Versuch',
      startup_failed: 'Start fehlgeschlagen'
    },
    unknown: 'Unbekannt',
    hintPendingRestart: 'Starten Sie das Gateway über die Statusleiste neu, um diese Änderung zu übernehmen.',
    sharedListenerUrl: 'Erreichbar über den gemeinsamen Gateway-Listener unter',
    hintGatewayStopped: 'Starten Sie das Gateway über die Statusleiste, um die Verbindung herzustellen.',
    credentialsSet: 'Zugangsdaten gesetzt',
    needsSetup: 'Einrichtung nötig',
    gatewayStopped: 'Messaging-Gateway gestoppt',
    getCredentials: 'Zugangsdaten abrufen',
    openSetupGuide: 'Einrichtungsanleitung öffnen',
    required: 'Erforderlich',
    recommended: 'Empfohlen',
    advanced: count => `Erweitert (${count})`,
    noTokenNeeded:
      'Für diese Plattform benötigen Sie hier kein Token. Folgen Sie der Einrichtungsanleitung oben und aktivieren Sie sie darunter.',
    enabled: 'Aktiviert',
    disabled: 'Deaktiviert',
    unsavedChanges: 'Ungespeicherte Änderungen',
    saving: 'Wird gespeichert…',
    saveChanges: 'Änderungen speichern',
    saved: 'Gespeichert',
    replaceValue: 'Aktuellen Wert ersetzen',
    openDocs: 'Dokumentation öffnen',
    clearField: key => `${key} löschen`,
    clearConfirmTitle: key => `${key} löschen?`,
    clearConfirmDesc: platform =>
      `${platform} verliert diesen gespeicherten Wert. Füge ihn erneut ein, um ihn wiederherzustellen.`,
    addListEntry: 'Weitere hinzufügen',
    removeListEntry: 'Entfernen',
    listEntryPlaceholder: 'ID eingeben',
    enableAria: name => `${name} aktivieren`,
    disableAria: name => `${name} deaktivieren`,
    platformEnabled: name => `${name} aktiviert`,
    platformDisabled: name => `${name} deaktiviert`,
    restartToApply: 'Diese Änderung wird nach einem Gateway-Neustart wirksam.',
    setupSaved: name => `${name}-Einrichtung gespeichert`,
    restartToReconnect: 'Neue Zugangsdaten werden nach einem Gateway-Neustart wirksam.',
    appliedLive: 'Auf das laufende Gateway angewendet.',
    connectingLive: 'Das laufende Gateway verbindet sich mit den neuen Zugangsdaten.',
    keyCleared: key => `${key} gelöscht`,
    setupUpdated: name => `${name}-Einrichtung wurde aktualisiert.`,
    failedUpdate: name => `Konnte ${name} nicht aktualisieren`,
    failedSave: name => `Konnte ${name} nicht speichern`,
    failedClear: key => `Konnte ${key} nicht löschen`,
    pendingRequests: count => `Wartende Anfragen (${count})`,
    pendingAria: count => `${count} wartende ${count === 1 ? 'Koppelung' : 'Koppelungen'}`,
    approvedUsers: count => `Freigegebene Benutzer (${count})`,
    approve: 'Freigeben',
    approving: 'Freigeben...',
    revoke: 'Entziehen',
    revoking: 'Wird entzogen...',
    revokeAria: name => `Entziehe ${name}`,
    revokeTitle: 'Zugriff entziehen',
    revokeDesc: (name: string) =>
      `${name} verliert den Zugriff und wird bei seiner nächsten Message nicht mehr erkannt.`,
    approvedUser: name => `${name} freigegeben`,
    approvedHint: 'Sie werden bei ihrer nächsten Message automatisch erkannt.',
    revokedUser: name => `Zugriff für ${name} entzogen`,
    failedApprove: name => `Konnte ${name} nicht freigeben`,
    failedRevoke: name => `Konnte ${name} nicht entziehen`,
    pairingLockedOut:
      'Zu viele fehlgeschlagene Freigaben – diese Plattform ist gesperrt. Versuchen Sie es später erneut.',
    waitingSince: minutes => (minutes < 1 ? 'gerade eben' : `${minutes} Min. her`),
    restartNeeded: 'Gespeichert. Starten Sie das Messaging-Gateway neu, damit die neuen Einstellungen wirksam werden.',
    restartNow: 'Jetzt neu starten',
    restarting: 'Wird neu gestartet…',
    restartFailedManual:
      'Gateway-Neustart fehlgeschlagen – starten Sie es manuell neu und prüfen Sie die Gateway-Logs.',
    restartFailedManualDetail:
      'Versuchen Sie den Neustart erneut; wenn er weiterhin fehlschlägt, öffnen Sie die Logs und senden Sie Diagnosedaten.',
    restartAgain: 'Erneut neu starten',
    openLogs: 'Logs öffnen',
    relayLink: {
      title: 'Team Gateway',
      badge: 'Kein Bot-Token nötig',
      intro: (platform: string) =>
        `${platform} erreicht diesen Agenten über den gemeinsamen Hermes-Bot. Verknüpfe dein ${platform}-Konto damit und schreib dem Bot, um mit deinem Agenten zu sprechen.`,
      link: (platform: string) => `${platform} verknüpfen`,
      linkAnother: (platform: string) => `Weiteres ${platform}-Konto verknüpfen`,
      linkedAccounts: 'Verknüpfte Konten',
      unlink: 'Trennen',
      unlinkFailed: 'Konto konnte nicht getrennt werden',
      unlinkConfirmTitle: 'Dieses Konto trennen?',
      unlinkConfirmDesc: (account, platform) =>
        `${account} kann Hermes auf ${platform} erst wieder schreiben, nachdem es erneut verknüpft wurde.`,
      stepOpen: (platform: string) => `1. Scanne den Code mit dem Handy oder öffne den Bot in ${platform}.`,
      stepSend: '2. Sende dem Bot diese Nachricht von dem Konto, das du verknüpfen willst:',
      open: (platform: string) => `${platform} öffnen`,
      copy: 'Nachricht kopieren',
      copied: 'Kopiert',
      copyFailed: (command: string) => `Kopieren fehlgeschlagen. Tippe stattdessen ${command}.`,
      waiting: 'Warte darauf, dass der Bot deine Nachricht sieht. Der Code gilt einmal.',
      linked: (platform: string) => `${platform}-Konto verknüpft. Schreib dem Bot, um mit deinem Agenten zu sprechen.`,
      expired: 'Der Code ist abgelaufen, bevor er benutzt wurde. Hol dir einen neuen Code und versuch es erneut.',
      refused: (platform: string) =>
        `${platform} hat die Verknüpfung abgelehnt. Hol dir einen neuen Code und versuch es erneut.`,
      qrAlt: (platform: string) => `QR-Code für den gemeinsamen ${platform}-Bot`,
      managed: 'Von Team Gateway verwaltet',
      managedNote: (platform: string) => `Team Gateway übernimmt auf dieser Instanz das Messaging, daher schaltet das Gateway die direkte ${platform}-Verbindung bei jedem Start ab. Um sie parallel zum Relay zu betreiben, setze GATEWAY_RELAY_ALLOW_DIRECT_PLATFORMS=true in der Umgebung des Gateways (eine direkte Verbindung verhindert das Herunterskalieren auf null und kann Nachrichten doppelt zustellen).`,
      managedIntro: 'Die Konten dieses Agenten werden im Nous Portal verknüpft.',
      openPortal: 'Konten im Nous Portal verknüpfen',
      noNewAccount: (platform: string) =>
        `Der Code ist nicht mehr aktiv und es ist kein neues Konto erschienen. Falls dein ${platform}-Konto nicht aufgeführt ist, hol dir einen neuen Code und versuche es erneut.`
    },
    telegramQr: {
      title: 'Wählen Sie, wie Sie Ihren Telegram-Bot verbinden',
      subtitle:
        'Beide Optionen verbinden einen Bot, den Sie kontrollieren, und speichern seine Zugangsdaten nur in dieser Hermes-Installation.',
      quickSetup: 'Schnelleinrichtung',
      recommended: 'Empfohlen',
      quickHelp:
        'Scannen Sie einen QR-Code und bestätigen Sie in Telegram. Hermes legt den Bot an und erkennt Ihre Telegram-Benutzer-ID automatisch.',
      createWithQr: 'Mit QR-Code anlegen',
      starting: 'Wird gestartet…',
      replaceWarning:
        'Es sind bereits Telegram-Zugangsdaten konfiguriert. Eine neue QR-Einrichtung oder ein Bot-Token ersetzt beim Speichern den aktuellen Bot.',
      scanHint: 'Scannen Sie mit der Telegram-App auf Ihrem Handy oder öffnen Sie den Link auf diesem Computer.',
      waiting: 'Warten auf Telegram…',
      expiresIn: remaining => `Läuft ab in ${remaining}`,
      expired: 'Abgelaufen',
      openTelegram: 'Telegram öffnen',
      ready: 'Bot angelegt',
      allowedUsers: 'Erlaubte Benutzer',
      ownerDetected: 'Eigentümer erkannt',
      addAtLeastOne: 'Fügen Sie mindestens eine Telegram-Benutzer-ID hinzu.',
      userIdPlaceholder: 'Telegram-Benutzer-ID',
      add: 'Hinzufügen',
      numericOnly: 'Erlaubte Telegram-Benutzer-IDs müssen numerisch sein.',
      saveAndRestart: 'Speichern und neu starten',
      applying: 'Wird gespeichert…',
      pairingExpired: 'Telegram-Kopplung abgelaufen. Starten Sie eine neue QR-Einrichtung, um es erneut zu versuchen.',
      stillWaiting: detail => `Noch keine Antwort von Telegram. Neuer Versuch nach: ${detail}`,
      savedRestarting: 'Telegram gespeichert; Gateway wird neu gestartet…',
      savedRestartFailed: detail => `Telegram gespeichert; Gateway-Neustart fehlgeschlagen${detail}`
    },
    fieldCopy: {
      TELEGRAM_BOT_TOKEN: {
        label: 'Bot-Token',
        help: 'Erstellen Sie einen Bot mit @BotFather und fügen Sie das Token ein, das Sie von ihm erhalten.',
        placeholder: 'Telegram-Bot-Token einfügen'
      },
      TELEGRAM_ALLOWED_USERS: {
        label: 'Erlaubte Telegram-Benutzer-IDs',
        help: 'Empfohlen. Numerische IDs von @userinfobot, eine pro Feld. Ohne diese können Ihnen beliebige Benutzer Direktnachrichten senden.'
      },
      TELEGRAM_PROXY: {
        label: 'Proxy-URL',
        help: 'Nur auf Netzwerken nötig, wo Telegram blockiert ist.'
      },
      DISCORD_BOT_TOKEN: {
        label: 'Bot-Token',
        help: 'Erstellen Sie im Discord Developer Portal eine Anwendung, fügen Sie einen Bot hinzu und fügen Sie sein Token ein.'
      },
      DISCORD_ALLOWED_USERS: {
        label: 'Erlaubte Discord-Benutzer-IDs',
        help: 'Empfohlen. Discord-Benutzer-IDs, eine pro Feld.'
      },
      DISCORD_REPLY_TO_MODE: {
        label: 'Antwortstil',
        help: 'first, all oder off.'
      },
      DISCORD_ALLOW_ALL_USERS: {
        label: 'Alle Discord-Benutzer zulassen',
        help: 'Nur für die Entwicklung. Bei true kann jeder Benutzer dem Bot per DM schreiben, ohne Allowlist.'
      },
      DISCORD_HOME_CHANNEL: {
        label: 'Home-Kanal-ID',
        help: 'Kanal, in den der Bot proaktive Messages sendet (Cron-Ausgabe, Erinnerungen).'
      },
      DISCORD_HOME_CHANNEL_NAME: {
        label: 'Name des Home-Kanals',
        help: 'Anzeigename des Home-Kanals in Logs und Status-Ausgabe.'
      },
      BLUEBUBBLES_ALLOW_ALL_USERS: {
        label: 'Alle iMessage-Benutzer zulassen',
        help: 'Bei true wird die BlueBubbles-Allowlist übersprungen.'
      },
      MATTERMOST_ALLOW_ALL_USERS: {
        label: 'Alle Mattermost-Benutzer zulassen'
      },
      MATTERMOST_HOME_CHANNEL: {
        label: 'Home-Kanal'
      },
      QQ_ALLOW_ALL_USERS: {
        label: 'Alle QQ-Benutzer zulassen'
      },
      QQBOT_HOME_CHANNEL: {
        label: 'QQ-Home-Kanal',
        help: 'Standard-Kanal oder -Gruppe für die Cron-Zustellung.'
      },
      QQBOT_HOME_CHANNEL_NAME: {
        label: 'Name des QQ-Home-Kanals'
      },
      SLACK_BOT_TOKEN: {
        label: 'Slack-Bot-Token',
        help: 'Verwenden Sie das Bot-Token aus OAuth & Permissions, nachdem Sie Ihre Slack-App installiert haben.',
        placeholder: 'Slack-Bot-Token einfügen'
      },
      SLACK_APP_TOKEN: {
        label: 'Slack-App-Token',
        help: 'Verwenden Sie das App-Level-Token, das für den Socket Mode erforderlich ist.',
        placeholder: 'Slack-App-Token einfügen'
      },
      SLACK_ALLOWED_USERS: {
        label: 'Erlaubte Slack-Benutzer-IDs',
        help: 'Empfohlen. Slack-Benutzer-IDs, eine pro Feld.'
      },
      MATTERMOST_URL: {
        label: 'Server-URL',
        placeholder: 'https://mattermost.example.com'
      },
      MATTERMOST_TOKEN: {
        label: 'Bot-Token'
      },
      MATTERMOST_ALLOWED_USERS: {
        label: 'Erlaubte Benutzer-IDs',
        help: 'Empfohlen. Mattermost-Benutzer-IDs, eine pro Feld.'
      },
      MATRIX_HOMESERVER: {
        label: 'Homeserver-URL',
        placeholder: 'https://matrix.org'
      },
      MATRIX_ACCESS_TOKEN: {
        label: 'Zugriffs-Token'
      },
      MATRIX_USER_ID: {
        label: 'Bot-Benutzer-ID',
        placeholder: '@hermes:example.org'
      },
      MATRIX_ALLOWED_USERS: {
        label: 'Erlaubte Matrix-Benutzer-IDs',
        help: 'Empfohlen. Benutzer-IDs im Format @benutzer:server, eine pro Feld.'
      },
      SIGNAL_HTTP_URL: {
        label: 'Signal-Bridge-URL',
        placeholder: 'http://127.0.0.1:8080',
        help: 'URL einer laufenden signal-cli-REST-Bridge.'
      },
      SIGNAL_ACCOUNT: {
        label: 'Telefonnummer',
        help: 'Die Nummer, die bei Ihrer signal-cli-Bridge registriert ist.'
      },
      SIGNAL_ALLOWED_USERS: {
        label: 'Erlaubte Signal-Benutzer',
        help: 'Empfohlen. Signal-Kennungen, eine pro Feld.'
      },
      WHATSAPP_ENABLED: {
        label: 'WhatsApp-Bridge aktivieren',
        help: 'Wird automatisch über den Schalter unten gesetzt. Lassen Sie es unverändert, sofern Sie es nicht ausdrücklich benötigen.'
      },
      WHATSAPP_MODE: {
        label: 'Bridge-Modus'
      },
      WHATSAPP_ALLOWED_USERS: {
        label: 'Erlaubte WhatsApp-Benutzer',
        help: 'Empfohlen. Telefonnummern oder WhatsApp-IDs, eine pro Feld.'
      }
    },
    platformIntro: {}
  },
  webhooks: {
    search: 'Webhooks suchen …',
    loading: 'Webhooks werden geladen …',
    loadFailed: 'Webhooks konnten nicht geladen werden',
    subscriptions: (count: number) => `Abonnements (${count})`,
    hint: 'Änderungen an Abonnements werden heiß nachgeladen, sobald der Empfänger läuft. Deaktivierte Abonnements lehnen eingehende Events ab.',
    empty: 'Noch keine Webhook-Abonnements vorhanden.',
    disabledTitle: 'Webhook-Empfänger deaktiviert',
    disabledBody:
      'Webhooks sind eine eigene Gateway-Plattform. Aktivieren Sie sie hier, um eingehende HTTP-Events anzunehmen; Chat-Kanäle werden nur benötigt, wenn ein Abonnement an Telegram, Discord, Slack oder einen anderen Kanal zustellt.',
    enable: 'Webhooks aktivieren',
    enabling: 'Wird aktiviert …',
    enabled: (name: string) => `Aktiviert: „${name}“`,
    disabled: (name: string) => `Deaktiviert: „${name}“`,
    enableRow: 'Aktivieren',
    disableRow: 'Deaktivieren',
    delete: 'Löschen',
    deleting: 'Wird gelöscht …',
    deleted: 'Webhook gelöscht',
    deleteTitle: 'Webhook löschen',
    deleteDescPrefix: 'Dadurch wird ',
    deleteDescSuffix: ' endgültig entfernt. Das kann nicht rückgängig gemacht werden.',
    deleteFailed: (name: string) => `Löschen von „${name}“ fehlgeschlagen`,
    toggleFailed: (name, enabled) =>
      `Umschalten von „${name}“ ${enabled ? 'einschalten' : 'ausschalten'} fehlgeschlagen`,
    newSubscription: 'Neues Abonnement',
    restarting: 'Gateway wird neu gestartet …',
    restartNeeded:
      'Webhooks sind aktiviert, aber das Gateway braucht vor dem Onlinegehen des Empfängers noch einen Neustart.',
    restartGateway: 'Gateway neu starten',
    restartingGateway: 'Wird neu gestartet …',
    restartFailed: (detail: string) => `Gateway-Neustart fehlgeschlagen${detail}`,
    enabledRestarting: 'Webhooks aktiviert; Gateway wird neu gestartet …',
    all: '(alle)',
    deliverOnly: 'nur zustellen',
    createdTitle: 'Abonnement erstellt',
    createdSecretHint: 'Kopieren Sie das Secret jetzt – es wird nur einmal angezeigt.',
    webhookUrl: 'Webhook-URL',
    secretOnce: 'Secret (nur einmal angezeigt)',
    done: 'Fertig',
    fieldName: 'Name',
    fieldNamePlaceholder: 'z. B. github-push',
    fieldDescription: 'Beschreibung',
    fieldDescriptionPlaceholder: 'Was dieser Webhook tut (optional)',
    fieldEvents: 'Events',
    fieldEventsPlaceholder: 'durch Kommas getrennt, für alle leer lassen',
    fieldSkills: 'Skills',
    fieldSkillsPlaceholder: 'durch Kommas getrennte Skill-Namen (optional)',
    fieldDeliver: 'Zustellen an',
    fieldDeliverOnly: 'Nur die Payload zustellen',
    fieldSignature: 'Signatur',
    fieldSignatureHint: 'Das einzige Signaturschema, das diese Route akzeptiert. GitHub-, GitLab- und Linear-Zustellungen brauchen ihre eigene Festlegung.',
    signatureOptions: {
      generic: 'Generisch (mit Zeitstempel)',
      github: 'GitHub',
      gitlab: 'GitLab',
      linear: 'Linear'
    },
    fieldPrompt: 'Prompt',
    fieldPromptPlaceholder: 'Anweisungen für den Agenten, wenn dieser Webhook ausgelöst wird (optional)',
    nameRequired: 'Name erforderlich',
    create: 'Erstellen',
    creating: 'Wird erstellt …',
    created: 'Erstellt',
    createFailed: (detail: string) => `Erstellen fehlgeschlagen: ${detail}`,
    copy: 'Kopieren',
    deliverOptions: {
      log: 'Log',
      telegram: 'Telegram',
      discord: 'Discord',
      slack: 'Slack',
      email: 'E-Mail',
      github_comment: 'GitHub-Kommentar'
    }
  },
  profiles: {
    close: 'Profile schließen',
    nameHint:
      'Kleinbuchstaben, Ziffern, Bindestriche und Unterstriche. Muss mit einem Buchstaben oder einer Ziffer beginnen.',
    title: 'Profile',
    count: count => `${count} ${count === 1 ? 'Profil' : 'Profile'}`,
    search: 'Profile durchsuchen...',
    loading: 'Profile werden geladen...',
    newProfile: 'Neues Profil',
    importProfile: 'Profil importieren…',
    exportProfile: 'Profil exportieren…',
    imported: 'Profil importiert',
    importLeftOut: 'Nicht aus der geteilten config.yaml übernommen (bei Bedarf selbst setzen)',
    exported: 'Profil exportiert',
    failedImport: 'Profil konnte nicht importiert werden',
    failedExport: 'Profil konnte nicht exportiert werden',
    exportNeedsHost: name =>
      `Der Browser kann kein Profilarchiv speichern. Führe auf dem Hermes-Host aus: hermes profile export ${name}`,
    allProfiles: 'Alle Profile',
    showAllProfiles: 'Alle Profile anzeigen',
    notServedHere: 'Hier nicht bereitgestellt',
    switchToProfile: name => `Zu ${name} wechseln`,
    switchToConnection: name => `Zu ${name} wechseln`,
    switchConnectionFailed: name => `Keine Verbindung zu ${name} möglich`,
    manageProfiles: 'Profile verwalten…',
    connectGateway: 'Gateways verwalten…',
    fleet: {
      allOnGateway: 'Alle Profile auf diesem Gateway',
      gateway: gateway => `Profile auf ${gateway}`,
      gatewayUnreachable: gateway => `${gateway} · nicht erreichbar`,
      onGateway: (name, gateway) => `${name} · ${gateway}`,
      switchTo: (name, gateway) => `${name} auf ${gateway} öffnen`,
      deleteOn: gateway => ` auf ${gateway}`,
      localDevice:
        'Dieses Gerät (lokales Backend — installiert Hermes, falls es fehlt, sonst öffnet es eine neue Sitzung)',
      installDeviceTitle: 'Hermes auf diesem Gerät installieren?',
      installDeviceDesc:
        'Hermes wird lokal installiert und danach eine neue Sitzung auf diesem Computer geöffnet. Ohne Bestätigung startet keine Installation.',
      installDeviceConfirm: 'Lokal installieren',
      connectExistingInstead: 'Stattdessen vorhandenes verbinden'
    },
    status: {
      unread: (count: number) => (count === 1 ? '1 ungelesene Sitzung' : `${count} ungelesene Sitzungen`),
      needsInput: (count: number) =>
        count === 1 ? '1 Sitzung wartet auf Ihre Antwort' : `${count} Sitzungen warten auf Ihre Antwort`,
      working: (count: number) => (count === 1 ? '1 laufende Sitzung' : `${count} laufende Sitzungen`)
    },
    remoteOverride: {
      menuItem: 'Mit Remote-Host verbinden…',
      badge: (host: string) => `Läuft auf ${host}`,
      runHere: 'Auf diesem Computer ausführen…',
      sandboxed: 'In der Sandbox',
      title: (profile: string) => `${profile} mit einem Remote-Host verbinden`,
      description:
        'Sessions in diesem Profil laufen auf dem von Ihnen festgelegten Remote-Hermes statt auf diesem Computer.',
      urlLabel: 'Remote-Adresse',
      urlPlaceholder: 'https://hermes.example.com',
      urlInvalid: 'Geben Sie eine vollständige Adresse ein, die mit http:// oder https:// beginnt',
      tokenLabel: 'Access-Token',
      tokenPlaceholder: 'Remote-Session-Token einfügen',
      tokenSavedHint: 'Ein Token ist bereits gespeichert. Leer lassen, um es zu behalten.',
      plainTextOptIn:
        'Dieser Computer hat keine sichere Schlüssel-Ablage, daher würde das Token unverschlüsselt auf der Platte gespeichert. Trotzdem speichern?',
      collisionWarning: (label: string) =>
        `Ein Gateway mit dem Namen “${label}” existiert bereits in den Einstellungen. Diese Profil-Verbindung ist davon getrennt und ändert es nicht.`,
      confirmTitle: 'Dieses Profil mit einem Remote-Host verbinden?',
      confirmNote: (profile: string, host: string) =>
        `Neue Chats in ${profile} laufen auf ${host}. Befehle werden dort ausgeführt und Dateien dort gelesen, nicht auf diesem Rechner. Verbinden Sie sich nur mit einem Host, dem Sie vertrauen.`,
      confirmBack: 'Zurück',
      connect: 'Verbinden',
      connecting: 'Verbindung wird hergestellt…',
      disconnect: 'Remote-Verbindung entfernen',
      savedTitle: 'Profil verbunden',
      savedMessage: (profile: string, host: string) => `${profile} läuft jetzt auf ${host}`,
      removedTitle: 'Remote-Verbindung entfernt',
      removedMessage: (profile: string) => `${profile} läuft jetzt auf diesem Computer`,
      removeFailed: 'Die Remote-Verbindung konnte nicht entfernt werden',
      authFailedTitle: 'Remote-Host hat das gespeicherte Token abgelehnt',
      authFailedMessage: (profile: string, host: string) =>
        `${host} hat das für ${profile} gespeicherte Token abgelehnt. Es könnte auf der Remote-Seite geändert worden sein.`,
      updateToken: 'Neues Token eingeben…'
    },
    actions: 'Aktionen',
    color: 'Farbe…',
    colorFor: 'Farbe',
    openInNewWindow: 'In neuem Fenster öffnen',
    setAsDefault: 'Als Standard festlegen',
    defaultProfile: 'Standardprofil',
    defaultSet: (name: string) => `${name} ist jetzt der Standard`,
    defaultDescription:
      'Wird beim Öffnen von Hermes und für neue Chats verwendet. Bestehende Sessions bleiben in ihren Profilen.',
    failedSetDefault: 'Das Standardprofil konnte nicht festgelegt werden',
    setColor: color => `Farbe ${color} setzen`,
    autoColor: 'Auto',
    noProfiles: 'Noch keine Profile.',
    selectPrompt: 'Wählen Sie ein Profil aus, um seine Details zu sehen.',
    refresh: 'Profile aktualisieren',
    refreshing: 'Profile werden aktualisiert',
    default: 'default',
    skills: count => `${count} ${count === 1 ? 'Skill' : 'Skills'}`,
    env: 'env',
    defaultBadge: 'Standard',
    rename: 'Umbenennen',
    renameMenu: 'Umbenennen…',
    exportMenu: 'Exportieren…',
    editSoul: 'SOUL.md bearbeiten…',
    copySetup: 'Setup kopieren',
    copying: 'Wird kopiert...',
    modelLabel: 'Modell',
    skillsLabel: 'Skills',
    notSet: 'Nicht gesetzt',
    soulDesc: 'Die System-Prompt- und Personen-Anweisungen, die in diesem Profil fest eingebacken sind.',
    soulOptional: 'optional',
    soulPlaceholder: mode =>
      `Die System-Prompt- bzw. Personen-Anweisung für dieses Profil.\nLeer lassen, um den ${mode}-Standard zu behalten.`,
    soulPlaceholderCloned: 'geklont',
    soulPlaceholderEmpty: 'leer',
    unsavedChanges: 'Ungespeicherte Änderungen',
    loadingSoul: 'SOUL.md wird geladen...',
    emptySoul: 'Leere SOUL.md — beginnen Sie, die Persona zu schreiben…',
    saving: 'Wird gespeichert...',
    saveSoul: 'SOUL.md speichern',
    deleteTitle: 'Profil löschen?',
    deleteDescPrefix: 'Das löscht ',
    deleteDescMid: ' und entfernt sein ',
    deleteDescSuffix: ' Verzeichnis. Das kann nicht rückgängig gemacht werden.',
    deleting: 'Wird gelöscht...',
    createDesc: 'Profile sind unabhängige Hermes-Umgebungen: eigene Config, eigene Skills und eigene SOUL.md.',
    nameLabel: 'Name',
    cloneFrom: 'Klonen von',
    cloneFromNone: 'Keine (leer)',
    cloneFromDesc: 'Kopiert Config, Skills und SOUL.md aus dem gewählten Quellprofil.',
    cloneFromDefault: 'Vom Standardprofil klonen',
    cloneFromDefaultDesc: 'Config, Skills und SOUL.md aus Ihrem Standardprofil kopieren.',
    invalidName: hint => `Ungültiger Name. ${hint}`,
    nameRequired: 'Name ist erforderlich.',
    creating: 'Wird erstellt...',
    createAction: 'Profil erstellen',
    renameTitle: 'Profil umbenennen',
    renameDescPrefix: 'Durch das Umbenennen werden das Profilverzeichnis und alle Wrapper-Scripts in ',
    renameDescSuffix: ' aktualisiert.',
    displayNameTitle: 'Diesen Agent benennen',
    displayNameDesc:
      'Legt einen Anzeigenamen fest, der in der ganzen App angezeigt wird. Die interne Profil-ID bleibt "default".',
    displayNameLabel: 'Anzeigename',
    newNameLabel: 'Neuer Name',
    renaming: 'Wird umbenannt...',
    created: 'Profil erstellt',
    renamed: 'Profil umbenannt',
    deleted: 'Profil gelöscht',
    setupCopied: 'Setup-Befehl kopiert',
    soulSaved: 'SOUL.md gespeichert',
    failedLoad: 'Profile konnten nicht geladen werden',
    failedDelete: 'Profil konnte nicht gelöscht werden',
    failedCopy: 'Setup-Befehl konnte nicht kopiert werden',
    failedLoadSoul: 'SOUL.md konnte nicht geladen werden',
    unfinishedDelete: 'Löschen nicht abgeschlossen',
    failedSaveSoul: 'SOUL.md konnte nicht gespeichert werden',
    failedCreate: 'Profil konnte nicht erstellt werden',
    failedRename: 'Profil konnte nicht umbenannt werden'
  },
  modelAssignment: {
    saveFailed: 'Hermes hat diese Modelländerung nicht gespeichert.',
    confirmTitle: 'Warnung zur Modellauswahl',
    confirmDetail: 'Bestätigen Sie nur, wenn Sie diesen Kompromiss akzeptieren.',
    confirmAction: 'Bestätigen',
    declined: 'Modelländerung abgebrochen – Sie haben die Warnung zur Datentrainings-Stufe abgelehnt.'
  },
  cron: {
    control: deCronControl,
    close: 'Cron schließen',
    title: 'Geplante Jobs',
    count: count => `${count} ${count === 1 ? 'Job' : 'Jobs'}`,
    search: 'Cron-Jobs durchsuchen...',
    loading: 'Cron-Jobs werden geladen...',
    states: {
      enabled: 'aktiviert',
      scheduled: 'geplant',
      running: 'läuft',
      paused: 'pausiert',
      disabled: 'deaktiviert',
      error: 'Fehler',
      completed: 'abgeschlossen'
    },
    lastRunFailed: 'Letzter Lauf fehlgeschlagen:',
    editJob: 'Job bearbeiten',
    runAgain: 'Erneut ausführen',
    deliveryLabels: {
      local: 'Dieser Desktop',
      inbox: 'Posteingang',
      telegram: 'Telegram',
      discord: 'Discord',
      slack: 'Slack',
      email: 'E-Mail'
    },
    scheduleLabels: {
      daily: 'Täglich',
      weekdays: 'Werktags',
      weekly: 'Wöchentlich',
      monthly: 'Monatlich',
      hourly: 'Stündlich',
      'every-15-minutes': 'Alle 15 Minuten',
      custom: 'Benutzerdefiniert'
    },
    scheduleHints: {
      daily: 'Jeden Tag um 9:00 Uhr',
      weekdays: 'Montag bis Freitag um 9:00 Uhr',
      weekly: 'Jeden Montag um 9:00 Uhr',
      monthly: 'Am ersten Tag jedes Monats um 9:00 Uhr',
      hourly: 'Zu jeder vollen Stunde',
      'every-15-minutes': 'Alle 15 Minuten',
      custom: 'Cron-Syntax oder natürliche Sprache'
    },
    days: {
      '0': 'Sonntag',
      '1': 'Montag',
      '2': 'Dienstag',
      '3': 'Mittwoch',
      '4': 'Donnerstag',
      '5': 'Freitag',
      '6': 'Samstag',
      '7': 'Sonntag'
    },
    dayFallback: value => `Tag ${value}`,
    everyDayAt: time => `Jeden Tag um ${time}`,
    weekdaysAt: time => `Werktags um ${time}`,
    everyDayOfWeekAt: (day, time) => `Jeden ${day} um ${time}`,
    monthlyOnDayAt: (dayOfMonth, time) => `Monatlich am ${dayOfMonth}. um ${time}`,
    topOfHour: 'Zu jeder vollen Stunde',
    everyHourAt: minute => `Jede Stunde um :${minute}`,
    newCron: 'Neuer Cron',
    emptyDescNew: 'Planen Sie einen Prompt, der nach einem Cron-Ausdruck ausgeführt wird. Hermes führt ihn aus und liefert die Ergebnisse an das von Ihnen gewählte Ziel.',
    emptyDescSearch: 'Versuchen Sie eine breitere Suchanfrage.',
    emptyTitleNew: 'Noch keine geplanten Jobs',
    emptyTitleSearch: 'Keine Treffer',
    last: 'Zuletzt:',
    next: 'Als Nächstes:',
    overdueSince: 'Überfällig seit:',
    noRuns: 'Noch keine Ausführungen',
    queuedRun: 'Ausführung in der Warteschlange',
    manage: 'Verwalten',
    showRuns: 'Ausführungen anzeigen',
    hideRuns: 'Ausführungen ausblenden',
    runHistory: 'Ausführungsverlauf',
    actionsTitle: 'Cron-Job-Aktionen',
    resume: 'Cron fortsetzen',
    pause: 'Cron pausieren',
    resumeTitle: 'Fortsetzen',
    pauseTitle: 'Pausieren',
    triggerNow: 'Jetzt auslösen',
    edit: 'Cron bearbeiten',
    deleteTitle: 'Cron-Job löschen?',
    deleteDescPrefix: 'Das entfernt ',
    deleteDescSuffix: ' dauerhaft. Er wird sofort aufhören auszulösen.',
    deleting: 'Wird gelöscht...',
    resumed: 'Cron fortgesetzt',
    paused: 'Cron pausiert',
    triggered: 'Cron ausgelöst',
    deleted: 'Cron gelöscht',
    created: 'Cron erstellt',
    updated: 'Cron aktualisiert',
    failedLoad: 'Cron-Jobs konnten nicht geladen werden',
    failedUpdate: 'Cron-Job konnte nicht aktualisiert werden',
    failedTrigger: 'Cron-Job konnte nicht ausgelöst werden',
    failedDelete: 'Cron-Job konnte nicht gelöscht werden',
    failedSave: 'Cron-Job konnte nicht gespeichert werden',
    editTitle: 'Cron-Job bearbeiten',
    createTitle: 'Neuer Cron-Job',
    editDesc: 'Aktualisieren Sie den Zeitplan, den Prompt oder das Zustellziel. Änderungen gelten beim nächsten Lauf.',
    createDesc:
      'Planen Sie einen Prompt, der automatisch ausgeführt wird. Nutzen Sie die Cron-Syntax oder einen natürlichen Ausdruck wie „every 15 minutes“.',
    nameLabel: 'Name',
    namePlaceholder: 'Morgenübersicht',
    promptLabel: 'Prompt',
    scriptLabel: 'Skript',
    scriptBadge: 'Skript',
    promptPlaceholder: 'Fass meine ungelesenen Slack-Kanäle zusammen und schick mir die Top 5 per E-Mail...',
    frequencyLabel: 'Häufigkeit',
    deliverLabel: 'Zustellen an',
    deliverNeedsHomeChannel: 'zuerst einen Home-Channel festlegen',
    modelLabel: 'Modell',
    modelDefault: 'Standard (globales Modell)',
    customScheduleLabel: 'Benutzerdefinierter Zeitplan',
    customPlaceholder: '0 9 * * * oder weekdays at 9am',
    customHint: 'Cron-Ausdruck oder Ausdrücke wie „every hour“ oder „weekdays at 9am“.',
    optional: 'Optional',
    promptRequired: 'Prompt ist erforderlich.',
    promptScheduleRequired: 'Prompt und Zeitplan sind erforderlich.',
    scheduleRequired: 'Zeitplan ist erforderlich.',
    scriptOnlyEditHint: 'Nur-Skript-Job (ohne AI-Prompt). Job-ID:',
    saveChanges: 'Änderungen speichern',
    createAction: 'Cron erstellen',
    tabs: {
      jobs: 'Jobs',
      blueprints: 'Blueprints'
    },
    blueprints: {
      tab: 'Blueprints',
      startFrom: 'Starten von',
      custom: 'Benutzerdefiniert',
      subtitle: 'Fertige Automatisierungen',
      dialogDesc: 'Füllen Sie die Details aus und planen Sie den Job ein.',
      scheduleIt: 'Einplanen',
      scheduling: 'Wird eingeplant...',
      scheduled: 'Blueprint eingeplant',
      loading: 'Blueprints werden geladen...',
      failedLoad: 'Blueprints konnten nicht geladen werden',
      emptyTitle: 'Keine Blueprints verfügbar',
      emptyDesc: 'Auf diesem Backend sind keine Automatisierungs-Blueprints verfügbar.'
    }
  },
  artifacts: {
    search: 'Nach Artifacts suchen...',
    refresh: 'Artifacts aktualisieren',
    refreshing: 'Artifacts werden aktualisiert',
    indexing: 'Artifacts aus den letzten Sessions werden indiziert',
    tabAll: 'Alle',
    tabImages: 'Bilder',
    tabFiles: 'Dateien',
    tabLinks: 'Links',
    noArtifactsTitle: 'Keine Artifacts gefunden',
    noArtifactsDesc: 'Generierte Bilder und Datei-Ausgaben erscheinen hier, sobald Sessions sie erstellen.',
    failedLoad: 'Artifacts konnten nicht geladen werden',
    openFailed: 'Öffnen fehlgeschlagen',
    itemsImage: 'Bilder',
    itemsLink: 'Links',
    itemsFile: 'Dateien',
    itemsGeneric: 'Elemente',
    zero: '0',
    rangeOf: (start, end, total) => `${start}-${end} von ${total}`,
    goToPage: (itemLabel, page) => `Zu ${itemLabel} Seite ${page}`,
    colTitleLink: 'Link-Titel',
    colTitleFile: 'Name',
    colTitleDefault: 'Titel / Name',
    colLocationLink: 'URL',
    colLocationFile: 'Pfad',
    colLocationDefault: 'Speicherort',
    colSession: 'Session',
    kindImage: 'Bild',
    kindFile: 'Datei',
    kindLink: 'Link',
    chat: 'Chat',
    copyUrl: 'URL kopieren',
    copyPath: 'Pfad kopieren'
  },
  artifactCard: {
    kind: {
      code: 'Code',
      html: 'Interaktive Seite',
      svg: 'Grafik'
    },
    generating: lines => `Wird generiert… ${lines} Zeilen`,
    versionBadge: count => `${count} Versionen`,
    open: 'Öffnen'
  },
  artifactPreview: {
    versionOf: (current, total) => `v${current} von ${total}`,
    olderVersion: 'Ältere Version',
    newerVersion: 'Neuere Version',
    latest: 'Neueste',
    copyContent: 'Inhalt kopieren',
    download: 'Herunterladen',
    openInBrowser: 'Im Browser öffnen',
    openInBrowserFailed: 'Konnte nicht im Browser geöffnet werden',
    missingTitle: 'Artifact nicht verfügbar',
    missingBody: 'Dieses Artifact ist nicht mehr in der lokalen Registry.'
  },
  sidebar: {
    filter: {
      grouping: 'Gruppierung',
      ordering: 'Sortierung',
      show: 'Anzeigen',
      filters: 'Filter',
      status: 'Status',
      pullRequest: 'Pull Request',
      profile: 'Profil',
      project: 'Projekt',
      archived: 'Archiviert',
      source: 'Quelle',
      hideMessagingChats: 'Messaging-Chats ausblenden',
      messagingChatsHidden: 'Messaging-Chats ausgeblendet',
      resetToDefaults: 'Auf Standard zurücksetzen',
      expandAll: 'Alle ausklappen',
      collapseAll: 'Alle einklappen',
      inboxStyle: 'Posteingangsstil',
      updated: 'Aktualisiert',
      created: 'Erstellt',
      tokens: 'Tokens',
      manual: 'Manuell',
      preview: 'Vorschau',
      pr: 'PR',
      needsInput: 'Eingabe nötig',
      working: 'In Arbeit',
      unread: 'Ungelesen',
      draft: 'Entwurf',
      idle: 'Inaktiv',
      open: 'Offen',
      merged: 'Gemergt',
      closed: 'Geschlossen',
      noPR: 'Kein PR'
    },
    gatewayGroups: {
      grouping: 'Gateway & Profil',
      rename: 'Gruppe umbenennen',
      aliasLabel: 'Anzeigename',
      aliasHint: 'Nur der Anzeigename; Gateway- und Profilname bleiben unverändert.',
      resetName: 'Name zurücksetzen',
      moveUp: 'Nach oben',
      moveDown: 'Nach unten',
      reorder: 'Gruppe neu anordnen',
      actions: 'Gruppenaktionen'
    },
    profileRail: 'Profil-Leiste',
    nav: {
      'new-session': 'Neue Session',
      capabilities: 'Fähigkeiten',
      messaging: 'Messaging',
      artifacts: 'Artefakte',
      cron: 'Geplante Jobs',
      inbox: 'Posteingang'
    },
    searchAria: 'Sessions durchsuchen',
    searchPlaceholder: 'Sessions durchsuchen…',
    clearSearch: 'Suche löschen',
    noMatch: query => `Keine Sessions passen zu “${query}”.`,
    results: 'Ergebnisse',
    pinned: 'Angepinnt',
    resizePinned: 'Größe von Angepinnt ändern (Doppelklick zum Zurücksetzen)',
    resizeGroupChats: 'Größe von Gruppenchats ändern (Doppelklick zum Zurücksetzen)',
    hidePinnedDetails: 'Profil und Gateway ausblenden',
    showPinnedDetails: 'Profil und Gateway einblenden',
    sessions: 'Sessions',
    terminal: 'Terminal',
    files: 'Dateien',
    review: 'Review',
    logs: 'Logs',
    cronJobs: 'Cron-Jobs',
    groupAriaGrouped: 'Sessions als einzelne Liste anzeigen',
    groupAriaUngrouped: 'Sessions nach Workspace gruppieren',
    showProjects: 'Projekte anzeigen',
    showSessions: 'Sessions anzeigen',
    groupTitleGrouped: 'Sessions aufteilen',
    groupTitleUngrouped: 'Nach Workspace gruppieren',
    allPinned: 'Alles hier ist angeheftet. Lösen Sie einen Chat, damit er unter den letzten angezeigt wird.',
    shiftClickHint: 'Shift-Klick auf einen Chat zum Anpinnen',
    noWorkspace: 'Kein Workspace',
    projectEmpty: 'Noch keine Sessions',
    projectLoadFailed: 'Sessions konnten nicht geladen werden',
    noSessions: 'Noch keine Sessions',
    storageCorrupt: {
      title: 'Die Session-Datenbank ist beschädigt',
      body: (profiles: string) =>
        `Hermes kann nicht den gesamten Session-Verlauf für ${profiles} lesen. Chats, die in dieser Liste fehlen, wurden nicht gelöscht; die Datei, in der sie gespeichert sind, ist beschädigt.`,
      action:
        'Beenden Sie Hermes für dieses Profil und prüfen Sie die Datei dann, ohne sie zu ändern, oder stellen Sie einen Snapshot wieder her:',
      guide: 'Wiederherstellungsanleitung'
    },
    noFilterMatches: 'Keine Sessions passen zu diesen Filtern',
    projects: deProjects,
    newSessionIn: label => `Neue Session in ${label}`,
    showMoreIn: (count, label) => `Noch ${count} mehr in ${label} anzeigen`,
    loading: 'Wird geladen…',
    loadMore: 'Mehr laden',
    loadOlder: 'Ältere laden',
    loadCount: step => `${step} mehr laden`,
    messageCount: count => `${count} ${count === 1 ? 'Nachricht' : 'Nachrichten'}`,
    toolCallCount: count => `${count} ${count === 1 ? 'Tool-Aufruf' : 'Tool-Aufrufe'}`,
    row: {
      pin: 'Anpinnen',
      unpin: 'Lösen',
      pinFailed: 'Session konnte nicht angepinnt werden',
      unpinFailed: 'Session konnte nicht gelöst werden',
      markUnread: 'Als ungelesen markieren',
      markRead: 'Als gelesen markieren',
      unreadFailed: 'Ungelesen-Status konnte nicht aktualisiert werden',
      copyId: 'ID kopieren',
      export: 'Exportieren',
      branchFrom: 'Branch',
      branchTag: branch => `Branch ${branch}`,
      rename: 'Umbenennen…',
      archive: 'Archivieren',
      unarchive: 'Archivierung aufheben',
      newWindow: 'Neues Fenster',
      openInTerminal: 'Im Terminal öffnen',
      hideTabBar: 'Tab-Leiste ausblenden',
      openInNewTab: 'In neuem Tab öffnen',
      openInSplit: 'Im Split öffnen',
      alreadyOpen: 'Bereits geöffnet',
      openInNewTabAlreadyOpen: 'In neuem Tab öffnen, nicht verfügbar, bereits geöffnet',
      copyIdFailed: 'Session-ID konnte nicht kopiert werden',
      sessionActions: 'Session-Aktionen',
      sessionRunning: 'Session läuft',
      needsInput: 'Braucht Ihre Eingabe',
      waitingForAnswer: 'Wartet auf Ihre Antwort',
      finishedUnread: 'Abgeschlossen – ungelesen',
      backgroundRunning: 'Hintergrundaufgabe läuft',
      draftSession: 'Entwurf – noch nichts gesendet',
      statusWorking: 'Arbeitet',
      statusNeedsYou: 'Braucht dich',
      statusNeedsInput: 'Eingabe nötig',
      statusDelegatingSimple: count => `${count} aktiv`,
      statusDelegatingAdvanced: count => `${count} ${count === 1 ? 'Subagent' : 'Subagenten'}`,
      popoverWorkingSimple: count => `Antwort wird geschrieben · ${count} ${count === 1 ? 'Aufgabe' : 'Aufgaben'} aktiv`,
      popoverWorkingAdvanced: count => `Antwort wird geschrieben · ${count} ${count === 1 ? 'Subagent' : 'Subagenten'} aktiv`,
      popoverDelegatingSimple: count => `Wird abgeschlossen · noch ${count} ${count === 1 ? 'Aufgabe' : 'Aufgaben'}`,
      popoverDelegatingAdvanced: count => `${count} ${count === 1 ? 'Subagent' : 'Subagenten'} aktiv`,
      taskStatusRunning: 'Läuft',
      taskStatusDone: 'Fertig',
      srDelegatingSimple: count => `Antwort bereit, ${count} ${count === 1 ? 'Aufgabe' : 'Aufgaben'} laufen noch`,
      srDelegatingAdvanced: count => `Antwort bereit, ${count} ${count === 1 ? 'Subagent' : 'Subagenten'} laufen noch`,
      srAllTasksDoneSimple: 'alle Aufgaben fertig',
      srAllTasksDoneAdvanced: 'alle Subagenten fertig',
      rollupNeedsYou: count => `${count} braucht dich`,
      rollupWorking: count => `${count} arbeitet`,
      rollupRunning: count => `${count} aktiv`,
      handoffOrigin: platform => `Übergeben von ${platform}`,
      ownedByProfile: profile => `Profil: ${profile}`,
      renamed: 'Umbenannt',
      renameFailed: 'Umbenennen fehlgeschlagen',
      renameTitle: 'Session umbenennen',
      renameDesc: 'Leer lassen, um zu löschen.',
      untitledPlaceholder: 'Unbenannte Session',
      deleteTitle: 'Session löschen?',
      deleteDesc: title => `Das löscht “${title}” dauerhaft. Das kann nicht rückgängig gemacht werden.`,
      deleting: 'Wird gelöscht…',
      deleted: 'Session gelöscht',
      untitledChat: id => `Chat ${id}`,
      messageCount: count => `${count} ${count === 1 ? 'Nachricht' : 'Nachrichten'}`,
      todoProgress: 'Aufgaben abgeschlossen',
      ageNow: 'jetzt',
      ageDay: 'T',
      ageHour: 'h',
      ageMin: 'Min'
    },
    dateDivider: {
      today: 'Heute früher',
      yesterday: 'Gestern',
      thisWeek: 'Diese Woche früher',
      lastWeek: 'Letzte Woche',
      thisMonth: 'Diesen Monat früher'
    },
    statusDivider: {
      working: 'In Arbeit',
      done: 'Erledigt'
    },
    markAllRead: 'Alle als gelesen markieren'
  },
  composer: {
    imageAttachmentLimit: limit => `Eine Nachricht kann bis zu ${limit} Bilder enthalten. Entferne überzählige Bilder und sende sie erneut.`,
    ...portalComposerCopy.de,
    message: 'Nachricht',
    switchingProfile: profile => `Wechsel zu ${profile}…`,
    switchingProfileSlow: 'Verbindung wird noch hergestellt. Nachrichten, die du jetzt sendest, warten und gehen an diesen Agenten.',
    switchProfileFailed: profile => `Wechsel zu ${profile} fehlgeschlagen`,
    willSendTo: profile => `Wird an ${profile} gesendet`,
    placeholderStarting: 'Hermes wird gestartet…',
    placeholderPreparingPlugins: 'Plugins werden nach dem Update vorbereitet (Minuten)…',
    placeholderReconnecting: 'Verbindung zu Hermes wird wiederhergestellt…',
    placeholderFollowUp: 'Folge senden',
    useSuggestion: 'Vorschlag übernehmen',
    browseAllSessions: 'Alle Sessions durchsuchen…',
    newSessionPlaceholders: [
      'Was bauen wir?',
      'Geben Sie Hermes eine Aufgabe',
      'Was ist Ihnen wichtig?',
      'Beschreiben Sie, was Sie brauchen',
      'Was sollen wir angehen?',
      'Fragen Sie irgendetwas',
      'Beginnen Sie mit einem Ziel'
    ],
    followUpPlaceholders: [
      'Folge senden',
      'Mehr Kontext hinzufügen',
      'Anfrage verfeinern',
      'Was kommt als Nächstes?',
      'Weiter so',
      'Noch weiter',
      'Anpassen oder fortfahren'
    ],
    startVoice: 'Sprachkonversation starten',
    openDirective: 'Öffnen',
    queueMessage: 'Nachricht einreihen',
    steer: 'Laufenden Lauf steuern',
    redirect: 'Laufenden Lauf umleiten',
    stop: 'Stopp',
    send: 'Senden',
    speaking: 'Spricht',
    transcribing: 'Transkribiert',
    thinking: 'Denkt',
    muted: 'Stummgeschaltet',
    listening: 'Hört zu',
    muteMic: 'Mikrofon stummschalten',
    unmuteMic: 'Mikrofon einschalten',
    stopListening: 'Zuhören stoppen und senden',
    stopShort: 'Stopp',
    endConversation: 'Sprachkonversation beenden',
    endShort: 'Ende',
    stopDictation: 'Diktat stoppen',
    transcribingDictation: 'Transkribiert Diktat',
    voiceControls: 'Sprache',
    sessionControls: 'Sitzungssteuerung',
    voiceEngine: 'Sprachchat-Engine',
    voiceEngineChained: 'Sprache-zu-Text + Hermes-Stimme',
    voiceEngineLive: 'GPT-Live (Vollduplex, delegiert an Hermes)',
    voiceEngineLiveNeedsKey: 'GPT-Live: bei Nous oder ChatGPT anmelden oder einen OpenAI-API-Schlüssel hinzufügen',
    voiceEngineGeminiLive: 'Gemini Live (Vollduplex, delegiert an Hermes)',
    voiceEngineGeminiLiveNeedsKey: 'Gemini Live: einen Gemini-API-Schlüssel hinzufügen',
    voiceEngineNotInNous: 'GPT-Live läuft über dein Nous-Konto (bezahlter Zugang), deine ChatGPT-Anmeldung oder einen OpenAI-Schlüssel; die anderen Live-Stimmen laufen über dein eigenes xAI-, Google- oder ElevenLabs-Konto. Spracherkennung + Hermes-Stimme funktioniert mit Nous.',
    voiceAccessDescription: 'Live-Stimmen laufen über deine Abo-Anmeldung, deinen eigenen API-Schlüssel oder (GPT-Live) dein Nous-Konto. Unter Auto kommt zuerst deine eigene Anmeldung, dann dein API-Schlüssel, dann das Nous-Guthaben – jeweils, wenn das vorherige den Anruf nicht übernehmen kann.',
    voiceAccessUse: engine => `${engine} läuft über`,
    voiceAccessAuto: 'Erst Abo, dann API-Schlüssel',
    voiceAccessAutoNous: 'Erst Abo, dann API-Schlüssel, dann Nous',
    voiceAccessSubscriptionOnly: 'Nur Abo',
    voiceAccessApiKeyOnly: vendor => `Nur ${vendor}-API-Schlüssel`,
    voiceAccessNousOnly: 'Nur Nous-Guthaben',
    voiceAccessSignedIn: account => `${account}-Anmeldung: verbunden`,
    voiceAccessNotSignedIn: account => `${account}-Anmeldung: nicht verbunden`,
    voiceAccessNoSubscription: (engine, vendor) =>
      `${engine} bietet keine Anmeldung: Es läuft mit deinem ${vendor}-API-Schlüssel.`,
    voiceAccessKeyAdded: vendor => `${vendor}-API-Schlüssel: hinzugefügt`,
    voiceAccessKeyMissing: vendor => `${vendor}-API-Schlüssel: nicht hinzugefügt`,
    voiceAccessNous: held => (held ? 'Nous-Guthaben: verfügbar (bezahltes Nous-Konto)' : 'Nous-Guthaben: nicht verfügbar (braucht ein bezahltes Nous-Konto)'),
    voiceAccessNousRefresh: 'Nous-Guthaben: deine Nous-Anmeldung wird beim Start eines Anrufs erneuert',
    voiceAccessAddKey: 'API-Schlüssel hinzufügen',
    voiceAccessNextSubscription: account => `Nächster Anruf: dein ${account}-Abo`,
    voiceAccessNextChain: steps => `Nächster Anruf: ${steps} – jeweils, wenn das vorherige den Anruf nicht übernehmen kann`,
    voiceAccessThen: (before, after) => `${before}, dann ${after}`,
    voiceAccessStepPlan: account => `dein ${account}-Abo`,
    voiceAccessStepApiKey: vendor => `dein ${vendor}-API-Schlüssel`,
    voiceAccessStepNous: 'dein Nous-Guthaben',
    voiceAccessNextApiKey: vendor => `Nächster Anruf: dein ${vendor}-API-Schlüssel (minutengenau abgerechnet)`,
    voiceAccessNextNous: 'Nächster Anruf: dein Nous-Guthaben (sekundengenau abgerechnet)',
    voiceAccessNextNone: 'Nächster Anruf: noch nicht verfügbar.',
    voiceAccessNextPinned: 'Nächster Anruf: mit dieser Auswahl nicht verfügbar. Melde dich an oder wähle oben eine andere Option.',
    voiceAccessVoiceChatGptOnly: 'Diese Stimme funktioniert nur mit einer ChatGPT-Anmeldung. Anrufe nutzen die Standardstimme.',
    voiceAccessVoiceIgnored: 'Diese Stimme gibt es mit deiner ChatGPT-Anmeldung nicht. Anrufe nutzen die Standardstimme von ChatGPT.',
    voiceEngineChangeFailed: 'Sprachchat-Engine konnte nicht geändert werden',
    voiceEngineChainedShort: 'Sprache-zu-Text',
    voiceEngineLiveShort: 'GPT-Live',
    voiceEngineGeminiLiveShort: 'Gemini Live',
    voiceEngineAuto: 'Automatisch (beste Live-Stimme mit Schlüssel)',
    voiceEngineAutoPicked: name => `Automatisch — ${name}`,
    voiceEngineGrokLive: 'Grok Voice (Vollduplex, delegiert an Hermes)',
    voiceEngineGrokLiveNeedsKey: 'Grok Voice: anmelden oder einen xAI-API-Schlüssel hinzufügen',
    voiceEngineElevenLabsLive: 'ElevenLabs Realtime (Vollduplex, delegiert an Hermes)',
    voiceEngineElevenLabsLiveNeedsKey: 'ElevenLabs Realtime: einen ElevenLabs-API-Schlüssel hinzufügen',
    voiceEngineElevenLabsLiveShort: 'ElevenLabs',
    voiceEngineGrokLiveShort: 'Grok Voice',
    voiceEngineSignIn: account => `Mit ${account} anmelden`,
    voiceDictation: 'Sprachdiktat',
    speakReplies: 'Antworten vorlesen',
    stopSpeakingReplies: 'Antworten nicht mehr vorlesen',
    wakeWord: (phrase: string) => `Aktivierungswort „${phrase}“`,
    wakeWordListening: phrase => `Aufwachwort: „${phrase}“ — hört zu`,
    wakeWordOff: phrase => `Aufwachwort: „${phrase}“ — aus`,
    wakeWordPausedVoice: phrase => `Aufwachwort: „${phrase}“ — während Sprachchat pausiert`,
    lookupLoading: 'Sucht…',
    lookupNoMatches: 'Keine Treffer.',
    lookupTry: 'Versuchen Sie',
    lookupOr: 'oder',
    commonCommands: 'Häufige Befehle',
    hotkeys: 'Tastenkürzel',
    helpFooter: 'öffnet das volle Panel · Backspace schließt',
    commandDescs: {
      '/help': 'Desktop-Slash-Befehle anzeigen',
      '/clear': 'neue Session starten',
      '/resume': 'Gespeicherte Session fortsetzen',
      '/details': 'Transkript-Detailgrad steuern',
      '/copy': 'Auswahl oder letzte Assistenten-Nachricht kopieren',
      '/quit': 'hermes beenden',
      '/start': 'Start-Pings der Plattform ohne Antwort bestätigen',
      '/new': 'Neuen Desktop-Chat starten',
      '/topic': 'Telegram-DM-Themen-Sessions aktivieren oder prüfen',
      '/save': 'Aktuelles Transkript als JSON speichern',
      '/retry': 'Letzte Nachricht wiederholen (erneut an den Agent senden)',
      '/prompt': 'Nächsten Prompt in $EDITOR (Markdown) verfassen und dann senden',
      '/undo': 'N Benutzer-Turns zurückgehen und neu prompten (Standard 1)',
      '/title': 'Aktuelle Session umbenennen',
      '/handoff': 'Diese Session an eine Messaging-Plattform übergeben',
      '/branch': 'Letzte Nachricht in einen neuen Chat abzweigen',
      '/worktree': 'Isolierte Git-Worktrees anzeigen, auflisten, erstellen oder bereinigen',
      '/compress': 'Kontext dieser Unterhaltung komprimieren',
      '/rollback':
        'Dateisystem-Checkpoints auflisten oder wiederherstellen (Wiederherstellungen behalten Ihre manuellen Änderungen; --all überschreibt sie)',
      '/export': 'Ein Profil (Konfiguration, Skills, Theme) als teilbares Archiv exportieren',
      '/import': 'Ein geteiltes Profilarchiv als neues Profil importieren',
      '/stop': 'Aktiven Turn und Hintergrundprozesse stoppen',
      '/pause': "Neue Arbeit global pausieren (Notstopp); '/pause off' setzt fort",
      '/bg': 'Einen Prompt in einer separaten Hintergrund-Session ausführen',
      '/btw': 'Eine Nebenfrage zu dieser Unterhaltung stellen, ohne sie zu unterbrechen',
      '/agents': 'Aktive Agents und laufende Aufgaben anzeigen',
      '/journey': 'Den Gedächtnisgraphen öffnen – Skills und Erinnerungen im Zeitverlauf',
      '/queue':
        'Einen Prompt für den nächsten Turn einreihen oder eingereihte Prompts auflisten/bearbeiten/entfernen/verschieben/leeren',
      '/steer': 'Nach dem nächsten Tool-Aufruf eine Nachricht einfügen, ohne zu unterbrechen',
      '/goal': 'Ein dauerhaftes Ziel festlegen, an dem Hermes über mehrere Turns arbeitet, bis es erreicht ist',
      '/refine': 'Diese Unterhaltung jetzt prüfen und Erkenntnisse in Gedächtnis/Skills speichern',
      '/review': 'Einen unabhängigen Subagent starten, der die gerade besprochene Arbeit prüft (PR, Code, Doku)',
      '/loop': 'Einen Prompt in dieser Session in regelmäßigen Abständen erneut ausführen',
      '/plan': 'Einen Markdown-Umsetzungsplan in .hermes/plans/ schreiben, ohne etwas auszuführen',
      '/moa': 'Einen Prompt mit der Standard-Mixture-of-Agents-Vorlage ausführen und dann Ihr Modell wiederherstellen',
      '/status': 'Status der aktuellen Session anzeigen',
      '/context':
        'Detaillierte Ansicht des Kontextfensters mit Nutzungsanzeige, Aufschlüsselung nach Kategorie, Komprimierungsstatistik und Durchsatz anzeigen',
      '/whoami': 'Ihren Zugriff auf Slash-Befehle anzeigen (Admin / Benutzer)',
      '/profile': 'Aktives Hermes-Profil wechseln',
      '/personality': 'Eine vordefinierte Persönlichkeit festlegen',
      '/timestamps': '[HH:MM]-Zeitstempel bei Nachrichten und /history umschalten',
      '/diff': 'Git-Änderungen im Arbeitsverzeichnis anzeigen',
      '/yolo': 'YOLO umschalten – gefährliche Befehle automatisch genehmigen',
      '/approvals': 'Dauerhaften Genehmigungsmodus für gefährliche Befehle anzeigen oder festlegen',
      '/reasoning': 'Reasoning-Aufwand oder -Anzeige [<level> [--global]|show|hide|full|clamp]',
      '/skin': 'Desktop-Theme wechseln oder zum nächsten weiterschalten',
      '/wake': 'Desktop-Aktivierungswort-Listener steuern [on|off|status]',
      '/tools': 'Tools verwalten: /tools [list|disable|enable] [name...]',
      '/memory': 'Ausstehende Gedächtnis-Schreibvorgänge prüfen / Genehmigungssperre umschalten',
      '/bundles': 'Skill-Bundles auflisten (Aliasse /<name> für mehrere Skills)',
      '/pet': 'Ein Petdex-Maskottchen umschalten oder adoptieren (/pet, /pet list, /pet boba)',
      '/hatch': 'Ein neues Haustier erzeugen (öffnet den Generator)',
      '/learn':
        'Einen wiederverwendbaren Skill aus allem lernen, was Sie beschreiben (Ordner, URLs, dieser Chat, Notizen)',
      '/init': 'AGENTS.md-Projektanweisungen aus einem Repo-Scan erzeugen oder aktualisieren',
      '/suggestions': 'Vorgeschlagene Automatisierungen prüfen',
      '/blueprint': 'Eine Automatisierung aus einer Blueprint-Vorlage einrichten',
      '/browser': 'Browser des Agenten verwalten [connect|disconnect|status]',
      '/palette': 'Die unscharfe Befehlspalette öffnen (auch Strg+P)',
      '/usage': 'Token-Nutzung und Ratenlimits anzeigen; `reset` löst ein angespartes Codex-Limit-Reset ein',
      '/platform': 'Eine fehlerhafte Gateway-Plattform pausieren, fortsetzen oder auflisten',
      '/version': 'Hermes-Agent-Version anzeigen',
      '/debug': 'Debug-Bericht (Versionen, Konfigurationsschlüssel, Fehlerzähler; kein Logtext): zeigt zuerst den Datenschutzhinweis; /debug upload teilt Links',
      '/model': 'Modell für diese Session wechseln'
    },
    hotkeyDescs: {
      'composer.mention': 'Dateien, Ordner, URLs, git referenzieren',
      'composer.slash': 'Slash-Befehlspalette',
      'composer.help': 'diese Schnellhilfe (Löschen zum Schließen)',
      'composer.sendNewline': 'senden · Shift+Enter für neue Zeile',
      'composer.sendQueued': 'nächsten eingereihten Turn senden',
      'keybinds.openPanel': 'alle Tastaturkürzel',
      'composer.cancel': 'Popover schließen · Lauf abbrechen',
      'composer.history': 'Popover / Verlauf durchblättern'
    },
    attachUrlTitle: 'URL anhängen',
    attachUrlDesc: 'Hermes ruft die Seite ab und fügt sie als Kontext für diesen Turn hinzu.',
    urlPlaceholder: 'https://example.com/post',
    urlHintPre: 'Geben Sie die vollständige URL an, z. B. ',
    attach: 'Anhängen',
    queued: count => `${count} eingereiht`,
    queuedPaused: count => `${count} eingereiht — pausiert`,
    queuedOffline: count => `${count} eingereiht — wartet auf Verbindung`,
    queueUnconfirmedNote: 'Wurde möglicherweise schon ausgeführt. Prüfen Sie den Chat, bevor Sie sie erneut senden.',
    queueNotSentNote: 'Konnte nicht gesendet werden. Senden Sie sie erneut.',
    queuedAutomatic: count => `${count} automatisch`,
    queueAutomaticNote: 'Automatisch, nicht von dir',
    attachmentOnly: 'Nur-Anhang-Turn',
    emptyTurn: 'Leerer Turn',
    hiddenQueued: 'Einrichtungshinweis',
    attachments: count => `${count} Anhang${count === 1 ? '' : 'e'}`,
    editingInComposer: 'Bearbeitet im Composer',
    editingQueuedInComposer: 'Bearbeitet eingereihten Turn im Composer',
    restoredDraftNotice: 'Ihre nicht gesendete Nachricht wurde wiederhergestellt',
    restoredDraftUndo: 'Rückgängig',
    queueEdit: 'Bearbeiten',
    queueExpand: 'Ausklappen',
    queueCollapse: 'Einklappen',
    queueSendNext: 'Weiter',
    queueSteer: 'Steuern — laufenden Turn jetzt umleiten',
    queueSend: 'Senden',
    queueDelete: 'Löschen',
    queueResume: 'Fortsetzen',
    queueResumeTip: 'Durch Stopp pausiert — fortsetzen, um die eingereihten Turns zu senden',
    queueLostNote: 'Turn beim Neustart verloren',
    workerChecking: 'Vorheriger Lauf wird überprüft',
    workerPaused: 'Chat pausiert. Der vorherige Lauf ist möglicherweise noch aktiv.',
    workerStillPaused: 'Weiterhin pausiert. Der vorherige Lauf ist möglicherweise noch aktiv.',
    workerCheckAgain: 'Erneut prüfen',
    workerInspect: 'Fortschritt ansehen',
    workerLeavePaused: 'Pausiert lassen',
    workerCheckFailed: 'Prüfung fehlgeschlagen. Dieser Chat bleibt pausiert.',
    workerNoProgress: 'Noch kein Fortschritt gespeichert.',
    workerReadFailed: 'Gespeicherter Fortschritt konnte nicht geladen werden.',
    restoreImageDraft: 'Bildentwurf wiederherstellen',
    queueCancelFailed: 'Der wartende Zug konnte nicht entfernt werden',
    steerAnsweredTitle: 'Korrektur hat den Agenten erreicht',
    steerAnsweredBody: 'Die Verbindung brach ab, aber laut Hermes hat der Agent deine Korrektur erhalten und danach geantwortet, bevor der Zug endete. Sie wurde nicht erneut gesendet – prüfe in der Antwort, ob sie gewirkt hat.',
    steerUnansweredTitle: 'Korrektur gesendet, keine Antwort',
    steerUnansweredBody: 'Deine Korrektur wurde gesendet, aber der Zug endete, bevor der Agent darauf antwortete. Sie wurde nicht erneut gesendet – prüfe, ob sie gewirkt hat, bevor du sie wiederholst.',
    steerUnknownTitle: 'Korrektur nicht bestätigt',
    steerUnknownBody: 'Die Verbindung brach ab, bevor Hermes deine Korrektur bestätigte; die Zustellung lässt sich nicht prüfen. Sie wurde nicht erneut gesendet – sieh im Chat nach, bevor du sie wiederholst.',
    steerRanSeparatelyTitle: 'Als eigene Nachricht gesendet',
    steerRanSeparatelyBody: 'Die Verbindung brach ab, bevor Hermes deine Korrektur in den laufenden Zug lenken konnte, daher hat die Warteschlange sie als eigenen Zug ausgeführt. Sie wurde zugestellt und wird nicht erneut gesendet – die Antwort steht im Chat.',
    steerRanSeparatelyFailedTitle: 'Als eigene Nachricht gesendet, fehlgeschlagen',
    steerRanSeparatelyFailedBody: 'Die Verbindung brach ab, bevor Hermes deine Korrektur in den laufenden Zug lenken konnte, daher hat die Warteschlange sie als eigenen Zug ausgeführt, und dieser Zug endete mit einem Fehler. Sie wurde zugestellt und wird nicht erneut gesendet – sieh dir den Fehler im Chat an.',
    queueLostDiscard: 'Verwerfen',
    queueLostDiscardTip:
      'Das Gateway wurde mitten im Turn neu gestartet und kann ihn nicht abschließen. Verwirf ihn, damit die eingereihten Turns dahinter laufen.',
    queueStuckTitle: 'Eingereihte Nachricht nicht gesendet',
    queueStuckBody:
      'Ein eingereihter Turn konnte nicht gesendet werden. Er ist noch in der Warteschlange — versuchen Sie, ihn erneut zu senden.',
    queueUnsavedTitle: 'Eingereihte Nachricht nicht gespeichert',
    queueUnsavedBody:
      'Hermes konnte Ihre eingereihte Nachricht auf diesem Gerät nicht speichern. Sie wird trotzdem gesendet, aber lassen Sie Hermes bis dahin geöffnet, sonst geht die Nachricht verloren.',
    queueDroppedTitle: 'Eingereihte Eingabe verworfen',
    queueDroppedBody:
      'Dieser Hintergrund-Eintrag wurde verworfen, da seine Sitzung nach wiederholten Versuchen nicht fortgesetzt werden konnte. Die übrige Warteschlange ist unverändert.',
    previewUnavailable: 'Vorschau nicht verfügbar',
    previewLabel: label => `Vorschau ${label}`,
    couldNotPreview: label => `Vorschau von ${label} fehlgeschlagen`,
    removeAttachment: label => `${label} entfernen`,
    dictating: 'Diktiert',
    preparingAudio: 'Bereitet Audio vor',
    tapToHearReply: 'Zum Anhören der Antwort tippen',
    speakingResponse: 'Spricht Antwort',
    readingAloud: 'Liest vor',
    themeSuggestions: 'Desktop-Theme-Vorschläge',
    noMatchingThemes: 'Keine passenden Themes.',
    themeTryPre: 'Versuchen Sie ',
    themeTryPost: '.',
    attachLabel: 'Anhängen',
    files: 'Dateien…',
    folder: 'Ordner…',
    images: 'Bilder…',
    pasteImage: 'Bild einfügen',
    url: 'URL…',
    promptSnippets: 'Prompt-Schnipsel…',
    tipPre: 'Tipp: Geben Sie ',
    tipPost: ' ein, um Dateien inline zu referenzieren.',
    snippetsTitle: 'Prompt-Schnipsel',
    snippetsDesc: 'Wählen Sie einen Start-Prompt, um ihn in den Composer einzufügen.',
    dropFiles: 'Dateien zum Anhängen ablegen',
    dropSession: 'Ablegen, um diesen Chat zu verlinken',
    snippets: {
      codeReview: {
        label: 'Code-Review',
        description: 'Prüft die aktuelle Änderung auf Regressionen, übersehene Randfälle und fehlende Tests.',
        text: 'Bitte prüfe dies auf Bugs, Regressionen und fehlende Tests.'
      },
      implementationPlan: {
        label: 'Implementierungsplan',
        description: 'Skizziert einen Ansatz, bevor Code angefasst wird, damit der Diff fokussiert bleibt.',
        text: 'Bitte erstelle einen prägnanten Implementierungsplan, bevor du Code änderst.'
      },
      explainThis: {
        label: 'Erkläre dies',
        description: 'Erklärt, wie der ausgewählte Code funktioniert, und verlinkt die wichtigsten Dateien.',
        text: 'Bitte erkläre, wie das funktioniert, und zeige mir die Schlüsseldateien.'
      }
    }
  },
  statusStack: {
    rosterDelayed: seconds => `Subagenten-Updates verzögert · ${seconds} s`,
    hideStack: 'Statusstapel ausblenden',
    showStack: 'Statusstapel anzeigen',
    agents: 'Agents',
    background: count => `${count} Hintergrund`,
    backgroundTask: 'Hintergrundaufgabe',
    subagent: 'Subagent',
    goalActive: 'Ziel aktiv',
    goalBlocked: 'Ziel blockiert',
    goalNeedsYou: 'Ziel wartet auf dich',
    goalDone: 'Ziel erledigt',
    goalPaused: 'Ziel pausiert',
    goalWaiting: 'Ziel wartet',
    subagents: count => `${count} Subagent${count === 1 ? '' : 'en'}`,
    todos: (done, total) => `Aufgaben ${done}/${total}`,
    previousTodos: (done, total) => `Frühere Aufgaben ${done}/${total}`,
    running: 'Läuft',
    tasksRunning: count => (count === 1 ? '1 Aufgabe läuft' : `${count} Aufgaben laufen`),
    stop: 'Stopp',
    dismiss: 'Verwerfen',
    exit: code => `exit ${code}`,
    control: {
      goalActiveTurns: (turn, maxTurns) => `Runde ${turn}/${maxTurns}`,
      goalDoneTurns: turns => `${turns} Runde${turns === 1 ? '' : 'n'}`,
      goalTurn: turn => `Runde ${turn}`,
      goalActions: 'Ziel-Aktionen',
      copyGoal: 'Ziel kopieren',
      editGoal: 'Ziel bearbeiten',
      stopGoal: 'Ziel stoppen',
      viewDetails: 'Details ansehen',
      addCriterion: 'Kriterium hinzufügen',
      addCriterionDialogTitle: 'Kriterium hinzufügen',
      addCriterionPlaceholder: 'Kriterien-Text eingeben …',
      criterionLabel: 'Kriterium',
      pauseGoal: 'Ziel pausieren',
      resumeGoal: 'Ziel fortsetzen',
      continueGoal: turns => `Für ${turns} weitere Runden fortsetzen`,
      resumeNow: 'Jetzt fortsetzen',
      clearGoal: 'Ziel löschen',
      clearGoalConfirmTitle: 'Ziel löschen?',
      clearGoalConfirmBody: 'Möchten Sie das aktive Ziel wirklich löschen? Das kann nicht rückgängig gemacht werden.',
      copyCriterion: index => `Kriterium ${index} kopieren`,
      removeCriterion: index => `Kriterium ${index} entfernen`,
      removeCriterionConfirmTitle: index => `Kriterium ${index} entfernen?`,
      removeCriterionConfirmBody: index => `Möchten Sie Kriterium ${index} wirklich entfernen?`,
      clearCriteria: 'Alle Kriterien löschen',
      clearCriteriaConfirmTitle: 'Alle Kriterien löschen?',
      clearCriteriaConfirmBody: 'Möchten Sie wirklich alle Kriterien von diesem Ziel entfernen?',
      criteriaHeader: count => `Kriterien · ${count}`,
      noCriteria: 'Keine Kriterien',
      goalDetailsTitle: 'Ziel-Details',
      objectiveLabel: 'Zielvorgabe',
      goalChangedReopen: 'Dieses Ziel hat sich geändert, seit du das geöffnet hast. Brich ab und öffne es erneut, um das aktuelle Ziel zu bearbeiten.',
      contractOutcome: 'Ergebnis',
      contractVerification: 'Verifikation',
      contractConstraints: 'Einschränkungen',
      contractBoundaries: 'Grenzen',
      contractStopWhen: 'Stopp, wenn',
      waitBarrierTitle: 'Wartebedingung',
      waitUntil: target => `Warten bis ${target}`,
      waitSession: target => `Warten auf Session ${target}`,
      waitPid: pid => `Warten auf Prozess ${pid}`,
      qualityGatesTitle: 'Quality Gates',
      gateCommand: 'Befehl',
      gateAttempts: (attempts, max) => `${attempts}/${max} Versuche`,
      gateTimeout: seconds => `${seconds}s Timeout`,
      gateLastExit: code => (code === null ? 'Ausstehend' : `Exit-Code: ${code}`),
      loopActive: 'Loop aktiv',
      loopPaused: 'Loop pausiert',
      loopDeferred: 'Loop aufgeschoben',
      loopFinished: 'Loop beendet',
      loopRuns: runs => `${runs} Lauf${runs === 1 ? '' : 'läufe'}`,
      loopRunCount: (current, total) => `Lauf ${current}/${total}`,
      loopNext: time => `nächstes ${time}`,
      loopEverySeconds: seconds => `alle ${seconds}s`,
      loopEveryMinutes: minutes => `alle ${minutes}m`,
      loopEveryHours: hours => `alle ${hours}h`,
      loopSelfPaced: 'eigenes Tempo',
      loopActions: 'Loop-Aktionen',
      pauseLoop: 'Loop pausieren',
      resumeLoop: 'Loop fortsetzen',
      stopLoop: 'Loop stoppen',
      stopLoopConfirmTitle: 'Loop stoppen?',
      stopLoopConfirmBody: 'Möchten Sie diesen Loop wirklich stoppen?',
      dismissLoop: 'Loop verwerfen',
      dismissGoal: 'Ziel verwerfen',
      goalIdleHours: hours => `seit ${hours} Std. inaktiv`,
      goalIdleDays: days => `seit ${days} T. inaktiv`,
      loopPromptLabel: 'Prompt',
      loopCadenceLabel: 'Takt',
      loopUntilLabel: 'Bis-Bedingung',
      loopDeferredNotice: 'Ein aktives Ziel steuert derzeit die Session.',
      loopAwaitingResponse: 'Warten auf Antwort',
      heartbeatActive: 'Heartbeat aktiv',
      heartbeatPaused: 'Heartbeat pausiert',
      heartbeatEveryMinutes: minutes => `alle ${minutes}m`,
      heartbeatEveryHours: hours => `alle ${hours}h`,
      heartbeatEverySeconds: seconds => `alle ${seconds}s`,
      heartbeatNext: time => `nächstes ${time}`,
      dueWaitingForIdle: 'fällig — wartet auf Ruhezustand',
      heartbeatActions: 'Heartbeat-Aktionen',
      pauseHeartbeat: 'Heartbeat pausieren',
      resumeHeartbeat: 'Heartbeat fortsetzen',
      clearHeartbeat: 'Heartbeat löschen',
      clearHeartbeatConfirmTitle: 'Heartbeat löschen?',
      clearHeartbeatConfirmBody: 'Möchten Sie diesen Heartbeat wirklich löschen?',
      heartbeatFiredCount: count => `${count} Mal ausgelöst${count === 1 ? '' : ''}`,
      actionFailed: msg => `Aktion fehlgeschlagen: ${msg}`,
      actionSucceeded: 'Aktion erfolgreich',
      copySuccess: 'Kriterium in die Zwischenablage kopiert',
      copyFailure: 'Kriterium konnte nicht in die Zwischenablage kopiert werden',
      continuationFailed: 'Ziel-Fortsetzung konnte nicht übermittelt werden',
      continuationQueued: 'Ziel fortgesetzt — Fortsetzung in der Warteschlange, bis die aktuelle Runde endet',
      continuationBusy:
        'Ziel fortgesetzt — Session ist beschäftigt; stoppe zuerst die aktuelle Antwort (Stopp-Button oder Esc), um fortzufahren',
      controlUnavailable: msg => `Session-Steuerung nicht verfügbar: ${msg}`,
      mustUsePlatform: platform => `Das ist ein ${platform}-Chat. Verwenden Sie dafür ${platform}.`,
      cannotControl: 'Dieser Chat lässt sich von hier aus nicht steuern.',
      dismissError: 'Fehler verwerfen',
      add: 'Hinzufügen'
    },
    coding: {
      title: 'Arbeitsverzeichnis',
      noBranch: 'Kein Branch',
      detached: 'losgelöst',
      clean: 'Sauber',
      changed: count => `${count} geändert`,
      ahead: count => `${count} voraus`,
      behind: count => `${count} zurück`,
      review: 'Überprüfen',
      close: 'Schließen',
      openChanges: 'Änderungen öffnen',
      openFile: 'Datei öffnen',
      stage: 'Stagen',
      unstage: 'Unstagen',
      stageAll: 'Alles stagen',
      viewAsTree: 'Als Baum ansehen',
      viewAsList: 'Als Liste ansehen',
      revert: 'Zurücksetzen',
      revertAll: 'Alles zurücksetzen',
      revertConfirm:
        'Änderungen an dieser Datei verwerfen und sie in den committeten Zustand zurücksetzen? Das kann nicht rückgängig gemacht werden.',
      revertFolderConfirm:
        'Dieser ganze Ordner ist neu. Mit seinem gesamten Inhalt löschen? Das kann nicht rückgängig gemacht werden.',
      revertAllConfirm:
        'Alle Änderungen verwerfen und alle Dateien in den committeten Zustand zurücksetzen? Das kann nicht rückgängig gemacht werden.',
      revertAllCount: (count: number, newFolders: number) =>
        `Verworfene Änderungen: ${count}${newFolders > 0 ? `, darunter neue Ordner samt Inhalt: ${newFolders}` : ''}.`,
      listTruncated: (shown: number, total: number) =>
        `${shown} von ${total} Änderungen werden angezeigt. „Alles stagen“, „Alles zurücksetzen“ und „Commit“ erfassen auch die übrigen.`,
      staged: 'Gestaged',
      noChanges: 'Keine Änderungen',
      notRepo: 'Kein git-Repository',
      noDiff: 'Kein Diff zum Anzeigen',
      noDiffBecause: {
        failed: 'Die Änderungen konnten nicht geladen werden.',
        outside: 'Diese Datei liegt außerhalb des Ordners, der hier angezeigt werden darf.',
        refused: 'Diese Datei ist geschützt und kann hier nicht angezeigt werden.'
      },
      scopeUncommitted: 'Nicht committet',
      scopeBranch: 'Branch',
      scopeLastTurn: 'Letzte Runde',
      pinnedTo: title => `Angeheftet an ${title}`,
      pinnedToOtherChat: 'An einen anderen Chat angeheftet',
      ...deReviewContext,
      commit: 'Commit',
      commitAndPush: 'Commit & Push',
      commitPlaceholder: shortcut => `Nachricht (${shortcut} zum Committen)`,
      generateCommitMessage: 'Commit-Message generieren',
      stopGenerating: 'Generieren stoppen',
      createPr: 'PR erstellen',
      openPr: 'PR öffnen',
      ghMissing: 'Installieren Sie die GitHub CLI (gh) und melden Sie sich an, um PRs zu öffnen',
      agentShip: 'Hermes bitten, einen PR zu öffnen',
      agentShipUnavailable: 'Der Chat, der diese Änderungen besitzt, ist nicht auf dem Bildschirm.',
      agentShipPrompt:
        'Überprüfe die aktuellen Änderungen, committe sie mit einer klaren Conventional-Commit-Message, pushe den Branch und öffne einen Pull Request.',
      newBranch: 'Neuer Branch',
      branchOffFrom: base => `Neuer Branch von ${base}`,
      switchTo: branch => `Zu ${branch} wechseln`,
      switchFailed: branch => `Zu ${branch} konnte nicht gewechselt werden`,
      branchInFolder: (branch, folder) => `${branch}, ausgecheckt in ${folder}`,
      sessionBranches: count => (count === 1 ? '1 Branch' : `${count} Branches`),
      sessionBranchesTitle: 'Branches, an denen dieser Chat arbeitet',
      mainLane: 'Dieser Chat',
      worktrees: 'Worktrees'
    }
  },
  updates: {
    discontinuedTitle: 'Dieser Hermes-Build wird nicht mehr unterstützt',
    discontinuedBody:
      'Dieser Hermes-Build wird nicht mehr unterstützt und funktioniert möglicherweise nicht mehr — deinstallieren Sie ihn. Ihre Daten bleiben auf dem Datenträger.',
    channels: { stable: 'Stabil', canary: 'Canary' },
    appName: 'Hermes',
    availableBodyRelease: tag => `Version ${tag} ist bereit zur Installation.`,
    releaseAvailable: tag => `Version ${tag} ist verfügbar.`,
    checkingShort: 'Wird geprüft…',
    availableBodyAppInstaller:
      'Eine neue Hermes-Version ist bereit. Hermes wird geschlossen, Windows schließt das Update ab und Hermes startet automatisch neu.',
    applyingBodyAppInstaller:
      'Hermes wird geschlossen und Windows schließt das Update ab. Danach startet Hermes automatisch neu.',
    applyingCloseAppInstaller:
      'Dieses Fenster schließt sich, Windows schließt das Update ab und Hermes startet automatisch neu.',
    checkUnknownTitleAppInstaller: 'Update-Check fehlgeschlagen',
    checkUnknownBodyAppInstaller:
      'Windows konnte gerade nicht nach Updates suchen. Updates werden auch beim Neustart von Hermes automatisch installiert.',
    versionDetailsTitle: 'Versionsdetails',
    versionDetailsBody:
      'Diese Installation wird außerhalb der App verwaltet. Aktualisieren Sie sie auf dieselbe Weise, wie Sie sie installiert haben.',
    versionDetailsVersion: 'Version',
    versionDetailsClient: 'Dieses Gerät',
    versionDetailsBackend: 'Verbundenes Backend',
    versionDetailsCommit: 'Commit',
    versionDetailsBuildOrigin: 'Build-Ursprung',
    versionDetailsDistribution: 'Distribution',
    versionDetailsDistributionDesktop: 'Desktop-App',
    versionDetailsDistributionDesktopMsix: 'Desktop-App (MSIX)',
    versionDetailsDistributionDesktopInstaller: 'Desktop-App (Installer)',
    versionDetailsDistributionSourceInstaller: 'Quellcode (Installationsskript)',
    versionDetailsDistributionSourceInstallerDesktop: 'Quellcode (Installationsskript) + hermes desktop',
    versionDetailsDistributionSource: 'Quellcode',
    versionDetailsDistributionSourceDesktop: 'Quellcode + hermes desktop',
    versionDetailsDistributionStore: 'Microsoft Store',
    versionDetailsRuntime: 'Laufzeit',
    versionDetailsRuntimeEmbedded: 'Eingebettete Laufzeit',
    versionDetailsRuntimeExternal: 'Extern (nutzt die Laufzeit des Computers)',
    versionDetailsInstallId: 'Installations-ID',
    versionDetailsUncommittedChanges: 'nicht committete Änderungen',
    version: value => `Version ${value}`,
    versionUnavailable: 'Version nicht verfügbar',
    bundleOutOfSync: 'App-Build ist veraltet',
    bundleOutOfSyncDesc:
      'Die Hermes-Laufzeit wurde aktualisiert, die Desktop-App selbst ist aber noch ein älterer Build – neue Oberflächenfunktionen (wie der Bot-Modus) fehlen, bis sie aktualisiert wird. Führen Sie das Update unten aus, um die App neu zu bauen. Falls das die Warnung nicht behebt, installieren Sie den neuesten Desktop-Installer neu.',
    bundleOutOfSyncAction: 'Installer herunterladen',
    bundleSwapPending: 'Neustart zum Abschließen des Updates',
    bundleSwapPendingDesc:
      'Die aktualisierte App ist bereits installiert — Hermes muss nur noch neu gestartet werden, um sie zu laden. Chats und Einstellungen bleiben unberührt.',
    bundleSwapPendingAction: 'Hermes neu starten',
    checkNow: 'Jetzt prüfen',
    seeWhatsNew: 'Neuigkeiten ansehen',
    releaseNotes: 'Versionshinweise',
    autoUpdate: {
      title: 'Updates automatisch installieren',
      desc: 'Beim ersten Start nach der Anmeldung lädt Hermes das neueste Update Ihres Update-Kanals und startet sich neu. Läuft auf einem Gateway gerade eine Aufgabe, wartet Hermes. Pro Anmeldung gibt es einen Versuch.',
      descBootScoped:
        'Beim ersten Start nach dem Hochfahren dieses Computers lädt Hermes das neueste Update Ihres Update-Kanals und startet sich neu. Läuft auf einem Gateway gerade eine Aufgabe, wartet Hermes. Pro Systemstart gibt es einen Versuch. (Dieses System meldet keine Anmeldesitzungen, daher gilt „pro Anmeldung“ hier als „pro Systemstart“.)',
      unsupported: 'Automatische Updates sind unter macOS und Linux verfügbar.',
      saveFailed: 'Automatische Updates konnten nicht geändert werden',
      deferredTitle: 'Automatisches Update wartet',
      deferredMessage:
        'Ein Gateway erledigt gerade eine Aufgabe. Hermes aktualisiert sich, sobald sie abgeschlossen ist.',
      skippedTitle: 'Automatisches Update übersprungen',
      skippedDirty:
        'Dieser Hermes-Checkout enthält lokale Änderungen und wurde daher nicht automatisch aktualisiert. Aktualisieren Sie manuell, wenn Sie bereit sind.',
      skippedUnreleasedBranch:
        'Dieser Hermes-Checkout folgt einem Branch, der nicht die Release-Linie ist, und wurde daher nicht automatisch aktualisiert. Aktualisieren Sie manuell, wenn Sie bereit sind.',
      checkFailed: 'Hermes konnte nicht nach Updates suchen. Bei Ihrer nächsten Anmeldung wird es erneut versucht.',
      last: (outcome: string, age: string) => `Letztes automatisches Update: ${outcome} · ${age}`,
      outcomes: {
        'handed-off': 'installiert',
        updated: 'installiert',
        'up-to-date': 'bereits aktuell',
        failed: 'fehlgeschlagen',
        'skipped-dirty': 'übersprungen (lokale Änderungen)',
        'skipped-unsupported': 'für diese Installation nicht unterstützt',
        'skipped-busy': 'übersprungen (eine Aktualisierung lief bereits)',
        'skipped-unreleased-branch': 'übersprungen (Branch ist nicht die Release-Linie)',
        'check-failed': 'Prüfung fehlgeschlagen',
        'deferred-timeout': 'übersprungen (Gateway blieb beschäftigt)'
      }
    },
    onLatest: 'Sie verwenden die neueste Version.',
    installing: 'Ein Update wird derzeit installiert.',
    cantReach: 'Der Update-Server konnte nicht erreicht werden.',
    tapCheck: 'Tippen Sie auf „Jetzt prüfen“, um nach Updates zu suchen.',
    updateReady: count => `Ein neues Update ist bereit (${count} Änderung${count === 1 ? '' : 'en'} enthalten).`,
    updateReadyUnknown: 'Ein neues Update ist bereit.',
    lastChecked: age => `Zuletzt geprüft ${age}`,
    justNowSuffix: ' · gerade eben',
    never: 'nie',
    justNow: 'gerade eben',
    minAgo: count => `${count} Min. zuvor`,
    hoursAgo: count => `${count} Std. zuvor`,
    daysAgo: count => `${count} Tage zuvor`,
    stages: {
      idle: 'Wird vorbereitet…',
      prepare: 'Wird vorbereitet…',
      fetch: 'Wird heruntergeladen…',
      pull: 'Fast fertig…',
      pydeps: 'Wird abgeschlossen…',
      update: 'Aktualisiert Hermes…',
      rebuild: 'Baut die Desktop-App neu…',
      restart: 'Startet Hermes neu…',
      done: 'Update abgeschlossen',
      manual: 'Über Ihr Terminal aktualisieren',
      guiSkew: 'Desktop-App aktualisieren',
      error: 'Update pausiert'
    },
    checking: 'Nach Updates wird gesucht…',
    checkFailedTitle: 'Update-Check fehlgeschlagen',
    tryAgain: 'Erneut versuchen',
    notAvailableTitle: 'Kein Update verfügbar',
    unsupportedMessage: 'Diese Hermes-Version kann sich nicht aus der App heraus aktualisieren.',
    connectionRetry: 'Prüfen Sie Ihre Verbindung und versuchen Sie es erneut.',
    gitUnusable: 'Hermes konnte Git auf diesem Computer nicht ausführen und daher nicht nach Updates suchen.',
    connectionSettings: 'Verbindungseinstellungen',
    openDownloadPage: 'Download-Seite öffnen',
    latestBody: 'Sie verwenden die neueste Version.',
    latestBodyBackend: 'Das Backend läuft mit der neuesten Version.',
    latestBodyBackendTrack: track => `Das Backend läuft mit der neuesten Version (${track}).`,
    latestBodyBackendAhead: track => `Das Backend ist dem neuesten Release voraus (${track}).`,
    allSetTitle: 'Alles bereit',
    availableTitle: 'Neues Update verfügbar',
    availableBody: 'Eine neue Hermes-Version ist bereit zur Installation.',
    availableTitleBackend: 'Backend-Update verfügbar',
    availableBodyBackend: 'Eine neuere Version des verbundenen Hermes-Backends ist bereit zur Installation.',
    availableBodyNoChangelog:
      'Eine neuere Version ist bereit. Release-Notizen sind für diesen Installationstyp nicht verfügbar.',
    updateNow: 'Jetzt aktualisieren',
    restartToUpdate: 'Zum Aktualisieren neu starten',
    updateStagedReady: 'Update bereit — zum Anwenden neu starten',
    updatePreparingBackground: 'Update wird im Hintergrund vorbereitet…',
    maybeLater: 'Später',
    moreChanges: count => `+ ${count} weitere Änderung${count === 1 ? '' : 'en'} enthalten.`,
    copyFullLog: 'Vollständiges Änderungsprotokoll kopieren',
    manualTitle: 'Über Ihr Terminal aktualisieren',
    manualUnavailableTitle: 'Aktualisierung hier nicht möglich',
    manualBody:
      'Sie haben Hermes über die Befehlszeile installiert, daher laufen Updates auch dort. Fügen Sie dies in Ihr Terminal ein:',
    manualPickedUp: 'Hermes übernimmt die neue Version beim nächsten Start.',
    manualBodyBackend:
      'Das Hermes-Backend wird außerhalb dieser App verwaltet. Führen Sie dies auf dem Server aus, der es hostet:',
    manualPickedUpBackend: 'Das Backend lädt die neue Version, sobald das Update abgeschlossen ist.',
    guiSkewTitle: 'Desktop-App aktualisieren',
    guiSkewBody:
      'Das Backend wurde aktualisiert, aber dieses Desktop-App-Paket nicht. Aktualisieren oder installieren Sie die Hermes-Desktop-App neu (Ihr AppImage / .deb / .rpm), um beide abzugleichen.',
    copy: 'Kopieren',
    copied: 'Kopiert',
    done: 'Fertig',
    applyingBody:
      'Der Hermes-Updater übernimmt in einem eigenen Fenster und öffnet Hermes automatisch wieder, wenn er fertig ist. Bitte öffnen Sie Hermes während des Updates nicht selbst erneut.',
    applyingBodyBackend:
      'Das Remote-Backend wendet das Update an und startet neu. Hermes verbindet sich automatisch wieder, wenn es zurück ist.',
    applyingClose: 'Dieses Fenster schließt sich während des Updates, dann öffnet sich Hermes von selbst wieder.',
    errorTitle: 'Update nicht abgeschlossen',
    errorBody: 'Keine Sorge – es ging nichts verloren. Sie können es jetzt erneut versuchen.',
    blockerTitle: 'Lokale Vorschauen schließen, um Hermes zu aktualisieren?',
    blockerBody:
      'Hermes muss diese lokalen Vorschauen vor dem Update stoppen. Ihre Dateien werden dabei weder geändert noch gelöscht.',
    foreignBlockerTitle: 'Andere Prozesse schließen, um Hermes zu aktualisieren',
    foreignBlockerBody:
      'Hermes kann diese Prozesse nicht sicher automatisch beenden. Schließen Sie die App, das Terminal oder den Dienst, zu dem sie gehören, und versuchen Sie das Update erneut.',
    mixedBlockerBody:
      'Hermes kann die unten aufgeführten lokalen Vorschauen schließen. Andere Prozesse müssen manuell geschlossen werden, bevor das Update fortgesetzt werden kann.',
    closePreviewsAndUpdate: 'Vorschauen schließen und aktualisieren',
    closePreviewsAndCheckAgain: 'Vorschauen schließen und erneut prüfen',
    localPreview: 'Lokale Vorschau',
    portLabel: port => `Port ${port}`,
    pidLabel: pid => `PID ${pid}`,
    technicalDetails: 'Technische Details',
    notNow: 'Nicht jetzt',
    clientAlsoBehindTitle: 'Desktop-App ist veraltet',
    clientAlsoBehindMessage:
      'Das Backend ist aktuell, aber diese Desktop-App läuft noch auf einer älteren Version. Aktualisieren Sie sie, um die neuesten Fixes zu erhalten.',
    clientAlsoBehindAction: 'Desktop-App aktualisieren',
    everythingDispatched: 'Update ausgelöst',
    everythingSkipped: 'Übersprungen',
    everythingRowFailed: 'Update fehlgeschlagen',
    everythingFanoutFailedTitle: 'Andere Instanzen konnten nicht aktualisiert werden',
    changeLogNew: 'Neuigkeiten',
    changeLogFixed: 'Behoben',
    changeLogFaster: 'Schneller',
    changeLogImproved: 'Verbessert',
    changeLogOther: 'Weitere Verbesserungen',
    changeLogFallbackLabel: 'In diesem Update',
    changeLogFallbackItem: 'Verbesserungen und Fehlerbehebungen',
    wait: deUpdateWait,
    applyStatus: {
      preparing: 'Aktualisiert Backend…',
      pulling: 'Backend wird aktualisiert…',
      restarting: 'Backend startet neu, um das Update zu laden…',
      notAvailable: 'Kein Update für dieses Backend verfügbar.',
      failed: 'Backend-Update fehlgeschlagen.',
      noReturn:
        'Das Backend kam nicht wieder online. Das Update wurde möglicherweise nicht abgeschlossen — prüfen Sie den Backend-Host.'
    }
  },
  install: {
    stageStates: {
      pending: 'Ausstehend',
      running: 'Am Installieren',
      succeeded: 'Fertig',
      skipped: 'Übersprungen',
      failed: 'Fehlgeschlagen'
    },
    oneTimeTitle: 'Hermes braucht eine einmalige Installation',
    unsupportedDesc: platform =>
      `Die automatische Installation beim ersten Start ist auf ${platform} noch nicht verfügbar. Öffnen Sie ein Terminal, führen Sie den Befehl unten aus und starten Sie die App dann neu. Bei späteren Starts wird dieser Schritt übersprungen.`,
    installCommand: 'Installationsbefehl',
    copyCommand: 'Befehl kopieren',
    viewDocs: 'Installations-Doku ansehen',
    installTo: 'Wird installiert nach',
    retryAfterRun: "Ich hab's ausgeführt – erneut versuchen",
    chooseCloudAgents: 'Wähle die zu verbindenden Agenten aus. Der erste wird jetzt geöffnet.',
    runLocally: 'Hermes lokal ausführen',
    fullDesktopDownload: 'Downloadseite für die vollständige Desktop-App öffnen.',
    remoteAccessOff: 'Der Zugriff auf diesen Computer ist für entfernte Agenten anfangs deaktiviert.',
    changeCloudAccount: 'Anderes Konto oder Team verwenden',
    setupChoiceTitle: 'Hermes Desktop einrichten',
    setupChoiceDesc:
      'Verbinden Sie diese App mit einem Hermes Gateway, das Sie bereits betreiben, oder installieren Sie Hermes lokal auf diesem Computer.',
    connectExistingTitle: 'Mit bestehendem Hermes verbinden',
    connectExistingShort: 'Bestehendes verbinden',
    connectExistingDesc:
      'Ein Remote-Backend mit Session-Token oder Browser-Anmeldung verwenden. Es wird keine lokale Installation gestartet.',
    installLocalTitle: 'Hermes lokal installieren',
    installLocalDesc:
      'Hermes herunterladen, seine Python-Umgebung erstellen und das Backend auf diesem Computer ausführen.',
    localStartUnavailable:
      'Die lokale Installation konnte nicht gestartet werden. Starten Sie Hermes Desktop neu und versuchen Sie es erneut.',
    remoteSetupTitle: 'Mit bestehendem Hermes verbinden',
    remoteSetupDesc:
      'Geben Sie die URL Ihres Gateways ein. Hermes Desktop erkennt, ob ein Token oder eine Browser-Anmeldung nötig ist.',
    remoteUrlTitle: 'Gateway-URL',
    remoteUrlDesc:
      'Verwenden Sie die Basis-URL des Hermes Gateways, bei Remote-Gateways einschließlich https://.',
    remoteUrlPlaceholder: 'https://gateway.example.com/hermes',
    probing: 'Gateway-Authentifizierung wird erkannt...',
    probeError: 'Dieses Hermes Gateway konnte nicht erreicht werden.',
    probeErrorDetails: 'Details',
    identityProvider: 'Ihr Identity-Provider',
    authTitle: 'Authentifizierung',
    authNeedsOauth: provider => `Melden Sie sich mit ${provider} an, bevor Sie dieses Gateway testen.`,
    authSignedIn: 'Browser-Sign-in abgeschlossen.',
    connected: 'Verbunden',
    signIn: 'Anmelden',
    signInWith: provider => `Mit ${provider} anmelden`,
    enterUrlFirst: 'Geben Sie zuerst eine Gateway-URL ein.',
    signInIncomplete: 'Das Anmeldefenster wurde geschlossen, bevor die Authentifizierung abgeschlossen war.',
    tokenTitle: 'Session-Token',
    tokenDesc: 'Fügen Sie das Session-Token aus der .env-Datei des Remote-Gateways ein.',
    pasteSessionToken: 'Session-Token einfügen',
    incompleteSignInTest: 'Melden Sie sich an, bevor Sie dieses OAuth-geschützte Gateway testen.',
    incompleteTokenTest: 'Geben Sie ein Session-Token ein, bevor Sie dieses Gateway testen.',
    testConnection: 'Verbindung testen',
    testSucceeded: (baseUrl, version) => `Verbunden mit ${baseUrl}${version ? ` (${version})` : ''}.`,
    applyRemote: 'Übernehmen und neu verbinden',
    backToSetup: 'Zurück',
    failedTitle: 'Installation fehlgeschlagen',
    settingUpTitle: 'Hermes Agent wird eingerichtet',
    finishingTitle: 'Wird abgeschlossen',
    failedDesc:
      'Einer der Installationsschritte ist fehlgeschlagen. Unter Windows kann das passieren, wenn eine andere Hermes-CLI- oder Desktop-Instanz läuft. Beenden Sie alle laufenden Hermes-Instanzen und versuchen Sie es dann erneut. Das vollständige Protokoll finden Sie in den Details unten oder im Desktop-Log.',
    activeDesc:
      'Das ist eine einmalige Einrichtung. Der Hermes-Installer lädt Abhängigkeiten herunter und konfiguriert Ihren Computer. Bei späteren Starts wird dieser Schritt übersprungen.',
    progress: (completed, total) => `${completed} von ${total} Schritten fertig`,
    currentStage: stage => ` – gerade: ${stage}`,
    fetchingManifest: 'Installer-Manifest wird geholt...',
    error: 'Fehler',
    hideOutput: 'Installer-Ausgabe ausblenden',
    showOutput: 'Installer-Ausgabe anzeigen',
    lines: count => `${count} Zeile${count === 1 ? '' : 'n'}`,
    noOutput: 'Noch keine Ausgabe.',
    cancelling: 'Wird abgebrochen...',
    cancelInstall: 'Installation abbrechen',
    transcriptSaved: 'Vollständiges Protokoll gespeichert unter',
    copiedOutput: 'Kopiert!',
    copyOutput: 'Ausgabe kopieren',
    reloadRetry: 'Neu laden und erneut versuchen',
    openLogs: 'Logs öffnen'
  },
  onboarding: deOnboarding,
  pageDescriptions: {
    inbox: 'Ergebnisse, die deine Agenten dir geschickt haben, neueste zuerst.',
    library: 'Bilder, Dateien und Links, die deine Agenten erstellt oder gespeichert haben – alles an einem Ort.',
    agent: 'Was dieser Agent kann, was er weiß und wann er selbstständig arbeitet.',
    providers:
      'Die KI-Dienste, auf denen dieser Agent läuft. Melde dich mit einem Konto an oder füge einen Schlüssel hinzu.',
    toolsKeys: 'Schlüssel, mit denen deine Agenten externe Werkzeuge wie Websuche oder Sprache nutzen können.',
    mainModel: 'Das Modell, mit dem neue Chats starten, und wie gründlich es nachdenkt.',
    behavior: 'Wie deine Agenten mit dir sprechen und was sie in einem Chat anzeigen.',
    projectsDiscovery:
      'Wo deine Agenten auf diesem Computer arbeiten und welche Ordner Hermes nach Projekten durchsucht.'
  },
  freeTier: {
    providerRowTitle: 'Nous · Gratis-Tarif',
    providerRowPitch: 'Melden Sie sich mit einem Nous-Konto an, um mehr Modelle und Tools freizuschalten.',
    readyTitle: 'Hermes ist bereit.',
    readyCaption: 'Kostenlos · Verbindungen inklusive',
    begin: 'Loslegen',
    signInInstead: 'Stattdessen mit einem Nous-Konto anmelden',
    otherProviders: 'Andere Anbieter',
    stripTitle: 'Kostenlose Nous-Inferenz und Verbindungen sind jetzt verfügbar.',
    stripBody: 'Öffnen Sie die Modellauswahl, um sie auszuprobieren, oder melden Sie sich mit einem Nous-Konto an.',
    openModelPicker: 'Modellauswahl öffnen',
    dismiss: 'Ausblenden',
    providerName: 'Nous',
    statusLabel: model => `Nous · ${model}`,
    signIn: 'Anmelden',
    signInHeading: 'Melden Sie sich mit einem Nous-Konto an, um mehr Modelle und Tools freizuschalten.',
    settingUp: 'Kostenlose Inferenz wird eingerichtet…',
    finishInBrowser: 'Im Browser abschließen',
    doNotShare: 'Diesen Code nicht weitergeben.',
    openPageAgain: 'Seite erneut öffnen',
    waiting: 'Warten auf Anmeldung…',
    finishingHeading: 'Anmeldung wird abgeschlossen…',
    finishingBody: 'Im Browser bestätigt. Ihre Konto-Tokens werden abgerufen.',
    signedInAsLabel: 'Angemeldet als',
    signedIn: 'Angemeldet.',
    completedBody: 'Ihr Konto hat jetzt Zugriff auf Inferenz und Tools.',
    reconnect: 'Neu verbinden',
    openConnectors: 'Konnektoren öffnen',
    defaultModel: 'Standardmodell',
    change: 'Ändern',
    done: 'Fertig',
    notNow: 'Nicht jetzt',
    tryAgain: 'Erneut versuchen',
    didNotComplete: 'Anmeldung nicht abgeschlossen',
    timedOutHeading: 'Anmeldung abgelaufen',
    timedOutBody: 'Der Code wurde nicht rechtzeitig verwendet. Sie bleiben im kostenlosen Tarif.',
    errorBody: 'Die Anmeldung wurde nicht abgeschlossen; starten Sie sie erneut.',
    busyHeading: 'Fast geschafft',
    busyBody: wait =>
      `Hermes konnte Ihre Anmeldung nicht abschließen, weil der Nous-Dienst ausgelastet ist. Versuchen Sie es in ${wait} erneut. Ihre Session bleibt so lange erhalten.`,
    unreachableBody:
      'Hermes konnte den Nous-Dienst nicht erreichen, um Ihre Anmeldung abzuschließen. Prüfen Sie Ihre Internetverbindung und versuchen Sie es erneut. Ihre Session bleibt erhalten.',
    alreadySignedInHeading: 'Bereits angemeldet.',
    alreadySignedInBody: 'Dieses Hermes ist bereits mit einem Nous-Konto angemeldet.',
    offer: {
      heading: 'Mit Hermes weitermachen',
      body: 'Sie nutzen das kostenlose Kontingent. Wenn Sie Hermes weiter verwenden, stoßen Sie bald an Grenzen. Melden Sie sich mit einem kostenlosen Nous-Konto an, um ein größeres Kontingent zu erhalten.',
      signIn: 'Anmelden',
      notNow: 'Nicht jetzt'
    },
    setupFailed: {
      gateClosed:
        'Diese Hermes-Version kann ohne Nous-Konto nicht starten. Melden Sie sich an oder legen Sie eines an – kostenlos und in einer Minute erledigt.',
      paused:
        'Chatten ohne Anmeldung ist vorübergehend pausiert. Hermes prüft weiter. Die Anmeldung ist kostenlos, und Sie können sofort weitermachen.',
      rateLimited: wait =>
        `Gerade starten sehr viele Leute, deshalb versucht Hermes es in ${wait} erneut. Die Anmeldung ist kostenlos und überspringt das Warten.`,
      unreachable:
        'Hermes konnte den Nous-Dienst nicht erreichen. Prüfen Sie Ihre Internetverbindung und tippen Sie dann auf „Erneut versuchen“. Oder verbinden Sie vorerst einen anderen Anbieter.',
      serverError:
        'Beim Nous-Dienst ist ein Fehler aufgetreten. Tippen Sie gleich auf „Erneut versuchen“ oder verbinden Sie vorerst einen anderen Anbieter.',
      powRequired:
        'Der Nous-Server verlangt einen Proof of Work, den Ihr Agent noch nicht unterstützt. Melden Sie sich an oder legen Sie ein kostenloses Nous-Konto an, um fortzufahren.',
      locked:
        'Diese Session kann ohne Anmeldung nicht fortgesetzt werden. Melden Sie sich an oder legen Sie ein kostenloses Nous-Konto an, um weiterzumachen.',
      generic:
        'Hermes konnte den kostenlosen Zugang ohne Anmeldung nicht einrichten. Die Anmeldung ist kostenlos — oder verbinden Sie einen anderen Anbieter.',
      signInBelow: 'Die Anmeldung ist kostenlos. Wählen Sie unten Nous.',
      tryAgain: 'Erneut versuchen',
      retrying: 'Wird erneut versucht…'
    }
  },
  modelPicker: {
    title: 'Modell wechseln',
    current: 'aktuell:',
    unknown: '(unbekannt)',
    search: 'Anbieter und Modelle filtern...',
    noModels: 'Keine Modelle gefunden.',
    addProvider: 'Anbieter hinzufügen',
    loadFailed: 'Modelle konnten nicht geladen werden',
    loadingIntoMemory: 'Wird in den Speicher geladen',
    downloading: 'Wird heruntergeladen',
    localDownloadsHeading: 'Lokal',
    noAuthenticatedProviders: 'Keine authentifizierten Anbieter.',
    pro: 'Pro',
    proNeedsSubscription: 'Pro-Modelle benötigen ein bezahltes Nous-Abo.',
    free: 'Kostenlos',
    freeTier: 'Kostenlose Stufe',
    priceTitle: 'Eingabe-/Ausgabepreis pro Million Tokens',
    wasPrice: 'war',
    customModel: 'Eigenes Modell',
    addCustomModelAction: 'Eigenes Modell hinzufügen…',
    customModelPlaceholder: 'Modell-ID eingeben, z. B. openai/gpt-5',
    customModelUse: (model, provider) => `„${model}“ als eigenes Modell bei ${provider} verwenden`,
    today: 'Heute',
    week: 'Woche',
    month: 'Monat',
    topTier: 'Große Modelle (monatlich)',
    included: 'Alle Modelle unten sind enthalten',
    pausedRenewal: 'pausiert: Verlängerung unbezahlt',
    pausedOther: 'pausiert',
    includedUsedUp: 'Inklusivvolumen aufgebraucht',
    limitReached: (name: string) => `${name} erreicht`,
    limitNames: {
      day: 'Tageslimit',
      month: 'Monatslimit',
      top_tier: 'Monatslimit für große Modelle',
      week: 'Wochenlimit'
    },
    limitThenCredits: 'kostenpflichtige Modelle nutzen jetzt dein Guthaben (Pay-as-you-go)',
    limitThenCreditsLarge: 'Große Modelle nutzen jetzt dein Guthaben (Pay-as-you-go)',
    limitThenWait: 'bis dahin nur kostenlose Modelle',
    limitThenWaitLarge: 'Große Modelle bis dahin pausiert',
    percentUsed: (percent: string) => `${percent} genutzt`,
    resetsIn: (duration: string) => `Zurücksetzung in ${duration}`,
    usageFree: 'Kostenlos',
    usageBasis: (model: string) => `1× = Preis von ${model}`,
    usageMultiplierTip: (multiplier: string, model: string) =>
      `Verbraucht pro Anfrage etwa ${multiplier}× so viel von deinem Plan wie ${model}.`,
    usageLessTip: (model: string) => `Verbraucht pro Anfrage weniger von deinem Plan als ${model}.`,
    sectionRecommended: 'Empfohlen',
    sectionOther: 'Weitere Modelle'
  },
  modelVisibility: {
    title: 'Modelle',
    search: 'Modelle suchen',
    noAuthenticatedProviders: 'Keine authentifizierten Anbieter.',
    addProvider: 'Anbieter hinzufügen…',
    addCustomModel: 'Eigenes Modell hinzufügen',
    removeCustomModel: 'Eigenes Modell entfernen',
    resetToDefaults: 'Auf Standard zurücksetzen',
    resetConfirm: 'Modellsichtbarkeit auf Standard zurücksetzen?',
    resetDescription:
      'Ihre Auswahl sichtbarer und ausgeblendeter Modelle wird gelöscht, und jeder Anbieter zeigt wieder seine Standardliste. Eigene Modelle bleiben erhalten und werden angezeigt.',
    resetAction: 'Zurücksetzen'
  },
  shell: {
    windowControls: 'Fenster-Bedienelemente',
    paneControls: 'Panele-Bedienelemente',
    appControls: 'App-Bedienelemente',
    modelMenu: deModelMenu,
    modelOptions: {
      noOptions: 'Keine Optionen für dieses Modell',
      options: 'Optionen',
      thinking: 'Denken',
      fast: 'Schnell',
      ultrafast: 'Ultrafast',
      useStandardSpeed: 'Standardgeschwindigkeit verwenden',
      effort: 'Aufwand',
      minimal: 'Minimal',
      low: 'Niedrig',
      medium: 'Mittel',
      high: 'Hoch',
      xhigh: 'Extra hoch',
      max: 'Max',
      ultra: 'Ultra',
      persistent: 'Dauerhaft',
      sendsOnRoute: (level: string) => `sendet ${level} auf dieser Route`,
      updateFailed: 'Aktualisierung der Modelloptie schlug fehl',
      fastFailed: 'Aktualisierung des Schnell-Modus schlug fehl',
      daybreak: 'Daybreak',
      daybreakFailed: 'Aktualisierung von Daybreak schlug fehl',
      extendedContext: (size: string) => `${size} Kontext`
    },
    gatewayMenu: {
      connectionLabel: 'Verbindung',
      inferenceLabel: 'Inferenz',
      gateway: 'Gateway',
      connected: 'Verbunden',
      connecting: 'Wird verbunden',
      offline: 'Offline',
      inferenceReady: 'Inference bereit',
      inferenceNotReady: 'Inference nicht bereit',
      checkingInference: 'Inference wird geprüft',
      disconnected: 'Getrennt',
      reconnectGateway: 'Gateway neu verbinden',
      openSystem: 'System-Panel öffnen',
      connection: label => `Verbindung: ${label}`,
      recentActivity: 'Letzte Aktivität',
      viewAllLogs: 'Alle Logs ansehen →',
      messagingPlatforms: 'Messaging-Plattformen',
      machineStatus: (machine, status) => `Status von ${machine}: ${status}`,

      address: 'Adresse',
      cloudMachine: 'Hermes-Cloud-Maschine',
      deviceActions: device => `Gerätedetails und Aktionen: ${device}`,
      expandAgentsFor: device => `Agenten von ${device} ausklappen`,
      collapseAgentsFor: device => `Agenten von ${device} einklappen`,
      openInSettings: 'In Einstellungen öffnen',
      ordering: 'Reihenfolge',
      troubleshootConnection: 'Verbindungsprobleme beheben',
      viewActivity: 'Aktivität anzeigen',
      reconnectDevice: 'Dieses Gerät neu verbinden',
      checkAgain: 'Erneut prüfen',
      switchToMachine: 'Zu diesem Gateway wechseln',
      machineSettings: 'Gateways',
      restartTitle: 'Gateway neu starten?',
      restartBody:
        'Laufende Antworten auf diesem Gateway werden abgebrochen. Es ist in wenigen Sekunden zurück und verbindet sich selbst neu.'
    },
    approvalMode: {
      perProfile: 'Pro Profil',
      perProfileDescription: 'Genehmigungsmodi werden pro Profil festgelegt. Öffne einen Bot oder ein Profil, um den Modus zu ändern.',
      title: 'Genehmigungsmodus',
      ariaLabel: mode => `Genehmigungsmodus: ${mode}`,
      manual: 'Manuell',
      manualDescription: 'Nachfragen bei Aktionen, die eine Genehmigung erfordern',
      smart: 'Smart',
      smartDescription: 'Aktionen automatisch beurteilen und bei Bedarf nachfragen',
      off: 'Aus',
      offDescription: 'Ohne Genehmigungs-Abfragen ausführen',
      unread: 'Unbekannt',
      unreadDescription: 'Dieser Agent ist gerade nicht verbunden, daher lässt sich sein Genehmigungsmodus noch nicht lesen.',
      managedDescription: 'Von deinem Administrator oder dem Paketmanager festgelegt, der Hermes installiert hat, und kann hier nicht geändert werden.',
      notSaved: 'Der neue Modus konnte nicht in den Einstellungen dieses Agenten gespeichert werden.',
      yoloDescription:
        'YOLO ist für diesen Chat an, er läuft also ohne Genehmigungsabfragen. Gib /yolo im Chat ein, um es auszuschalten. Der Modus unten gilt für die anderen Chats dieses Agenten.',
      unchangedTitle: 'Genehmigungsmodus unverändert',
      unchangedMessage: mode => `Der Genehmigungsmodus bleibt ${mode}; die angeforderte Änderung wurde nicht übernommen.`,
      updateFailed: mode => `Der Genehmigungsmodus bleibt ${mode}`
    },
    statusbar: {
      unknown: 'unbekannt',
      restart: 'Neustart',
      update: 'Update',
      updateInProgress: 'Update läuft',
      commitsBehind: (count, branch) => `${count} commit${count === 1 ? '' : 's'} hinter ${branch}`,
      desktopVersion: version => `Hermes Desktop v${version}`,
      backendVersion: version => `Backend v${version}`,
      clientLabel: version => `Client v${version}`,
      connectionSsh: host => `SSH: ${host}`,
      connectionRemote: host => `Remote: ${host}`,
      connectionCloud: host => `Cloud: ${host}`,
      connectionCloudTooltip: host => `Hermes Cloud · ${host}`,
      connectionSshTooltip: host => `SSH · ${host}`,
      connectionRemoteTooltip: host => `Remote · ${host}`,
      backendLabel: version => `Backend v${version}`,
      commit: sha => `Commit ${sha}`,
      branch: branch => `Branch ${branch}`,
      closeCommandCenter: 'Command Center schließen',
      openCommandCenter: 'Command Center öffnen',
      showTerminal: 'Terminal anzeigen',
      promptCache: dePromptCache,
      hideTerminal: 'Terminal ausblenden',
      gateway: 'Gateway',
      gatewayReady: 'bereit',
      gatewayNeedsSetup: 'braucht Einrichtung',
      gatewayUnavailable: 'Inference nicht verfügbar',
      gatewayChecking: 'wird geprüft',
      gatewayConnecting: 'wird verbunden',
      gatewayOffline: 'offline',
      gatewayRestarting: 'wird neu gestartet…',
      gatewayTitle: 'Gateway',
      customizeTitle: 'In der Statusleiste anzeigen',
      hideStatusbar: 'Statusleiste ausblenden',
      resetStatusbar: 'Auf Standard zurücksetzen',
      toggleApprovalMode: 'Genehmigungen',
      toggleBackendVersion: 'Backend-Version',
      toggleCacheHitRate: 'Cache-Trefferquote',
      toggleCommandCenter: 'Command Center',
      toggleContextUsage: 'Kontext-Anzeige',
      toggleRunningTimer: 'Runden-Timer',
      toggleSessionTimer: 'Session-Timer',
      toggleTerminal: 'Terminal',
      toggleTokensPerSecond: 'Tokens pro Sekunde',
      toggleVersion: 'Version & Updates',
      toggleFreeTier: 'Gratis-Tarif',
      toggleWorkspace: 'Workspace',
      moreProjects: 'Weitere Projekte',
      cacheHitRateTitle:
        'Prompt-Cache-Trefferquote dieser Session — gecachte Tokens kosten weniger, also ist höher günstiger',
      tokensPerSecondTitle: 'Ausgabe-Tokens pro Sekunde, gemittelt über die letzten 10 Modell-Aufrufe',
      agents: 'Agents',
      closeAgents: 'Agents schließen',
      openAgents: 'Agents öffnen',
      subagents: count => `${count} Subagent${count === 1 ? '' : 'en'}`,
      failed: count => `${count} fehlgeschlagen`,
      running: count => `${count} laufen`,
      cron: 'Cron',
      openCron: 'Cron-Jobs öffnen',
      webhooks: 'Webhooks',
      openWebhooks: 'Webhooks öffnen',
      starmap: 'Memory-Graph',
      openStarmap: 'Memory-Graph öffnen',
      turnRunning: 'Läuft',
      contextUsage: 'Kontext-Verbrauch',
      systemResources: {
        title: 'Systemressourcen',
        loading: 'Ressourcen…',
        gpuUtilization: 'GPU-Auslastung',
        gpuMemory: 'GPU-Speicher',
        ram: 'RAM',
        unifiedNote: 'Unified Memory — die GPU und das System teilen sich diesen Speicherpool.',
        toggle: 'Systemressourcen'
      },
      contextUsagePanel: {
        allowance: {
          failed: when => `Verbrauch konnte nicht aktualisiert werden (nächster Versuch ${when})`,
          freshChat: 'Alle Chats dieses Tarifs teilen es. Ein neuer Chat schafft Kontextplatz, aber kein Kontingent.',
          lastRead: ago => `Zuletzt gelesen ${ago}, nicht live.`,
          resetsIn: when => `setzt in ${when} zurück`,
          throttled: when => `Verbrauchsabfragen sind gedrosselt (nächster Versuch ${when})`,
          title: 'Tarif-Kontingent',
          unavailable: 'Verbrauch gerade nicht abrufbar',
          used: percent => `${percent} verbraucht`
        },
        categories: {
          conversation: 'Konversation',
          mcp: 'MCP',
          memory: 'Memory',
          rules: 'Regeln',
          skills: 'Skills',
          subagent_definitions: 'Subagent-Definitionen',
          system_prompt: 'System-Prompt',
          tool_definitions: 'Tool-Definitionen'
        },
        compact: {
          action: 'Unterhaltung verdichten',
          busyHint: 'Beende oder stoppe zuerst die laufende Antwort',
          confirm: 'Verdichten',
          hint: 'Älteren Kontext zusammenfassen, um Platz zu schaffen. Dieses Gespräch wird fortgesetzt.',
          question: 'Diese Unterhaltung zu einer Zusammenfassung verdichten?',
          questionNamed: title => `„${title}“ zu einer Zusammenfassung verdichten?`,
          working: 'Verdichte …'
        },
        empty: 'Noch keine Kontext-Daten',
        loading: 'Aufschlüsselung wird geladen…',
        percentFull: percent => `${percent}% voll`,
        title: 'Kontext-Verbrauch',
        tokenSummary: (used, max) => `${used} / ${max} Tokens`
      },
      focusedSince: 'Fokussiert seit',
      focusedSinceTitle: 'Zeit seit dem Fokussieren dieses Chats — nicht die Laufzeit eines Turns',
      yoloOn: 'YOLO an — gefährliche Befehle werden automatisch genehmigt. Shift+Klick schaltet global um.',
      yoloOff: 'YOLO aus. Shift+Klick schaltet global um.',
      modelNone: 'keines',
      noModel: 'kein Modell',
      switchModel: 'Modell wechseln',
      openModelPicker: 'Modell-Auswahl öffnen',
      modelPinned:
        'Von Ihnen angeheftet; neue Chats verwenden dieses Modell statt der Voreinstellung aus den Einstellungen',
      modelTitle: (provider, model) => `Modell · ${provider}: ${model}`,
      providerModelTitle: (provider, model) => `${provider} · ${model}`
    }
  },
  rightSidebar: {
    terminalDropUnquotable: (shell, paths) => `Diese Namen lassen sich in ${shell} nicht sicher eintippen: ${paths}`,
    aria: 'Rechte Sidebar',
    panelsAria: 'Panels der rechten Sidebar',
    files: 'Dateisystem',
    terminal: 'Terminal',
    noFolderSelected: 'Kein Ordner ausgewählt',
    changeCwdTitle: 'Arbeitsverzeichnis ändern',
    remotePickerTitle: 'Remote-Ordner wählen',
    remotePickerDescription: 'Ordner auf dem verbundenen Backend durchsuchen.',
    remotePickerSelect: 'Ordner auswählen',
    remotePickerNewFolder: 'Neuer Ordner',
    remotePickerFolderName: 'Ordnername',
    remotePickerCreateFolder: 'Ordner erstellen',
    remotePickerInvalidFolderName: 'Gib einen einzelnen Ordnernamen ohne Schrägstriche ein.',
    remotePickerCreateFolderFailed: error => `Der Ordner konnte nicht erstellt werden (${error}).`,
    folderTip: cwd => cwd,
    openFolder: 'Ordner öffnen',
    refreshTree: 'Baum aktualisieren',
    collapseAll: 'Alle Ordner einklappen',
    showIgnored: 'Von Git ignorierte Dateien anzeigen',
    hideIgnored: 'Von Git ignorierte Dateien ausblenden',
    previewUnavailable: 'Vorschau nicht verfügbar',
    couldNotPreview: path => `Konnte ${path} nicht vorab anzeigen`,
    noProjectTitle: 'Kein Projekt',
    noProjectBody: 'Öffnen Sie ein Projekt, um seine Dateien zu durchsuchen und Änderungen zu prüfen.',
    noProjectOpen: 'Kein Projekt geöffnet',
    noDiffs: 'Keine Diffs',
    unreadableTitle: 'Nicht lesbar',
    unreadableBody: error => `Dieser Ordner konnte nicht gelesen werden (${error}).`,
    emptyTitle: 'Leer',
    emptyBody: 'Dieser Ordner ist leer.',
    treeErrorTitle: 'Baumfehler',
    treeErrorBody: 'Beim Anzeigen dieses Ordners ist ein Fehler im Dateibaum aufgetreten.',
    tryAgain: 'Erneut versuchen',
    loadingTree: 'Dateibaum wird geladen',
    loadingFiles: 'Dateien werden geladen',
    terminalHide: 'Terminal ausblenden',
    terminalsAria: 'Terminals',
    terminalNew: 'Neues Terminal',
    terminalCloseOthers: 'Andere schließen',
    terminalCloseAll: 'Alle schließen',
    terminalNewOn: 'Neues Terminal auf…',
    terminalGatewayRemoved: 'Entfernter Gateway',
    terminalGatewayRemovedBody:
      'Der Gateway, auf dem dieses Terminal lief, wurde entfernt; es kann nicht wieder geöffnet werden. Schließe diesen Tab.',
    terminalGatewayNoShellBody:
      'Dieser Gateway bietet keinen Shell-Zugang; dieses Terminal kann nicht wieder geöffnet werden. Schließe diesen Tab.',
    terminalGatewayTooOldBody: 'Das Hermes auf diesem Gateway ist zu alt für Remote-Terminals. Aktualisiere Hermes dort und öffne dann ein neues Terminal.',
    terminalGatewayUnsupportedSurfaceBody:
      'Hermes läuft dort als Dashboard ohne Terminals. Führe auf dem Computer `hermes gateway migrate --backends --apply` aus und öffne dann ein neues Terminal.',
    terminalGatewayNoTerminalBody:
      'Diese Adresse hat kein Terminal geöffnet und keinen Grund genannt: Vielleicht bietet sie keine an, oder Hermes ist dort zu alt. Prüfe die Adresse und aktualisiere Hermes dort.',
    terminalGatewayUnresolvedBody: 'Desktop konnte seine gespeicherten Gateways nicht laden, daher kann dieses Terminal noch nicht öffnen. Es öffnet sich, sobald sie geladen sind.',
    terminalPasteRefused:
      'Dein Browser hat das Einfügen blockiert. Drücke Umschalt+Einfg oder erlaube das Einfügen in den Browsereinstellungen und versuche es erneut.',
    terminalDisconnectedBody:
      'Terminal getrennt. Drücke Enter, um eine neue Shell zu starten; der Verlauf bleibt erhalten.',
    terminalExitedBody: (code: null | number, signal: null | string) =>
      `Shell beendet (${code ? `Exit-Code ${code}` : `Signal ${signal}`}). Drücke Enter, um eine neue Shell zu starten; der Verlauf bleibt erhalten.`,
    addToChat: 'Zum Chat hinzufügen'
  },
  preview: {
    tab: 'Vorschau',
    pin: 'An Arbeitsbereich anheften',
    unpin: 'Vom Arbeitsbereich lösen',
    closePane: 'Vorschau-Fenster schließen',
    loading: 'Vorschau wird geladen',
    unavailable: 'Vorschau nicht verfügbar',
    opening: 'Wird geöffnet…',
    hide: 'Ausblenden',
    openPreview: 'Vorschau öffnen',
    openInBrowser: 'Im Browser öffnen',
    openInExternal: 'In externem Programm öffnen',
    popIn: 'Eindocken',
    popOut: 'Abdocken',
    linkHint: '⌘/Strg-Klick für das Vorschau-Fenster',
    sourceLineTitle: 'Zum Auswählen klicken · zum Erweitern Umschalt-Klick · zum Composer ziehen',
    source: 'QUELLE',
    renderedPreview: 'VORSCHAU',
    diff: 'DIFF',
    unknownSize: 'unbekannte Größe',
    binaryTitle: 'Das sieht wie eine Binärdatei aus',
    binaryBody: label => `Die Vorschau von ${label} könnte unlesbaren Text zeigen.`,
    largeTitle: 'Diese Datei ist groß',
    largeBody: (label, size) => `${label} ist ${size}. Große Dateien brauchen beim Laden eventuell einen Moment.`,
    previewAnyway: 'Trotzdem anzeigen',
    truncated: 'Vorschau am Größenlimit gekürzt.',
    notUtf8: 'Diese Datei ist nicht UTF-8-kodiert: Einige Zeichen lassen sich nicht anzeigen, daher ist sie hier schreibgeschützt.',
    noInlineTitle: 'Keine Inline-Vorschau',
    noInlineBody: mimeType => `${mimeType || 'Dieser Dateityp'} kann trotzdem als Kontext angehängt werden.`,
    edit: 'Bearbeiten',
    editing: 'Wird bearbeitet',
    unsavedChanges: 'Nicht gespeicherte Änderungen',
    saveFailed: message => `Speichern fehlgeschlagen: ${message}`,
    saveScopeChanged:
      'Wechsle zur ursprünglichen Verbindung und zum ursprünglichen Profil zurück, um diesen Entwurf zu speichern.',
    diskChangedTitle: 'Datei auf der Festplatte geändert',
    diskChangedBody:
      'Diese Datei wurde geändert, seit Sie sie geöffnet haben. Mit Ihrer Version überschreiben oder Ihre Änderungen verwerfen und neu laden?',
    diskChangedKeepBoth:
      'Hermes oder ein anderes Programm hat diese Datei geändert, während Sie sie bearbeitet haben. Die Änderungen liegen an verschiedenen Stellen, daher können beide behalten werden.',
    keepBoth: 'Beide behalten',
    overwrite: 'Überschreiben',
    discardReload: 'Verwerfen & neu laden',
    console: {
      deselect: 'Eintrag abwählen',
      select: 'Eintrag auswählen',
      copyFailed: 'Konsolenausgabe konnte nicht kopiert werden',
      copyEntry: 'Diesen Eintrag kopieren',
      sendEntry: 'Diesen Eintrag an den Chat senden',
      messages: count => `${count} Konsolenmeldungen`,
      resize: 'Vorschau-Konsole in der Größe ändern',
      title: 'Vorschau-Konsole',
      selected: count => `${count} ausgewählt`,
      sendToChat: 'An Chat senden',
      copySelected: 'Ausgewähltes in die Zwischenablage kopieren',
      copyAll: 'Alles in die Zwischenablage kopieren',
      copy: 'Kopieren',
      clear: 'Leeren',
      empty: 'Noch keine Konsolenmeldungen vorhanden.',
      promptHeader: 'Vorschau-Konsole:',
      sentTitle: 'An Chat gesendet',
      sentMessage: count => `Einträge aus dem Log (${count}) wurden zum Composer hinzugefügt`
    },
    web: dePreviewWeb,
    reportExport: deReportExport,
    versionHistory: deVersionHistory
  },
  interfaceMode: {
    title: 'Oberflächenmodus',
    hint: 'Ändert, was angezeigt wird, nicht was Hermes kann.',
    sessionNote:
      'Vom einfachen Modus festgelegt. Eine Änderung hier gilt für diese Session; wechseln Sie zu „Erweitert“, um sie dauerhaft zu übernehmen.',
    simple: {
      label: 'Einfach',
      description: 'Zum Chatten mit Hermes. Seitenleiste und Chat; keine Terminal-, Datei- oder Diff-Bereiche.'
    },
    advanced: {
      label: 'Erweitert',
      description: 'Für Entwickler. Terminal, Dateien, Diffs, Statusleiste und Layouts – so, wie Sie sie einrichten.'
    },
    actions: {
      switchToAdvanced: 'Zum erweiterten Modus wechseln',
      switchToSimple: 'Zum einfachen Modus wechseln',
      currentlySimple: 'Derzeit einfach',
      currentlyAdvanced: 'Derzeit erweitert'
    }
  },
  zones: {
    showTabStrip: 'Tabs anzeigen',
    hideTabStrip: 'Tabs ausblenden',
    showStripTab: title => `${title} anzeigen`,
    hideStripTab: title => `${title} ausblenden`,
    zoneMenuLabel: title => `Zonenoptionen für ${title}`,
    lastTabKeptTitle: 'Letzter Tab bleibt',
    resizePanes: 'Bereiche anpassen',
    closePane: 'Bereich schließen und Tabs behalten',
    lastTabKeptBody:
      'Diese Zone braucht mindestens einen sichtbaren Tab. Zeigen Sie zuerst einen anderen Tab an oder klappen Sie die ganze Seitenleiste ein.',
    toggleStripTab: title => `${title}-Tab umschalten`,
    minimize: 'Minimieren',
    restore: 'Wiederherstellen',
    closeRunningTitle: 'Laufenden Tab schließen?',
    closeRunningBody:
      'Dieser Chat arbeitet noch (oder wartet auf Ihre Eingabe). Das Schließen des Tabs blendet ihn nur aus – die Session behält ihren Fortschritt und kann über die Seitenleiste wieder geöffnet werden.',
    closeRunningConfirm: 'Tab schließen',
    reload: 'Neu laden',
    closeOthers: 'Andere schließen',
    closeToRight: 'Nach rechts schließen',
    closeAll: 'Alle schließen',
    newSessionTab: 'Neuer Session-Tab',
    newTab: 'Neuer Tab',
    pluginDisabled: pluginId => `Plugin "${pluginId}" deaktiviert`,
    pluginDisabledBody: 'Aktivieren Sie es wieder unter Einstellungen → Plugins, um das Panel zurückzuholen.',
    missingPane: paneId => `fehlendes Panel: ${paneId}`,
    editTitle: 'Layouts',
    editHint: 'Wählen Sie ein Layout oder ziehen Sie Panels zwischen den Zonen.',
    reset: 'Zurücksetzen',
    templates: 'Vorlagen',
    custom: 'Benutzerdefiniert',
    newGridLayout: 'Neues Grid-Layout',
    saveCurrentAs: 'Aktuelle Anordnung als Vorlage speichern',
    nameLayoutPlaceholder: 'Dieses Layout benennen…',
    deletePreset: name => `${name} löschen`,
    zoneEditorTitle: 'Zonen-Editor',
    editorHintPre: 'Klicken zum Teilen · ',
    editorHintPost: ' dreht die Linie · über Zonen ziehen zum Zusammenführen · gemeinsame Kanten ziehen zum Skalieren',
    templateColumns: 'Spalten',
    templateRows: 'Zeilen',
    templateGrid: 'Raster',
    templatePriority: 'Priorität',
    zoneTag: index => `Zone ${index}`,
    mergeZones: count => `${count} Zonen zusammenführen`,
    customZoneName: count => `Benutzerdefinierte ${count}-Zone`,
    layoutNamePlaceholder: fallback => `Layout-Name (${fallback})`,
    saveApply: 'Speichern & anwenden',
    notExpressible: 'diese Anordnung greift ineinander (Windrad) — noch nicht als verschachtelte Splits ausdrückbar',
    zoneCount: count => `${count} Zonen`,
    tabCount: count => `${count} Tabs`,
    tabActions: title => `Aktionen für ${title}`
  },
  contextMenu: {
    link: {
      openInApp: 'Im In-App-Browser öffnen',
      openExternal: 'Im externen Browser öffnen',
      copyUrl: 'URL kopieren',
      copyResolvedUrl: 'Aufgelöste URL kopieren'
    },
    image: {
      copyImage: 'Bild kopieren',
      copyImageAddress: 'Bildadresse kopieren',
      saveImageAs: 'Bild speichern unter…'
    },
    edit: {
      cut: 'Ausschneiden',
      paste: 'Einfügen',
      selectAll: 'Alles auswählen',
      addToDictionary: 'Zum Wörterbuch hinzufügen'
    },
    page: {
      copyPageUrl: 'Seiten-URL kopieren',
      print: 'Als PDF drucken…',
      saveAs: 'Seite speichern unter…',
      inspectElement: 'Element untersuchen'
    }
  },
  assistant: {
    thread: {
      loadingSession: 'Session wird geladen',
      showEarlier: 'Frühere Nachrichten anzeigen',
      showNewer: 'Neuere Nachrichten anzeigen',
      loadingResponse: 'Hermes lädt eine Antwort',
      loadingLocalModel: model => `${model} wird in den Speicher geladen`,
      processingPrompt: 'Verarbeite Prompt',
      waitingForModel: model => `Warte auf ${model}`,
      waitingForResponse: 'Warte auf Antwort',
      waitingForNetwork: host =>
        `Warte auf Netzwerk: ${host} ist nicht erreichbar. Hermes macht von selbst weiter, sobald es wieder da ist. Zum Beenden auf Stopp klicken.`,
      waitingSlowModel: model => `Warte auf ${model} · dauert länger als üblich`,
      waitingSlowResponse: 'Dauert länger als üblich',
      stillThinking: 'Denkt weiter nach',
      reviewingToolOutput: 'Tool-Ausgabe wird geprüft',
      continuingWithModel: model => `Weiter mit ${model}`,
      finishingUp: 'Wird abgeschlossen',
      resumeWhenBackgroundDone: count =>
        count === 1
          ? 'Wird fortgesetzt, wenn die Hintergrundaufgabe endet'
          : `Wird fortgesetzt, wenn ${count} Hintergrundaufgaben enden`,
      thinking: 'Denkt',
      thought: 'Gedanke',
      thoughtBriefly: 'Kurz nachgedacht',
      thoughtFor: duration => `${duration} nachgedacht`,
      worked: 'Gearbeitet',
      workedFor: duration => `${duration} gearbeitet`,
      turnDuration: duration => `Dieser Turn dauerte ${duration}`,
      reviewGroup: count => `${count} Selbstverbesserungs-Überprüfungen`,
      today: time => `Heute, ${time}`,
      yesterday: time => `Gestern, ${time}`,
      copy: 'Kopieren',
      refresh: 'Aktualisieren',
      moreActions: 'Weitere Aktionen',
      branchNewChat: 'In neuem Chat abzweigen',
      react: 'Reagieren',
      reply: 'Antworten',
      replyingTo: author => `Antwort an ${author}`,
      replyTargetUser: 'Du',
      replyTargetAgent: 'Hermes',
      cancelReply: 'Antwort abbrechen',
      dismissError: 'Fehler schließen',
      responseContinuing: 'Wird fortgesetzt…',
      responseStopped: 'Antwort gestoppt',
      ...deErrorCard,
      errorCodes: {
        ...deErrorCodes,
        auth: {
          title: provider => `${provider} hat Ihren API-Key abgelehnt`,
          body: () =>
            'Der gespeicherte Key ist ungültig oder wurde widerrufen. Aktualisieren Sie ihn und senden Sie Ihre Nachricht erneut.'
        },
        auth_permanent: {
          title: provider => `${provider} hat Ihren API-Key abgelehnt`,
          body: () =>
            'Der gespeicherte Key ist ungültig oder wurde widerrufen. Aktualisieren Sie ihn und senden Sie Ihre Nachricht erneut.'
        },
        billing: {
          title: provider => `Kein Guthaben bei ${provider}`,
          body: provider => `Laden Sie Guthaben auf, um kostenpflichtige Modelle bei ${provider} weiter zu nutzen.`
        },
        rate_limit: {
          title: provider => `${provider} ist gerade ausgelastet`,
          body: provider =>
            `Sie haben das Anfragelimit von ${provider} erreicht. Warten Sie einen Moment und versuchen Sie es erneut.`
        },
        upstream_rate_limit: {
          title: (_provider, model) => `${model || 'Dieses Modell'} ist gerade ausgelastet`,
          body: (provider, model) =>
            `${model || 'Dieses Modell'} wird hinter ${provider} an der Quelle begrenzt, nicht bei Ihrem Konto. Versuchen Sie es gleich erneut.`
        },
        overloaded: {
          title: provider => `${provider} ist gerade ausgelastet`,
          body: provider =>
            `${provider} ist überlastet und konnte diese Anfrage nicht annehmen. Versuchen Sie es gleich erneut.`
        },
        server_error: {
          title: provider => `${provider} hat Probleme`,
          body: provider => `${provider} hat einen Serverfehler zurückgegeben. Versuchen Sie es gleich erneut.`
        },
        timeout: {
          title: provider => `${provider} nicht erreichbar`,
          body: provider =>
            `Hermes konnte ${provider} nicht erreichen. Prüfen Sie Ihre Verbindung und versuchen Sie es erneut.`
        },
        no_reply: {
          title: 'Die Antwort ist nicht angekommen',
          body: 'Hermes hat diesen Durchlauf beendet, aber keine Antwort hat dieses Fenster erreicht. Versuchen Sie es erneut, um sie noch einmal zu senden.'
        },
        stream_drop: {
          title: 'Die Antwort wurde abgebrochen',
          body: 'Die Verbindung ist abgebrochen, bevor die Antwort fertig war. Versuchen Sie es erneut, um sie noch einmal zu senden.'
        },
        upstream_blocked: {
          title: provider => `${provider} hat diese Anfrage blockiert`,
          body: provider =>
            `Eine Firewall vor ${provider} hat sie abgewiesen, bevor sie das Modell erreicht hat. Wechseln Sie den Anbieter oder legen Sie dafür einen eigenen User-Agent fest.`
        },
        ssl_cert_verification: {
          title: provider => `Verbindung zu ${provider} nicht verifizierbar`,
          body: provider =>
            `Ein Proxy oder ein veralteter Zertifikatsspeicher hat die sichere Verbindung zu ${provider} blockiert. Die Einrichtungsanleitung zeigt, wie Sie das beheben.`
        },
        context_overflow: {
          title: 'Dieser Chat ist zu lang',
          body: (_provider, model) =>
            `Das Gespräch passt nicht mehr in das Kontextfenster ${model ? `von ${model}` : 'des Modells'}. Komprimieren Sie es, um weiterzumachen.`
        },
        payload_too_large: {
          title: 'Diese Nachricht ist zu groß',
          body: provider =>
            `Die Anfrage überschreitet samt Anhängen das Größenlimit von ${provider}. Komprimieren Sie das Gespräch oder entfernen Sie Anhänge.`
        },
        model_not_found: {
          title: (_provider, model) => `${model || 'Dieses Modell'} ist nicht verfügbar`,
          body: (provider, model) =>
            `${provider} bietet ${model || 'dieses Modell'} für Ihr Konto nicht an. Wählen Sie ein anderes Modell.`
        },
        provider_policy_blocked: {
          title: (provider, model) => `${provider}-Einstellungen sperren ${model || 'dieses Modell'}`,
          body: provider =>
            `Ihre Datenschutzeinstellungen bei ${provider} schließen alle Endpunkte für dieses Modell aus. Ändern Sie sie bei ${provider} oder wählen Sie ein anderes Modell.`
        },
        content_policy_blocked: {
          title: provider => `${provider} hat diese Nachricht abgelehnt`,
          body: provider =>
            `Der Sicherheitsfilter von ${provider} hat sie abgewiesen. Bearbeiten Sie die Nachricht und senden Sie sie erneut.`
        },
        format_error: {
          title: provider => `${provider} hat diese Anfrage abgelehnt`,
          body: provider =>
            `${provider} konnte den Aufbau dieses Gesprächs nicht annehmen. Wechseln Sie den Anbieter oder starten Sie einen neuen Chat, falls es weiter passiert.`
        },
        truncated: {
          title: 'Die Antwort wurde abgeschnitten',
          body: (_provider, model) =>
            `${model || 'Das Modell'} hat seine Antwort vor dem Ende abgebrochen. Wählen Sie „Fortsetzen“, um dort weiterzumachen, wo es aufgehört hat.`
        },
        invalid_response: {
          title: 'Antwort nicht lesbar',
          body: provider =>
            `${provider} hat eine leere oder fehlerhafte Antwort geschickt. Versuchen Sie es gleich erneut.`
        },
        empty_response: {
          title: 'Keine Antwort erhalten',
          body: provider => `${provider} hat auf diese Nachricht nichts zurückgegeben. Versuchen Sie es gleich erneut.`
        },
        loop_error: {
          title: 'Schritt konnte nicht abgeschlossen werden',
          body: 'Beim Verarbeiten der Antwort ist etwas schiefgelaufen. Versuchen Sie es erneut; wenn es wieder passiert, senden Sie Diagnosedaten aus den Details.'
        },
        agent_init_failed: {
          title: 'Chat konnte nicht starten',
          body: provider =>
            `Hermes konnte für diesen Chat keine Verbindung zu ${provider} herstellen. Versuchen Sie es erneut; wenn es weiter fehlschlägt, prüfen Sie den Anbieter in den Einstellungen.`
        },
        SESSION_NOT_OWNED: {
          title: 'Chat ist woanders geöffnet',
          body: 'Dieser Chat ist in einem anderen Hermes-Fenster oder Terminal geöffnet. Starten Sie hier einen neuen Chat oder schließen Sie ihn zuerst dort.'
        },
        disk_full: {
          title: 'Ihre Festplatte ist voll',
          body: 'Hermes konnte dieses Gespräch nicht speichern. Geben Sie Speicherplatz frei und versuchen Sie es erneut.'
        },
        free_tier_disabled: {
          title: 'Anmelden, um weiterzuchatten',
          body: 'Melden Sie sich mit einem Nous-Konto an, um weiterzuschreiben – es ist kostenlos.'
        },
        free_tier_rate_limited: {
          title: 'Kostenloses Kontingent aufgebraucht',
          body: 'Melden Sie sich bei Nous Portal an oder registrieren Sie sich, um weiterzumachen, oder verbinden Sie einen anderen Anbieter.'
        },
        free_tier_at_capacity: {
          title: 'Kostenloser Zugang ist ausgelastet',
          body: 'Melden Sie sich an, um die Warteschlange zu überspringen – es ist kostenlos –, oder versuchen Sie es später erneut.'
        },
        free_tier_model_not_free: {
          title: 'Dieses Modell erfordert Anmeldung',
          body: 'Hermes verwendet vorerst das kostenlose Modell. Melden Sie sich mit einem Nous-Konto an, um mehr Modelle zu nutzen – es ist kostenlos.'
        },
        free_tier_route: {
          title: 'Kostenloses Modell nicht erreichbar',
          body: 'Melden Sie sich mit einem Nous-Konto an – es ist kostenlos – oder prüfen Sie die Einstellung NOUS_INFERENCE_BASE_URL.'
        },
        free_tier_outage: {
          title: 'Kostenloses Modell hat Probleme',
          body: 'Versuchen Sie in einer Minute, Ihre Nachricht erneut zu senden.'
        },
        free_tier_refused: {
          title: 'Anmelden, um weiterzuchatten',
          body: 'Eine Anmeldung mit einem Nous-Konto ist kostenlos.'
        },
        usage_window: {
          title: 'Enthaltene Nutzung aufgebraucht',
          body: 'Die enthaltene Nutzung Ihres Plans ist bis zum Zurücksetzen aufgebraucht. Laden Sie in /billing topup Credits auf, um weiterzumachen.'
        }
      },
      errorAuthKinds: {
        api_key: {
          title: provider => `${provider} hat Ihren API-Key abgelehnt`,
          body: () =>
            'Der gespeicherte Key ist ungültig oder wurde widerrufen. Aktualisieren Sie ihn und senden Sie Ihre Nachricht erneut.'
        },
        oauth: {
          title: provider => `Erneut bei ${provider} anmelden`
        }
      },
      errorDetails: 'Fehlerdetails anzeigen',
      errorHideDetails: 'Fehlerdetails ausblenden',
      errorDetailsCopy: 'Details kopieren',
      errorCopyRaw: 'Fehler kopieren',
      errorContinue: 'Fortsetzen',
      errorOpenProviderSettings: provider => `${provider}-Einstellungen öffnen`,
      errorOpenSetupGuide: 'Einrichtungsanleitung öffnen',
      errorSetupGuideLink: 'Einrichtungsanleitung',
      errorOpenModelSettings: 'Modelleinstellungen öffnen',
      errorStartNewChatLink: 'Neuen Chat starten',
      errorChooseModelLink: 'Anderes Modell wählen',
      errorRetryAtResetShort: time => `Um ${time} erneut versuchen`,
      errorRateLimitResetBody: (provider, time) =>
        `Sie haben das Anfragelimit von ${provider} erreicht. Es wird um ${time} zurückgesetzt.`,
      errorRateLimitQuotaTitle: provider => `${provider}-Nutzungslimit erreicht`,
      errorRateLimitQuotaResetBody: provider =>
        `Ihr ${provider}-Nutzungslimit wurde zurückgesetzt. Versuchen Sie es erneut, um die Nachricht zu senden.`,
      errorResolvedNote: title => `${title} · Behoben, eine spätere Antwort kam durch.`,
      errorGenericProvider: 'Der KI-Dienst',
      errorToastTitle: 'Hermes konnte die Antwort nicht fertigstellen',
      errorRetry: 'Erneut versuchen',
      errorSwitchToModel: (model, note) => (note ? `Zu ${model} wechseln (${note})` : `Zu ${model} wechseln`),
      errorSwitchModelFailed: 'Modell konnte nicht gewechselt werden',
      errorUseCredits: 'Mit Guthaben weitermachen aktivieren',
      errorUseCreditsFailed: 'Mit Guthaben weitermachen konnte nicht aktiviert werden',
      errorAddCredits: 'Guthaben aufladen',
      errorOpenBillingSettings: 'Abrechnungseinstellungen öffnen',
      errorRetryScheduled: (time: string, wait: string) => `Neuer Versuch um ${time} – in ${wait}`,
      errorRetryScheduledCancel: 'Abbrechen',
      errorStartNewSession: 'Neue Session starten',
      errorSwitchProvider: 'Anbieter wechseln',
      errorProviderMissing: {
        title: 'Noch kein KI-Anbieter verbunden',
        body: 'Verbinden Sie einen Anbieter und senden Sie Ihre Nachricht dann erneut.',
        action: 'Anbieter verbinden'
      },
      errorConnectProvider: 'Anderen Anbieter verwenden',
      errorChooseModel: 'Modell wählen',
      errorCompressConversation: 'Gespräch komprimieren',
      errorCompressFailed: 'Das Gespräch konnte nicht komprimiert werden',
      errorOpenHermesFolder: 'Hermes-Ordner öffnen',
      errorOpenHermesFolderFailed: 'Der Hermes-Ordner konnte nicht geöffnet werden',
      errorUpdateApiKey: 'API-Key aktualisieren',
      errorSignInAgain: provider => `Erneut bei ${provider} anmelden`,
      errorSignInFreeTier: 'Bei Nous Portal anmelden oder registrieren',
      errorOauthExpired: provider =>
        `Ihre Anmeldung bei ${provider} ist abgelaufen oder wurde widerrufen. Melden Sie sich erneut an, um weiterzuchatten.`,
      errorOpenLogs: 'Logs öffnen',
      errorOpenLogsFailed: 'Der Logs-Ordner konnte nicht geöffnet werden',
      errorOpenDesktopLogs: 'Desktop-Logs öffnen',
      errorSendDiagnostics: 'Diagnose senden',
      filesChanged: count => (count === 1 ? '1 Datei geändert' : `${count} Dateien geändert`),
      reviewChanges: 'Prüfen',
      readAloudFailed: 'Vorlesen fehlgeschlagen',
      saidAloud: 'Laut gesagt',
      youSaid: 'Du hast gesagt:',
      preparingAudio: 'Bereitet Audio vor...',
      stopReading: 'Vorlesen stoppen',
      readAloud: 'Vorlesen',
      copyFullResponse: 'Vollständige Antwort kopieren',
      readAloudFullResponseHint: 'Umschalt-Klick: vollständige Antwort vorlesen',
      contentRefusedNotice:
        'Diese Nachricht wurde vom Sicherheitsfilter des Modells abgelehnt – versuche eine andere Anfrage.',
      failedTurnRetry: {
        before: 'Ihre Anfrage wurde nicht verarbeitet. ',
        action: 'Senden Sie sie erneut',
        after: ', wenn ich sie noch ausführen soll.'
      },
      editMessage: 'Nachricht bearbeiten',
      expandMessage: 'Nachricht aufklappen',
      pinPrompts: 'Prompts anheften',
      unpinPrompts: 'Prompts lösen',
      scrollToBottom: 'Nach unten scrollen',
      stop: 'Stopp',
      restorePrevious: 'Vorherigen Checkpoint wiederherstellen',
      restoreCheckpoint: 'Checkpoint wiederherstellen',
      restoreFromHere: 'Checkpoint wiederherstellen — von diesem Prompt erneut ausführen',
      restoreTitle: 'Zu diesem Checkpoint wiederherstellen?',
      restoreBody: 'Alles nach diesem Prompt wird aus der Konversation entfernt, und der Prompt läuft von hier erneut.',
      restoreConfirm: 'Wiederherstellen & erneut ausführen',
      restoreNext: 'Nächsten Checkpoint wiederherstellen',
      goForward: 'Vorwärts',
      sendEdited: 'Bearbeitete Nachricht senden',
      attachingFile: 'Hängt an…'
    },
    approval: deApproval,
    clarify: deClarify,
    themePicker: deThemePicker,
    catalogInstall: {
      preparing: 'Installation wird vorbereitet…',
      install: 'Installieren',
      advanced: 'Erweitert',
      skip: 'Überspringen',
      installing: 'Wird installiert…',
      installed: 'Installiert',
      notInstalled: 'Nicht installiert',
      failed: 'Fehlgeschlagen',
      showNames: 'Namen anzeigen',
      hideNames: 'Namen ausblenden',
      skill: (name: string) => `Skill ${name}`,
      kind: {
        plugin: 'Plugin',
        skill: 'Skill'
      },
      tier: { official: 'offiziell', verified: 'verifiziert', community: 'Community' },
      targetProfile: (profile: string) => `Wird in Ihr Profil ${profile} installiert`,
      sendFailed: 'Ihre Antwort konnte nicht gesendet werden. Versuchen Sie es erneut.',
      commitLabel: 'Commit',
      subdirLabel: 'Ordner',
      securityHeading: 'Sicherheit',
      scan: {
        passed: 'Scan bestanden',
        warnings: 'Scan hat Warnungen gefunden',
        failed: 'Scan fehlgeschlagen'
      },
      requirementsLabel: 'Erfordert',
      credentialsHeading: 'Zugangsdaten'
    },
    mcpSetup: {
      signInGatewayOld: 'Hermes auf dem anderen Rechner ist zu alt, um diese Anmeldung von hier abzuschließen. Aktualisiere es und versuche es erneut.',
      signInNoAddress: 'Der Rechner, auf dem Hermes läuft, hat keine öffentliche Webadresse, daher kann die Anmeldeseite nicht zu diesem Browser zurückkehren. Setze dort webapp.public_url oder melde dich in Hermes Desktop an.',
      signInDeclined: 'Die Anmeldung wurde im Browser abgelehnt.',
      signInTimedOut: 'Die Anmeldung wurde nicht rechtzeitig abgeschlossen.',
      installTitle: 'MCP-Server hinzufügen',
      enableTitle: 'MCP-Server aktivieren',
      authorizeTitle: 'MCP-Server autorisieren',
      installAction: 'Installieren',
      enableAction: 'Aktivieren',
      authorizeAction: 'Autorisieren',
      installed: server => `${server} installiert`,
      enabled: server => `${server} aktiviert`,
      authorized: server => `${server} autorisiert`,
      failed: server => `Einrichtung für ${server} fehlgeschlagen`,
      toolCount: count => (count === 1 ? '1 Tool' : `${count} Tools`),
      launchCommand: target => `Führt aus: ${target}`,
      launchRemote: target => `Verbindet mit: ${target}`,
      updateTitle: 'MCP-Server aktualisieren',
      updated: server => `${server} aktualisiert`,
      disableTitle: 'MCP-Server deaktivieren',
      removeTitle: 'MCP-Server entfernen',
      updateAction: 'Aktualisieren',
      disableAction: 'Deaktivieren',
      removeAction: 'Entfernen',
      disabled: server => `${server} deaktiviert`,
      removed: server => `${server} entfernt`,
      launchPrevious: target => `Vorher: ${target}`,
      launchEnv: keys => `Umgebung: ${keys}`,
      launchCwd: dir => `Arbeitsverzeichnis: ${dir}`,
      envRequired: 'Füllen Sie zuerst die erforderlichen Anmeldedaten aus',
      sendFailed: 'MCP-Einrichtungsantwort konnte nicht gesendet werden',
      reloadFailed:
        'Server gespeichert, aber das Neuladen der MCP-Tools schlug fehl — sie laden in der nächsten Session',
      gatewayDisconnected: 'Hermes-Gateway ist nicht verbunden'
    },
    tool: {
      copyCode: 'Code kopieren',
      renderingImage: 'Rendert Bild',
      copyOutput: 'Ausgabe kopieren',
      copyCommand: 'Befehl kopieren',
      copyContent: 'Inhalt kopieren',
      copyUrl: 'URL kopieren',
      copyResults: 'Ergebnisse kopieren',
      copyQuery: 'Abfrage kopieren',
      copyFile: 'Datei kopieren',
      copyPath: 'Pfad kopieren',
      failedCalls: count => `${count} Tool-Aufruf${count === 1 ? '' : 'e'} fehlgeschlagen`,
      notRecordedCalls: (count: number) => `${count} weitere${count === 1 ? 'r' : ''} Tool-Aufruf${count === 1 ? '' : 'e'} nicht aufgezeichnet`,
      drafting: {
        browser: 'Browseraktion wird vorbereitet…',
        command: 'Befehl wird geschrieben…',
        delegate: 'Aufgabe wird vorbereitet…',
        edit: 'Bearbeitung wird vorbereitet…',
        lookup: 'Dateisuche wird vorbereitet…',
        other: 'Tool-Aufruf wird vorbereitet…',
        page: 'Öffnen der Seite wird vorbereitet…',
        search: 'Suche wird vorbereitet…'
      },
      skillActivity: {
        loading: 'Skill wird geladen',
        loaded: 'Skill geladen',
        loadFailed: 'Skill konnte nicht geladen werden',
        readingResource: 'Skill-Ressource wird gelesen',
        readResource: 'Skill-Ressource gelesen',
        resourceFailed: 'Skill-Ressource konnte nicht gelesen werden',
        listing: 'Skills werden aufgelistet',
        listed: 'Skills aufgelistet',
        listFailed: 'Skills konnten nicht aufgelistet werden',
        unavailable: 'Skill-Ergebnis nicht verfügbar'
      },
      outputAlt: 'Tool-Ausgabe',
      rawResponse: 'Rohantwort',
      copyActivity: 'Aktivität kopieren',
      recoveredOne: 'Nach 1 fehlgeschlagenem Schritt wiederhergestellt',
      recoveredMany: count => `Nach ${count} fehlgeschlagenen Schritten wiederhergestellt`,
      failedOne: '1 Schritt fehlgeschlagen',
      failedMany: count => `${count} Schritte fehlgeschlagen`,
      statusRunning: 'Läuft',
      delegateDone: (done, total) => `${done} von ${total} fertig`,
      delegateRunning: count => `${count} laufen`,
      delegateWaiting: count => `${count} warten`,
      delegateCancelled: count => `${count} abgebrochen`,
      statusError: 'Fehler',
      statusRecovered: 'Wiederhergestellt',
      statusDone: 'Fertig',
      resultUnavailable: 'Ergebnis nicht verfügbar',
      resultInterrupted: 'Unterbrochen',
      connectorOutcome: {
        unknown: 'Ergebnis unbekannt',
        unknownDetail: 'Es kam keine Antwort, daher ist dies in der App möglicherweise schon passiert. Falls es dort etwas ändert, prüfe es, bevor du es erneut versuchst.'
      },
      memoryWriteNoted: 'Speicher-Schreiben notiert',
      previewSummary: size => `Vorschau (${size} gesamt)`,
      previewSummaryUnknown: 'Vorschau wird angezeigt',
      showAllOutput: 'Alles anzeigen',
      loadingFullOutput: 'Wird geladen…',
      loadFullOutputFailed: 'Vollständige Ausgabe konnte nicht geladen werden',
      retryLoadFullOutput: 'Erneut versuchen',
      inputLabel: 'Eingabe',
      outputLabel: 'Ausgabe',
      noOutput: 'Keine Ausgabe.',
      copyInput: 'Eingabe kopieren',
      inputTruncated: (shown, total) =>
        `… (${shown} von ${total} Zeichen angezeigt — „Eingabe kopieren“ für vollständigen Wert)`,
      usingIntegration: service => `Verwendet ${service}`,
      usedIntegration: service => `${service} verwendet`,
      usedIntegrationsTwo: (first, second) => `${first} und ${second} verwendet`,
      usedIntegrationsMore: (first, second, extra) => `${first}, ${second} und ${extra} weitere verwendet`,
      nativeTitles: {
        delegate_task: { done: 'Aufgabe delegiert', pending: 'Delegiert eine Aufgabe' },
        desktop_project: { done: 'Arbeitsbereich aktualisiert', pending: 'Aktualisiert Arbeitsbereich' },
        kanban_attach: { done: 'Datei an Aufgabe angehängt', pending: 'Hängt Datei an Aufgabe an' },
        kanban_attach_url: { done: 'Link an Aufgabe angehängt', pending: 'Hängt Link an Aufgabe an' },
        kanban_attachments: { done: 'Aufgabenanhänge geprüft', pending: 'Prüft Aufgabenanhänge' },
        kanban_block: { done: 'Aufgabe blockiert', pending: 'Blockiert eine Aufgabe' },
        kanban_comment: { done: 'Aufgabe kommentiert', pending: 'Kommentiert eine Aufgabe' },
        kanban_complete: { done: 'Aufgabe abgeschlossen', pending: 'Schließt eine Aufgabe ab' },
        kanban_create: { done: 'Aufgabe erstellt', pending: 'Erstellt eine Aufgabe' },
        kanban_heartbeat: { done: 'Aufgabenfortschritt aktualisiert', pending: 'Aktualisiert Aufgabenfortschritt' },
        kanban_link: { done: 'Aufgaben verknüpft', pending: 'Verknüpft Aufgaben' },
        kanban_list: { done: 'Aufgaben geprüft', pending: 'Prüft Aufgaben' },
        kanban_request_changes: { done: 'Änderungen angefordert', pending: 'Fordert Änderungen an' },
        kanban_request_review: { done: 'Prüfung angefordert', pending: 'Fordert Prüfung an' },
        kanban_schedule: { done: 'Aufgabe geplant', pending: 'Plant eine Aufgabe' },
        kanban_show: { done: 'Aufgabe geöffnet', pending: 'Öffnet eine Aufgabe' },
        kanban_unblock: { done: 'Blockierung aufgehoben', pending: 'Hebt Blockierung auf' },
        manage_connections: { done: 'Verbindungen geprüft', pending: 'Prüft Verbindungen' },
        session_search: { done: 'Frühere Chats durchsucht', pending: 'Durchsucht frühere Chats' },
        skill_manage: { done: 'Skill aktualisiert', pending: 'Aktualisiert einen Skill' },
        skill_view: { done: 'Skill geladen', pending: 'Lädt einen Skill' },
        skills_list: { done: 'Skills geprüft', pending: 'Prüft Skills' },
        text_to_speech: { done: 'Sprache erzeugt', pending: 'Erzeugt Sprache' }
      },
      actions: {
        read: 'Lesen',
        reading: 'Liest',
        opened: 'Geöffnet',
        opening: 'Öffnet',
        failedToOpen: 'Öffnen fehlgeschlagen',
        searched: 'Durchsucht',
        searching: 'Durchsucht',
        ran: 'Ausgeführt',
        running: 'Läuft',
        ranCode: 'Code ausgeführt',
        runningCode: 'Skriptet',
        blocked: 'Blockiert'
      },
      prefixes: {
        browser: 'Browser',
        web: 'Web'
      },
      titleTemplates: {
        actionCommand: (action, command) => `${action} ${command}`,
        actionQuoted: (action, value) => `${action} „${value}“`,
        actionTarget: (action, target) => `${action} ${target}`,
        prefixedDone: (prefix, action) => `${prefix} ${action}`,
        runningPrefixedTool: (prefix, action) => `${prefix} ${action.toLowerCase()} wird ausgeführt`,
        runningTool: action => `${action} wird ausgeführt`
      },
      cronRow: {
        savedNotScheduled: 'Gespeichert, aber nicht eingeplant',
        running: 'Aufgabe wird geplant',
        leftOut: name => `„${name}“ ausgelassen`,
        leftOutUnnamed: 'Aufgabe ausgelassen',
        proposed: name => `„${name}“ vorgeschlagen`,
        proposedUnnamed: 'Aufgabe vorgeschlagen',
        done: {
          create: name => `„${name}“ geplant`,
          update: name => `„${name}“ aktualisiert`,
          remove: name => `„${name}“ entfernt`,
          pause: name => `„${name}“ pausiert`,
          resume: name => `„${name}“ fortgesetzt`
        },
        unnamed: {
          create: 'Aufgabe geplant',
          update: 'Aufgabe aktualisiert',
          remove: 'Aufgabe entfernt',
          pause: 'Aufgabe pausiert',
          resume: 'Aufgabe fortgesetzt'
        }
      },
      titles: {
        browser_click: {
          done: 'Seitenelement geklickt',
          pending: 'Klickt Seitenelement',
          pendingAction: 'Klickt'
        },
        browser_fill: {
          done: 'Formularfeld ausgefüllt',
          pending: 'Füllt Formularfeld',
          pendingAction: 'Füllt'
        },
        browser_navigate: {
          done: 'Seite geöffnet',
          pending: 'Öffnet Seite',
          pendingAction: 'Öffnet'
        },
        browser_snapshot: {
          done: 'Seiten-Snapshot erfasst',
          pending: 'Erfasst Seiten-Snapshot',
          pendingAction: 'Erfasst'
        },
        browser_take_screenshot: {
          done: 'Screenshot erfasst',
          pending: 'Erfasst Screenshot',
          pendingAction: 'Erfasst'
        },
        browser_type: {
          done: 'Auf Seite getippt',
          pending: 'Tippt auf Seite',
          pendingAction: 'Tippt'
        },
        clarify: {
          done: 'Frage gestellt',
          pending: 'Stellt Frage',
          pendingAction: 'Stellt'
        },
        cronjob: {
          done: 'Cron-Job',
          pending: 'Plant Cron-Job',
          pendingAction: 'Plant'
        },
        edit_file: {
          done: 'Datei bearbeitet',
          pending: 'Bearbeitet Datei',
          pendingAction: 'Bearbeitet'
        },
        execute_code: {
          done: 'Code ausgeführt',
          pending: 'Skriptet',
          pendingAction: 'Skriptet'
        },
        image_generate: {
          done: 'Bild generiert',
          failed: 'Bild konnte nicht erzeugt werden',
          pending: 'Generiert Bild',
          pendingAction: 'Generiert'
        },
        list_files: {
          done: 'Dateien aufgelistet',
          pending: 'Listet Dateien',
          pendingAction: 'Listet'
        },
        memory: {
          done: 'Im Speicher gespeichert',
          pending: 'Speichert im Speicher',
          pendingAction: 'Speichert'
        },
        patch: {
          done: 'Datei gepatcht',
          pending: 'Patcht Datei',
          pendingAction: 'PATCHT'
        },
        read_file: {
          done: 'Datei gelesen',
          pending: 'Liest Datei',
          pendingAction: 'Liest'
        },
        search_files: {
          done: 'Dateien durchsucht',
          pending: 'Durchsucht Dateien',
          pendingAction: 'Durchsucht'
        },
        session_search_recall: {
          done: 'Session-Verlauf durchsucht',
          pending: 'Durchsucht Session-Verlauf',
          pendingAction: 'Durchsucht'
        },
        terminal: {
          done: 'Befehl ausgeführt',
          pending: 'Führt Befehl aus',
          pendingAction: 'Führt aus'
        },
        todo: {
          done: 'Todos aktualisiert',
          pending: 'Aktualisiert Todos',
          pendingAction: 'Aktualisiert'
        },
        vision_analyze: {
          done: 'Bild analysiert',
          pending: 'Analysiert Bild',
          pendingAction: 'Analysiert'
        },
        web_extract: {
          done: 'Webseite gelesen',
          pending: 'Liest Webseite',
          pendingAction: 'Liest'
        },
        web_search: {
          done: 'Web durchsucht',
          pending: 'Durchsucht Web',
          pendingAction: 'Durchsucht'
        },
        write_file: {
          done: 'Datei bearbeitet',
          pending: 'Bearbeitet Datei',
          pendingAction: 'Bearbeitet'
        }
      }
    }
  },
  prompts: {
    gatewayDisconnected: 'Das Hermes-Gateway ist nicht verbunden',
    reconnect: 'Neu verbinden',
    sudoSendFailed: 'Sudo-Passwort konnte nicht gesendet werden',
    sudoRequestClosed: 'Der Befehl wartet nicht mehr auf das Passwort. Führe ihn erneut aus.',
    secretSendFailed: 'Geheimnis konnte nicht gesendet werden',
    sudoTitle: 'Administrator-Passwort',
    sudoDesc:
      'Prüfen Sie den Befehl, bevor Sie Ihr sudo-Passwort eingeben. Hermes behält es im Arbeitsspeicher und übergibt es an sudo, nicht an das Modell, für diesen Befehl und jeden weiteren sudo-Befehl in dieser Sitzung. Die Ausgabe des Befehls geht weiterhin an das Modell.',
    sudoCommandUnavailable:
      'Dieser Agent hat den Befehl nicht mitgeliefert. Brechen Sie ab, wenn Sie ihn im Gespräch nicht überprüfen können.',
    sudoInstallDesc:
      'Hermes benötigt Ihr sudo-Passwort, um die Bot-Screen-Pakete (TigerVNC + Xfce) auf dem Gateway-Host zu installieren. Es wird nur an diesen Host gesendet.',
    sudoPlaceholder: 'Sudo-Passwort',
    secretTitle: 'Geheimnis erforderlich',
    secretDesc: 'Hermes benötigt eine Zugangsdaten, um fortzufahren.',
    secretPlaceholder: 'Geheimnis-Wert',
    vaultUnlockSendFailed: 'Master-Passwort konnte nicht gesendet werden',
    vaultUnlockTitle: name => `${name} entsperren`,
    vaultUnlockDesc: name =>
      `Der Agent möchte sich mit einem in ${name} gespeicherten Login bei einer Seite anmelden. Geben Sie Ihr Master-Passwort ein, um ihn für diese Session zu entsperren – es geht direkt an ${name} auf diesem Rechner und wird nie gespeichert oder dem Agenten gezeigt.`,
    vaultUnlockPlaceholder: 'Master-Passwort',
    vaultUnlockKeepLocked: 'Gesperrt lassen',
    vaultUnlockConfirm: 'Entsperren',
    vaultSaveSendFailed: 'Login konnte nicht gespeichert werden',
    vaultSaveTitle: site => `${site}-Login speichern?`,
    vaultSaveDesc: origin =>
      `Hermes ist auf eine Anmeldeseite unter ${origin} gestoßen und hat dafür keinen Login. Geben Sie ihn einmal hier ein; er wird auf diesem Rechner verschlüsselt und in die Seite eingetragen, ohne dass das Modell das Passwort je sieht.`,
    vaultSaveIdentifierLabel: 'E-Mail oder Benutzername',
    vaultSaveIdentifierPlaceholder: 'name@example.com',
    vaultSavePasswordPlaceholder: 'Passwort',
    vaultSaveFootnote: 'Verwalten Sie gespeicherte Logins unter Einstellungen → Passwörter & Logins.',
    vaultSaveDecline: 'Nicht speichern',
    vaultSaveConfirm: 'Speichern & anmelden',
    vaultCodeSendFailed: 'Code konnte nicht gesendet werden',
    vaultCodeTitle: site => `Bestätigungscode für ${site}`,
    vaultCodeDesc: site =>
      `${site} verlangt einen Einmalcode (SMS, E-Mail oder Authenticator-App). Geben Sie ihn hier ein, Hermes trägt ihn in die Seite ein; das Modell sieht ihn nie.`,
    vaultCodeLabel: 'Code',
    vaultCodeFootnote:
      'Tipp: Speichern Sie den Authentifizierungsschlüssel zusammen mit diesem Login unter Einstellungen → Passwörter & Logins, dann gibt Hermes die Codes für Sie ein.',
    vaultCodeSkip: 'Überspringen',
    vaultCodeConfirm: 'Code eingeben'
  },
  desktop: {
    audioReadFailed: 'Aufgenommenes Audio konnte nicht gelesen werden',
    sessionOpenFailed: 'Diese Session konnte nicht geöffnet werden',
    sessionUnavailable: 'Session nicht verfügbar',
    sessionOwnerConflictTitle: 'Chat konnte nicht geöffnet werden',
    sessionOwnerConflictBody:
      'Ein anderer Chat mit derselben ID ist bereits geöffnet. Schließe ihn zuerst oder öffne diesen Chat in einem neuen Fenster.',
    createSessionFailed: 'Neue Session konnte nicht erstellt werden',
    promptFailed: 'Prompt fehlgeschlagen',
    providerCredentialRequired:
      'Fügen Sie Anmeldedaten für einen Anbieter hinzu, bevor Sie Ihre erste Nachricht senden.',
    emptySlashCommand: 'leerer Slash-Befehl',
    slashCommandIgnoredTitle: 'Anhänge nicht gesendet',
    slashCommandIgnoredBody: 'Dieser Befehl hat die Anhänge nicht gesendet. Sie bleiben im Eingabefeld.',
    desktopCommands: 'Desktop-Befehle',
    skillCommandsAvailable: count => `${count} Fähigkeitsbefehle verfügbar.`,
    warningLine: message => `Warnung: ${message}`,
    yoloArmed: 'YOLO für diesen Chat aktiviert',
    yoloOff: 'YOLO aus',
    yoloSystem: active => `YOLO ${active ? 'an' : 'aus'} für diese Session`,
    yoloTitle: 'YOLO',
    yoloToggleFailed: 'YOLO konnte nicht umgeschaltet werden',
    profileStatus: current =>
      `Profil: ${current}. Verwenden Sie /profile <name> oder die Auswahl „Neue Session“, um einen Chat in einem anderen Profil zu starten.`,
    unknownProfile: 'Unbekanntes Profil',
    noProfileNamed: (target, available) => `Kein Profil namens „${target}“. Verfügbar: ${available}`,
    newChatsProfile: name => `Neue Chats verwenden Profil ${name}.`,
    setProfileFailed: 'Profil konnte nicht gesetzt werden',
    sttDisabled: 'Sprach-zu-Text ist in den Einstellungen deaktiviert.',
    sttCheckFailed: 'Konnte nicht prüfen, ob Sprach-zu-Text für diesen Agenten aktiviert ist. Versuche es erneut.',
    stopFailed: 'Stopp fehlgeschlagen',
    stopRetry: 'Erneut versuchen',
    stopHoldNotStored: 'Gestoppt, aber die Pause der Warteschlange konnte nicht gespeichert werden: Ein Neustart von Hermes würde die wartenden Nachrichten ausführen.',
    regenerateFailed: 'Regenerieren fehlgeschlagen',
    editFailed: 'Bearbeiten fehlgeschlagen',
    editTurnUnavailable: 'Dieser Turn ist nicht mehr in der Server-Historie (er wurde möglicherweise komprimiert).',
    rewindTargetUnknown:
      'Hermes konnte diese Nachricht im gespeicherten Chat nicht finden, daher wurde nichts geändert. Versuche es gleich noch einmal.',
    resumeFailed: 'Fortsetzen fehlgeschlagen',
    readOnlyTranscriptTitle: 'Schreibgeschützt geöffnet',
    readOnlyTranscriptBody:
      'Noch kein verbundenes Backend beansprucht diesen älteren Chat, also wurde er als schreibgeschütztes Transkript geöffnet. Seine Historie ist intakt; Senden ist deaktiviert, bis ein Backend ihn beansprucht.',
    readOnlyTranscriptSendBlocked:
      'Dieser Chat ist als schreibgeschütztes Transkript geöffnet — Senden ist deaktiviert.',
    machineUnreachable: machine => (machine ? `${machine} ist nicht erreichbar` : 'Rechner nicht erreichbar'),
    chatUpdatesPaused: 'Aktualisierungen und Versand pausiert',
    chatReconnecting: 'Chat wird neu verbunden…',
    sessionReconnectFailed: 'Diese Session konnte nicht neu verbunden werden',
    resumeStrandedTitle: 'Diese Session konnte nicht geladen werden',
    resumeStrandedBody:
      'Die Verbindung zu dieser Session ist fehlgeschlagen, und automatische Wiederholungen wurden eingestellt. Prüfen Sie, ob das Gateway läuft, und versuchen Sie es erneut.',
    poolSlotTimeoutBody:
      'Alle Backend-Plätze für lokale Profile sind belegt. Erhöhen Sie „Warme Bot-Backends“ unter Einstellungen → Erweitert, oder versuchen Sie es erneut, nachdem ein inaktives Backend entfernt wurde.',
    poolSlotTimeoutOpenSettings: 'Erweiterte Einstellungen öffnen',
    resumeRetry: 'Erneut versuchen',
    nothingToBranch: 'Nichts zum Abzweigen',
    branchNeedsChat: 'Starten Sie einen Chat oder setzen Sie ihn fort, bevor Sie abzweigen.',
    sessionBusy: 'Session beschäftigt',
    branchStopCurrent: 'Stoppen Sie den laufenden Turn, bevor Sie von diesem Chat abzweigen.',
    branchNoText: 'Diese Nachricht hat keinen Text zum Abzweigen.',
    branchHistoryMissing: 'Dieser Beitrag ist nicht mehr im gespeicherten Verlauf des Chats, daher gibt es nichts zum Abzweigen.',
    branchHistoryTooLarge: 'Dieser Chat ist zu groß, um vollständig geladen zu werden, daher kann ein Beitrag aus dem früheren Verlauf nicht abgezweigt werden. Zweige stattdessen einen neueren Beitrag ab.',
    branchHistoryUnreadable: 'Der gespeicherte Verlauf des Chats konnte nicht gelesen werden, daher wurde dieser Beitrag nicht abgezweigt. Versuche es erneut.',
    branchTitle: n => `Entwurf: Branch #${n}`,
    branchFailed: 'Abzweigen fehlgeschlagen',
    deleteFailed: 'Löschen fehlgeschlagen',
    archived: 'Archiviert',
    archiveFailed: 'Archivieren fehlgeschlagen',
    restored: 'Wiederhergestellt',
    unarchiveFailed: 'Archivierung aufheben fehlgeschlagen',
    cwdChangeFailed: 'Arbeitsverzeichnis-Änderung fehlgeschlagen',
    cwdStagedTitle: 'Arbeitsverzeichnis bereitgestellt',
    cwdStagedMessage: 'Starten Sie das Desktop-Backend neu, um cwd-Änderungen auf diese aktive Session anzuwenden.',
    modelSwitchConfirmBody: 'Dieser Modellwechsel muss bestätigt werden.',
    modelSwitchConfirmLabel: 'Trotzdem wechseln',
    modelSwitchConfirmTitle: (model: string) => `Zu ${model} wechseln?`,
    modelSwitchConfirmTitleFallback: 'Modell wechseln?',
    modelSwitchFailed: 'Modellwechsel fehlgeschlagen',
    modelSwitchKeepLabel: 'Aktuelles Modell behalten',
    modelSwitchStaleNotice: 'Auswahl geändert – der Modellwechsel wurde nicht angewendet.',
    hydrationSyncing: (profile: string) => `Synchronisiert ${profile}…`,
    sessionExported: 'Session exportiert',
    sessionExportFailed: 'Session konnte nicht exportiert werden',
    imageSaved: 'Bild gespeichert',
    downloadStarted: 'Download gestartet',
    restartToUseSaveImage: 'Starten Sie Hermes Desktop neu, um „Bild speichern“ zu verwenden.',
    restartToSaveImages: 'Starten Sie Hermes Desktop neu, um Bilder zu speichern',
    imageDownloadFailed: 'Bild-Download fehlgeschlagen',
    openImage: 'Bild öffnen',
    downloadImage: 'Bild herunterladen',
    savingImage: 'Speichert Bild',
    previousImage: 'Vorheriges Bild',
    nextImage: 'Nächstes Bild',
    imagePreviewFailed: 'Bildvorschau fehlgeschlagen',
    imageAttach: 'Bild anhängen',
    imageWriteFailed: 'Bild konnte nicht auf die Festplatte geschrieben werden.',
    imageAttachFailed: 'Bild-Anhängen fehlgeschlagen',
    attachFailed: 'Anhängen fehlgeschlagen',
    pastedContent: 'Eingefügter Inhalt',
    pasteAttachFailed: 'Eingefügter Text konnte nicht angehängt werden',
    attachImages: 'Bilder anhängen',
    clipboard: 'Zwischenablage',
    noClipboardImage: 'Kein Bild in der Zwischenablage',
    clipboardFileElsewhere:
      'Die kopierte Datei ist nicht auf diesem Computer gespeichert (sie stammt vielleicht aus einer Remotedesktop-Verbindung) und kann hier deshalb nicht eingefügt werden. Füge sie zuerst in einen Ordner auf diesem Computer ein und hänge sie dann von dort an.',
    clipboardPasteFailed: 'Zwischenablage-Einfügen fehlgeschlagen',
    dropFiles: 'Dateien ablegen',
    dropFilesMore: (count: number) => `und ${count} weitere`,
    handoff: {
      pickPlatform: 'Ziel wählen',
      success: platform => `Übergeben an ${platform}. Jederzeit hier fortsetzen.`,
      systemNote: platform => `↻ Übergeben an ${platform} — jederzeit hier fortsetzen.`,
      failed: error => `Übergabe fehlgeschlagen: ${error}`,
      timedOut: 'Zeitüberschreitung beim Warten auf das Gateway. Läuft `hermes gateway`?',
      waitingForLogin: platform => `Warte, bis ${platform} angemeldet ist. Die Übergabe startet direkt danach.`,
      startMessaging: 'Messaging starten'
    }
  },
  tips: {
    close: 'Diesen Tip nicht mehr zeigen',
    items: {
      'new-session': {
        title: 'Frisch loslegen',
        text: 'Ein neuer Chat bekommt seinen eigenen Context, sein eigenes Terminal und Arbeitsverzeichnis.'
      },
      skills: {
        title: 'Einmal beibringen',
        text: 'Skills sind Ordner mit Anweisungen, die Hermes lädt, wenn die Arbeit danach verlangt.'
      },
      messaging: {
        title: 'Hermes abseits Ihres Schreibtischs',
        text: 'Verbinden Sie Telegram, Discord, Slack und mehr – derselbe Agent, dasselbe Gedächtnis.'
      },
      artifacts: {
        title: 'Alles, was Hermes gemacht hat',
        text: 'Bilder, Dateien und Links aus jeder Session, an einem Ort indexiert.'
      },
      cron: {
        title: 'Arbeit, die von selbst läuft',
        text: 'Planen Sie einen Prompt stündlich, nächtlich oder nach einem Cron-Ausdruck.'
      },
      'command-palette': {
        title: 'Eine Box für alles',
        text: 'Sessions, Einstellungen, Skills und Befehle gehorchen alle der Palette.'
      },
      profiles: {
        title: 'Profile sind getrennt',
        text: 'Jedes ist sein eigenes Hermes — eigene Schlüssel, eigenes Gedächtnis, eigene Sessions.'
      },
      'composer-mentions': {
        title: 'Anhängen und befehlen',
        text: 'Geben Sie @ ein, um eine Datei in die Konversation zu holen, oder /, um einen Befehl auszuführen.'
      },
      'local-runtime-update': {
        title: 'Ein Update für die lokale Engine ist verfügbar',
        text: 'Aktualisieren Sie die Engine, die Ihre lokalen Modelle ausführt. Laufende lokale Anfragen können unterbrochen werden.',
        action: 'Jetzt aktualisieren'
      },
      'right-pane': {
        title: 'Der Arbeitsbereich',
        text: 'Dateien, Terminal, Review und der In-App-Browser teilen sich die rechte Seite.'
      }
    }
  },
  errors: {
    genericFailure: 'Etwas ist schiefgelaufen',
    boundaryTitle: 'Etwas ist in der Oberfläche kaputtgegangen',
    boundaryDesc:
      'In dieser Ansicht ist ein unerwarteter Fehler aufgetreten. Ihre Chats und Einstellungen sind sicher.',
    boundaryDetails: 'Details',
    sendDiagnostics: 'Diagnosedaten senden',
    reloadWindow: 'Fenster neu laden',
    openLogs: 'Logs öffnen'
  },
  ui: {
    search: {
      clear: 'Suche löschen'
    },
    logs: {
      bottom: 'Zum Ende',
      search: 'Logs durchsuchen…',
      top: 'Zum Anfang'
    },
    pagination: {
      label: 'Seitennummerierung',
      previous: 'Zurück',
      previousAria: 'Zur vorherigen Seite',
      next: 'Weiter',
      nextAria: 'Zur nächsten Seite'
    },
    sidebar: {
      title: 'Seitenleiste',
      description: 'Zeigt die mobile Sidebar an.',
      toggle: open => `${open ? 'Anzeigen' : 'Ausblenden'}: Sidebar`
    }
  }
} satisfies TranslationOverrides

export const de = defineLocale(deOverrides)
