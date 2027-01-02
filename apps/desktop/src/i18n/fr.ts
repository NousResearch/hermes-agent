// health: allow FILE_LINES -- locale data: translated copy for the usage-window plan UI (allowance gauges, multiplier/Free chips, the limit card), one key per string
import { defineFieldCopy } from '@/app/settings/field-copy'

import { defineLocale, type TranslationOverrides } from './define-locale'
import { frApproval } from './fr_approval'
import { frBoot } from './fr_boot'
import { frCatalog } from './fr_catalog'
import { frClarify } from './fr_clarify'
import { frCloudSignIn } from './fr_cloud_sign_in'
import { frConnectorAccounts } from './fr_connector_accounts'
import { frConnectorCard } from './fr_connector_card'
import { frCronControl } from './fr_cron_control'
import { frDesktopHalf } from './fr_desktop_half'
import { frErrorCard } from './fr_error_card'
import { frErrorCodes } from './fr_error_codes'
import { frFirstRun } from './fr_first_run'
import { frGatewayHost } from './fr_gateway_host'
import { frInbox } from './fr_inbox'
import { frLocalModels } from './fr_local_models'
import { frMemoryLayers } from './fr_memory_layers'
import { frModelMenu } from './fr_model_menu'
import { frModelSettings } from './fr_model_settings'
import { frNotices } from './fr_notices'
import { frNotifications } from './fr_notifications'
import { frOnboarding } from './fr_onboarding'
import { frPersonalities } from './fr_personalities'
import { frPluginPreviewAccess } from './fr_plugin_preview_access'
import { frPluginUpdate } from './fr_plugin_update'
import { frPluginUpdateAll } from './fr_plugin_update_all'
import { frPreviewWeb } from './fr_preview_web'
import { frProjects } from './fr_projects'
import { frPromptCache } from './fr_prompt_cache'
import { frReportExport } from './fr_report_export'
import { frReviewContext } from './fr_review_context'
import { frSharedMetrics } from './fr_shared_metrics'
import { frThemePicker } from './fr_theme_picker'
import { frUpdateChannel } from './fr_update_channel'
import { frUpdateWait } from './fr_update_wait'
import { frVersionHistory } from './fr_version_history'
import { introFr } from './intro-fr'
import { portalComposerCopy } from './portal-composer-copy'
import { simplifiedAgentsCopy } from './simplified-agents'

export const frOverrides = {
  catalog: {
    ...frCatalog,
    searchCategories: 'Rechercher des catégories',
    noCategoryMatches: (query: string) => `Aucune catégorie ne correspond à « ${query} ».`,
    clearSearch: 'Effacer la recherche',
    showAllCategories: (count: number) => `Afficher les ${count}`,
    relevance: 'Pertinence'
  },
  githubPrLink: {
    stateMerged: 'Fusionnée',
    stateOpen: 'Ouverte',
    stateDraft: 'Brouillon',
    stateClosed: 'Fermée',
    branch: 'Branche',
    privateRepo: 'Dépôt privé'
  },
  linearIssueLink: {
    stateTriage: 'Triage',
    stateBacklog: 'Backlog',
    stateUnstarted: 'À faire',
    stateStarted: 'En cours',
    stateCompleted: 'Terminé',
    stateCanceled: 'Annulé',
    priorityUrgent: 'Urgente',
    priorityHigh: 'Haute',
    priorityMedium: 'Moyenne',
    priorityLow: 'Basse',
    priority: 'Priorité',
    assignee: 'Responsable',
    labels: 'Étiquettes'
  },
  simplifiedAgents: simplifiedAgentsCopy['fr'],
  gatewayGroupOpen: {
    opening: 'Ouverture de la discussion de groupe…',
    lookupFailed: "Impossible de retrouver ce groupe sur la passerelle. Réessayez.",
    missing: 'Cette discussion de groupe n’existe plus.'
  },
  sharedMetrics: frSharedMetrics,
  inbox: frInbox,
  firstRun: frFirstRun,
  intro: introFr,
  connectors: frConnectorCard,
  connectorsPage: {
    title: 'Connecteurs',
    searchPlaceholder: (count: number) => `Rechercher parmi ${count} applications`,
    filterCategory: 'Catégorie',
    categoryAll: 'Toutes les catégories',
    uncategorised: 'Sans catégorie',
    residencyLocal: 'Sur cet appareil',
    segment: {
      all: 'Tous',
      available: 'Disponibles',
      connected: 'Connectés',
      off: 'Désactivés'
    },
    group: {
      connected: 'Connectés',
      connectedNote: "Connexions en échec d'abord.",
      available: 'Disponibles',
      off: 'Désactivés',
      offNote: 'Les connexions sont conservées.'
    },
    card: {
      kindManaged: 'Géré',
      kindCustom: 'MCP · Personnalisé',
      kindPlugin: (plugin: string) => `MCP · Plugin ${plugin}`,
      inCatalog: 'Dans le catalogue Hermes',
      open: (name: string) => `Ouvrir ${name}`,
      turnServerOn: (name: string) => `Activer ${name}`,
      turnServerOff: (name: string) => `Désactiver ${name}`,
      state: {
        accessExpired: 'Accès expiré',
        available: 'Disponible',
        connected: 'Connecté',
        connecting: 'Connexion',
        connectionUnknown: 'État inconnu',
        couldNotConnect: 'Connexion impossible',
        offByYourOrganisation: 'Désactivé par votre organisation',
        offForYou: 'Désactivé pour vous',
        serverConnecting: 'Connexion…',
        serverError: 'Erreur',
        serverNeedsAuth: 'Authentification requise',
        serverOff: 'Désactivé',
        serverOn: 'Activé',
        serverOnUnused: 'Activé, inutilisé'
      },
      fact: {
        tools: (count: number) => `${count} outil${count > 1 ? 's' : ''}`,
        toolsOff: (count: number) => `${count} outil${count > 1 ? 's' : ''} désactivé${count > 1 ? 's' : ''}`,
        toolsOn: (count: number) => `${count} outil${count > 1 ? 's' : ''} activé${count > 1 ? 's' : ''}`,
        toolsSomeOn: (total: number, on: number) => `${total} outils, ${on} activé${on > 1 ? 's' : ''}`
      },
      verb: {
        authenticate: "S'authentifier",
        connect: 'Connecter',
        openLogs: 'Ouvrir les journaux',
        reconnect: 'Reconnecter',
        stopWaiting: "Arrêter l'attente",
        tryAgain: 'Réessayer',
        turnBackOn: 'Réactiver'
      },
      reason: {
        finishSignIn: 'Terminez la connexion dans votre navigateur.',
        reconnect: 'Reconnectez-vous pour que cette application continue de fonctionner.',
        serverError: 'Hermes n’a pas pu se connecter à ce serveur.',
        serverNeedsAuth: 'Connectez-vous pour que ce serveur puisse répondre.'
      }
    },
    page: {
      loading: 'Lecture du catalogue et des serveurs de cet ordinateur',
      emptyTitle: 'Aucune application pour le moment. Ajoutez un serveur sur cet ordinateur pour commencer.',
      noMatchTitle: 'Aucune application correspondante',
      noMatchBody: 'Aucun résultat. Indiquez à Hermes votre propre serveur MCP pour l’ajouter.',
      clearSearch: 'Effacer la recherche',
      hostedFailedTitle: 'Impossible de joindre les applications hébergées.',
      hostedFailedBody:
        'Les serveurs de cet ordinateur ne sont pas affectés et fonctionnent toujours. Rien n’a été désactivé.',
      retry: 'Réessayer',
      matchesElsewhere: (count: number) =>
        `${count} autre${count > 1 ? 's' : ''} résultat${count > 1 ? 's' : ''} dans d’autres groupes.`,
      showAllMatches: 'Afficher tous les résultats',
      segmentNoMatch: (segment: string) => `Aucun résultat dans ${segment} : tous les résultats sont affichés.`,
      freeTierNote: 'Les connexions restent sur cet ordinateur jusqu’à ce que vous vous connectiez.',
      signInLine: 'Connectez-vous à Nous pour utiliser les applications gérées.',
      signIn: 'Se connecter',
      managedUnavailable: 'Les applications gérées ne sont pas encore disponibles pour ce compte.',
      writeFailed: 'Cette modification n’a pas été enregistrée.',
      refreshFailed: 'La liste des outils n’a pas été actualisée.',
      disconnectNoAccount: 'Hermes n’a aucun compte à déconnecter ici. Actualisez la page et réessayez.',
      disconnectRefused:
        'Nous ne peut pas supprimer cette connexion pour le moment. Désactivez plutôt l’application avec l’interrupteur, ou réessayez plus tard.'
    },
    add: {
      action: 'Ajouter le vôtre',
      title: 'Se connecter à un MCP personnalisé',
      hint: 'une nouvelle entrée dans mcp.json sur cet appareil',
      pasteLabel: 'Collez une commande ou un extrait',
      pastePlaceholder: 'npx -y @modelcontextprotocol/server-filesystem /chemin/vers/dossier',
      pasteNoMatch: 'Rien ici ne ressemble à un serveur. Remplissez plutôt les champs ci-dessous.',
      name: 'Nom',
      nameTaken: 'Ce nom est déjà utilisé.',
      type: 'Type',
      typeStdio: 'STDIO',
      typeHttp: 'HTTP streamable',
      command: 'Commande de lancement',
      args: 'Arguments',
      addArg: '+ Ajouter un argument',
      envVars: "Variables d'environnement",
      addEnvVar: "+ Ajouter une variable d'environnement",
      passthrough: "Transmission des variables d'environnement",
      addPassthrough: '+ Ajouter une variable',
      cwd: 'Répertoire de travail',
      url: 'URL',
      headers: 'En-têtes',
      addHeader: '+ Ajouter un en-tête',
      auth: 'Authentification',
      authNone: 'Aucune',
      authOauth: 'OAuth',
      authBearer: 'Jeton Bearer',
      keyPlaceholder: 'CLÉ',
      valuePlaceholder: 'valeur',
      removeRow: 'Supprimer cette ligne',
      editJson: 'Modifier mcp.json',
      saveFailed: "Ce serveur n'a pas été enregistré."
    },
    dialog: {
      disconnect: 'Déconnecter',
      disconnectTitle: (name: string) => `Déconnecter ${name} ?`,
      disconnectBody: "Hermes cesse d'agir avec ce compte. Vous pouvez vous reconnecter à tout moment.",
      menuRefreshTools: 'Actualiser les outils',
      moreActions: "Plus d'actions",
      removeServerTitle: (name: string) => `Supprimer ${name} ?`,
      removeServerBody: "L'entrée est retirée de mcp.json sur cet ordinateur. Rien d'autre n'est supprimé.",
      appSwitch: (name: string) => `Hermes peut utiliser ${name}`,
      providedByPlugin: (plugin: string) => `Fourni par le plugin ${plugin}`,
      openPlugins: "Ouvrir l'onglet Plugins",
      nousLine: 'Les applications Nous suivent votre compte, pas le profil.',
      rulesReadOnly: 'Les règles ne peuvent pas être modifiées pour le moment.',
      rulesAppOff: (name: string) => `Activez ${name} pour modifier ses outils.`,
      rulesSignIn: 'Connectez-vous pour modifier ce que Hermes peut faire ici.',
      orgNote: (count: number) => `Votre organisation a désactivé ${count} outil${count > 1 ? 's' : ''}.`,
      orgLink: "Ouvrir l'administration des connecteurs",
      connectEnded: "La connexion n'a pas abouti.",
      connectOpenAgain: 'Rouvrir le lien',
      tokensPerCall: 'jetons par appel',
      usesPerMonth: 'utilisations sur 30 jours',
      advanced: 'Avancé',
      advancedHint: "l'entrée mcp.json et les journaux"
    },

    accounts: frConnectorAccounts,

    tools: {
      title: 'Outils',
      summaryTitle: (name: string) => `Ce que Hermes peut faire avec ${name}`,
      summaryPreviewTitle: (name: string) => `Ce que Hermes pourra faire avec ${name} une fois connecté`,
      summaryCount: (count: number) => `${count} outil${count > 1 ? 's' : ''}`,
      summaryAllTools: 'Tous les outils',
      summaryOther: 'Autres',
      allToolsSwitch: 'Activer ou désactiver tous les outils',
      summaryAllOn: 'tous activés',
      summarySomeOn: (on: number, total: number) => `${on} sur ${total} activé${on > 1 ? 's' : ''}`,
      summaryOff: 'désactivés',
      showAllTools: (count: number) => (count > 1 ? `Afficher les ${count} outils` : `Afficher ${count} outil`),
      showSummary: 'Afficher le résumé',
      facetSwitch: (facet: string) => `Activer ou désactiver les outils ${facet}`,
      moreHints: (count: number) => `+${count}`,
      staleSignIn: 'Connectez-vous pour lire la dernière liste des outils.',
      searchCountPlaceholder: (count: number) => `Rechercher parmi ${count} outils`,
      toolList: (name: string) => `Outils de ${name}`,
      categorySelect: (count: number) => `${count} catégorie${count > 1 ? 's' : ''}`,
      showDeprecated: (count: number) => `Afficher ${count} obsolète${count > 1 ? 's' : ''}`,
      hideDeprecated: (count: number) => `Masquer ${count} obsolète${count > 1 ? 's' : ''}`,
      quickReadOnly: 'Lecture seule',
      quickNoDestructive: 'Désactiver les destructifs',
      quickEverythingOn: 'Tout activer',
      lockedHint: 'désactivé par votre organisation',
      turnToolOn: (tool: string) => `Activer ${tool}`,
      turnToolOff: (tool: string) => `Désactiver ${tool}`,
      showDetails: (tool: string) => `Afficher ce que fait ${tool}`,
      hideDetails: (tool: string) => `Masquer ce que fait ${tool}`,
      noMatch: 'Aucun outil ne correspond à ces filtres.',
      loading: 'Lecture de la liste des outils',
      unavailableLine: 'Liste des outils indisponible.',
      needsAuthTitle: (name: string) => `Connectez-vous à ${name} pour lire ses outils.`,
      needsAuthBody: 'La connexion reste sur cet ordinateur. Rien ne le quitte.',
      retry: 'Réessayer',
      goneTitle: (name: string) => `${name} a quitté le catalogue.`,
      goneBody: "Hermes ne peut plus l'appeler. La ligne reste jusqu'à ce que vous la supprimiez : rien ne disparaît.",
      remove: 'Supprimer',
      offTitle: (name: string) => `${name} est désactivé.`,
      offBody: "Activez-le avec l'interrupteur ci-dessus pour lire les outils qu'il apporte.",
      signedOutTitle: 'Connectez-vous à Nous pour lire la liste des outils.',
      signedOutBody: 'Vos serveurs sur cet ordinateur ne sont pas affectés.',
      conflictTitle: "Quelqu'un a modifié cette règle pendant que vous l'éditiez.",
      conflictBody: (theyOff: number, theyOn: number) => {
        const they = [
          theyOff > 0
            ? `désactivé ${theyOff} outil${theyOff > 1 ? 's' : ''} que vous avez activé${theyOff > 1 ? 's' : ''}`
            : '',
          theyOn > 0
            ? `laissé activé${theyOn > 1 ? 's' : ''} ${theyOn} outil${theyOn > 1 ? 's' : ''} que vous avez désactivé${theyOn > 1 ? 's' : ''}`
            : ''
        ].filter(Boolean)

        return `${they.length > 0 ? `Cette personne a ${they.join(' et ')}. ` : ''}Vos modifications restent à l'écran ; rien n'a été écrit.`
      },
      conflictReload: 'Recharger sa version',
      conflictSave: 'Enregistrer par-dessus sa version',
      saveFailed: "Ces règles d'outils n'ont pas été enregistrées.",
      footerDirty: (off: number, backOn: number) =>
        `${off} outil${off > 1 ? 's' : ''} désactivé${off > 1 ? 's' : ''}, ${backOn === 0 ? 'aucun' : backOn} réactivé${backOn > 1 ? 's' : ''}`,
      discard: 'Annuler les modifications',
      save: 'Enregistrer les modifications',
      saving: 'Enregistrement...'
    },
    vocabulary: {
      facetRead: {
        label: 'Lecture',
        long: 'Lit des données de cette application. Ne modifie rien.'
      },
      facetWrite: {
        label: 'Écriture',
        long: 'Crée ou modifie quelque chose dans cette application.'
      },
      facetDestructive: {
        label: 'Destructif',
        long: 'Peut supprimer définitivement quelque chose dans cette application.'
      },
      facetUnclassified: {
        label: 'Effet inconnu',
        long: "L'application n'a jamais indiqué ce que fait cet outil."
      },
      hintReadOnly: {
        label: 'Lecture seule',
        long: "L'outil déclare qu'il se contente de lire."
      },
      hintCreate: {
        label: 'Crée',
        long: 'Crée quelque chose de nouveau.'
      },
      hintUpdate: {
        label: 'Modifie',
        long: 'Modifie quelque chose qui existe déjà.'
      },
      hintDelete: {
        label: 'Supprime',
        long: 'Supprime quelque chose.'
      },
      hintDestructive: {
        label: 'Destructif',
        long: 'La modification effectuée ne peut pas être annulée ici.'
      },
      hintIdempotent: {
        label: 'Répétable',
        long: "L'exécuter deux fois produit le même effet qu'une seule fois."
      },
      hintOpenWorld: {
        label: 'Externe',
        long: 'Accède à quelque chose en dehors de cette application.'
      }
    }
  },
  sessionImport: {
    title: 'Reprendre depuis une autre application',
    subtitle: 'Importez une conversation dans Hermes et reprenez là où vous en étiez.',
    action: 'Importer une session',
    readingFrom: 'Lecture depuis',
    connectedComputer: "l'ordinateur connecté",
    destination: 'Importer dans',
    all: 'Toutes',
    search: 'Rechercher parmi les sessions chargées',
    scanning: 'Recherche des conversations',
    scanError: 'Impossible de trouver les sessions',
    scanHelp: 'Vérifiez la connexion au backend, puis réessayez. Une mise à jour du backend peut être nécessaire.',
    empty: 'Aucune conversation trouvée',
    emptyHelp: 'Les sessions Claude Code et Codex de ce backend apparaîtront ici.',
    noMatches: 'Aucune conversation correspondante',
    searchHelp: 'Essayez un autre titre ou dossier, ou chargez davantage de sessions.',
    skipped: 'Certains journaux étaient vides, illisibles ou trop volumineux pour être prévisualisés.',
    more: 'Charger davantage de sessions',
    messages: 'messages',
    choose: 'Une conversation à poursuivre',
    chooseHelp: "Choisissez une session pour lire son historique avant de l'importer dans Hermes.",
    previewLoading: "Ouverture de l'aperçu",
    previewError: 'Aperçu indisponible',
    previewHelp: 'La source a peut-être été déplacée ou modifiée. Actualisez la liste et réessayez.',
    previewLimit: 'Aperçu abrégé pour faciliter la lecture. La conversation est importée dans son intégralité.',
    you: 'Vous',
    snapshot: 'Cette conversation est déjà dans Hermes. Ouvrez votre copie existante pour continuer.',
    copyNotice:
      'Copie le texte de la conversation sans modifier les fichiers sources. Les résultats des outils et le raisonnement ne sont pas transférés.',
    importing: 'Importation…',
    open: 'Ouvrir dans Hermes',
    continue: 'Continuer dans Hermes',
    importError: "Impossible d'importer cette conversation."
  },
  common: {
    apply: 'Appliquer',
    back: 'Retour',
    save: 'Enregistrer',
    saving: 'Enregistrement…',
    cancel: 'Annuler',
    change: 'Modifier',
    choose: 'Choisir',
    clear: 'Effacer',
    close: 'Fermer',
    collapse: 'Réduire',
    confirm: 'Confirmer',
    connect: 'Connecter',
    connecting: 'Connexion',
    continue: 'Continuer',
    bots: 'Bots',
    copied: 'Copié',
    copy: 'Copier',
    copyFailed: 'Échec de la copie',
    delete: 'Supprimer',
    docs: 'Documentation',
    done: 'Terminé',
    error: 'Erreur',
    expand: 'Développer',
    failed: 'Échec',
    formatJson: 'Formater le JSON',
    free: 'Gratuit',
    loading: 'Chargement…',
    notSet: 'Non défini',
    refresh: 'Actualiser',
    remove: 'Retirer',
    replace: 'Remplacer',
    retry: 'Réessayer',
    run: 'Exécuter',
    send: 'Envoyer',
    set: 'Définir',
    skip: 'Ignorer',
    suggestions: 'Suggestions',
    update: 'Mettre à jour',
    tryHint: term => `Essayez « ${term} »`,
    on: 'Activé',
    off: 'Désactivé'
  },
  chatAgentChip: {
    hideAgentName: 'Masquer le nom de l’agent',
    showAgentName: 'Afficher le nom de l’agent'
  },

  fileMenu: {
    revealFinder: 'Afficher dans le Finder',
    revealExplorer: "Afficher dans l'Explorateur de fichiers",
    revealFileManager: 'Ouvrir le dossier parent',
    revealInSidebar: "Afficher dans l'arborescence",
    copyPath: 'Copier le chemin',
    copyRelativePath: 'Copier le chemin relatif',
    download: 'Télécharger',
    downloadSaved: 'Enregistré',
    downloadFailed: 'Échec du téléchargement',
    rename: 'Renommer…',
    delete: 'Supprimer',
    renameTitle: 'Renommer',
    renameLabel: 'Nouveau nom',
    deleteTitle: name => `Supprimer ${name} ?`,
    deleteBody: 'Il sera déplacé dans la Corbeille — vous pourrez le restaurer depuis là.',
    pathCopied: 'Chemin copié',
    revealMissing: "Ce dossier n'est pas sur cet ordinateur",
    revealUnavailable:
      "Ce chemin n'est pas sur cet ordinateur : il se trouve sur la machine du backend. Utilisez « Afficher dans l'arborescence »."
  },
  boot: frBoot.boot,
  notifications: {
    region: 'Notifications',
    providerAuth: {
      signInExpired: provider => `La connexion à ${provider} a expiré. Reconnectez-vous.`
    },
    hide: 'Masquer',
    show: 'Afficher',
    more: count => `${count} autre ${count === 1 ? 'notification' : 'notifications'}`,
    clearAll: 'Tout effacer',
    dismiss: 'Fermer la notification',
    details: 'Détails',
    copyDetail: 'Copier le détail',
    copyDetailFailed: 'Impossible de copier le détail de la notification',
    backendOutOfDateTitle: 'Backend obsolète',
    backendOutOfDateMessage:
      'Votre backend Hermes est plus ancien que cette version du desktop et peut ne pas fonctionner correctement. Mettez-le à jour pour les aligner.',
    desktopOutOfDateTitle: 'Application Hermes obsolète',
    desktopOutOfDateMessage:
      "Cette application Hermes est plus ancienne que le backend auquel elle est connectée et peut ne pas fonctionner correctement. Effectuez la mise à jour de l'application pour les aligner.",
    updateDesktopApp: "Mettre à jour l'application",
    installMethodUnsupportedTitle: "Méthode d'installation non prise en charge",
    updateHermes: 'Mettre à jour Hermes',
    updateReadyTitle: 'Mise à jour prête',
    updateReadyMessage: count =>
      `${count} ${count === 1 ? 'nouvelle modification disponible' : 'nouvelles modifications disponibles'}.`,
    updateReadyMessageUnknown: 'Une nouvelle mise à jour est disponible.',
    seeWhatsNew: 'Voir les nouveautés',
    mcp: {
      needsAuthTitle: 'Le serveur MCP nécessite une nouvelle authentification',
      needsAuthMessage: name => `${name} nécessite une nouvelle authentification MCP.`,
      errorTitle: 'Serveur MCP inaccessible',
      errorMessage: name => `${name} a échoué à la vérification de l'état MCP.`,
      signIn: 'Se connecter',
      view: 'Afficher',
      disable: 'Désactiver',
      disabledMessage: name => `${name} MCP a été désactivé. Vous pouvez le réactiver depuis Capacités → MCP.`,
      disableFailed: name => `Impossible de désactiver ${name} MCP.`
    },
    configIssues: {
      title: 'Problèmes dans config.yaml',
      message: (count: number) => `Hermes a trouvé ${count} ${count === 1 ? 'problème' : 'problèmes'} dans config.yaml. Ces réglages peuvent être ignorés tant qu’ils ne sont pas corrigés.`
    },
    errors: {
      elevenLabsNeedsKey: 'STT ElevenLabs nécessite ELEVENLABS_API_KEY.',
      noSttProvider: 'Aucun fournisseur de reconnaissance vocale n’est prêt pour cet agent. Choisissez-en un dans Réglages → Voix.',
      elevenLabsRejectedKey: 'ElevenLabs a rejeté la clé API (401).',
      diskFull: "Le disque est plein. Libérez de l'espace disque, puis réessayez.",
      storageFailure:
        "Hermes n'a pas pu enregistrer dans son dossier de données. Ouvrez Maintenance pour le vérifier et le réparer.",
      gatewayAuthFailed: "Échec de l'authentification du gateway — vérifiez API_SERVER_KEY.",
      methodNotAllowed:
        'Le backend du desktop a rejeté cette requête (405 Method Not Allowed). Essayez de redémarrer Hermes Desktop.',
      microphonePermission: "L'autorisation du microphone a été refusée.",
      tooLarge: "Le message d'erreur était trop volumineux pour être affiché.",
      errorPage: (status: null | number) =>
        status === null
          ? 'Le serveur a renvoyé une erreur. Réessayez.'
          : `Le serveur a renvoyé une erreur (${status}). Réessayez.`,
      openaiRejectedApiKey: 'OpenAI a rejeté la clé API.',
      openaiTtsNeedsKey: 'TTS OpenAI nécessite VOICE_TOOLS_OPENAI_KEY ou OPENAI_API_KEY.',
      codeSkewRestartRequired:
        "Ce backend exécute encore l'ancien code après une mise à jour. Redémarrez-le pour charger le nouveau code.",
      rpcOutOfSync: "L'application et le backend ne sont pas sur la même version. Mettez-les tous les deux à jour.",
      restartHermesFailed: 'Impossible de redémarrer Hermes',
      gatewayNoReply: 'Hermes met trop de temps à répondre. Il est peut-être occupé ; réessayez dans un instant.',
      gatewayDisconnected: "La connexion à Hermes a été perdue. Elle se rétablit d'elle-même ; réessayez dans un instant.",
      gatewayConnectionChanged: "Hermes s'est reconnecté pendant l'opération. Réessayez.",
      gatewayNotConnected: "Hermes n'est pas encore connecté. Réessayez dans un instant.",
      gatewayUnreachable: "Hermes est injoignable. Vérifiez qu'il est lancé, puis réessayez.",
      gatewayRestarting: 'Hermes redémarre. Réessayez dans un instant.'
    },
    actions: {
      restartHermes: 'Redémarrer Hermes',
      openKeys: 'Ouvrir les clés',
      openGateways: 'Ouvrir les gateways',
      openMaintenance: 'Ouvrir Maintenance',
      undoArchive: 'Annuler'
    },
    voice: {
      configureSpeechToText: 'Configurez la reconnaissance vocale pour utiliser le mode vocal.',
      couldNotStartSession: 'Impossible de démarrer la session vocale',
      autoFallback: (engine, vendor, next) => `${engine} n'a pas démarré avec votre compte ${vendor} : Auto utilise ${next} pour cet appel.`,
      authFallbackQuota: (engine, account, vendor) => `Votre quota vocal ${account} est épuisé : cet appel ${engine} utilise votre clé API ${vendor} (facturée à la minute).`,
      authFallbackRefused: (engine, account, vendor) => `Votre forfait ${account} a refusé ${engine} : cet appel utilise votre clé API ${vendor} (facturée à la minute).`,
      authFallbackToNous: (engine, account, vendor, fromKey) => (fromKey ? `Votre clé API ${vendor} n’a pas pu prendre cet appel ${engine} : il utilise vos crédits Nous (facturés à la seconde).` : `Votre forfait ${account} n’a pas pu prendre cet appel ${engine} : il utilise vos crédits Nous (facturés à la seconde).`),
      subscriptionRefused: (engine, account, vendor, hasKey) => hasKey ? `${engine} n'a pas pu démarrer avec votre forfait ${account} : le quota vocal est épuisé ou la voix n'est pas incluse. Passez ${engine} sur votre clé API ${vendor} pour continuer.` : `${engine} n'a pas pu démarrer avec votre forfait ${account} : le quota vocal est épuisé ou la voix n'est pas incluse. Ajoutez une clé API ${vendor} pour continuer.`,
      useApiKey: vendor => `Utiliser la clé API ${vendor}`,
      microphoneAccessDenied: 'Accès au microphone refusé.',
      microphoneConstraintsUnsupported: 'Les contraintes du microphone ne sont pas prises en charge par cet appareil.',
      microphoneFailed: 'Échec du microphone',
      microphoneInUse: 'Le microphone est déjà utilisé par une autre application.',
      microphoneNeedsHttps:
        "Le micro nécessite une connexion sécurisée. Ouvrez la Webapp en HTTPS, ou via un tunnel SSH vers 127.0.0.1, pour l'utiliser.",
      microphonePermissionDenied: "L'autorisation du microphone a été refusée.",
      microphoneBlockedByWindows: 'Windows bloque le microphone. Activez Hermes Agent (ou les applications de bureau) dans Paramètres > Confidentialité et sécurité > Microphone.',
      microphoneStartFailed: "Impossible de démarrer l'enregistrement du microphone.",
      microphoneUnsupported: "Ce runtime ne prend pas en charge l'enregistrement micro.",
      noMicrophone: "Aucun microphone n'a été trouvé.",
      chosenMicrophoneMissing: name => `« ${name} » n'est pas connecté. Votre micro par défaut est utilisé.`,
      noSpeechDetected: 'Aucune parole détectée',
      playbackFailed: 'Échec de la lecture vocale',
      ackCode: 'Je m\'en occupe.',
      ackDefault: 'Un instant.',
      ackSteer: "C'est noté, je l'ajoute.",
      ackWeb: 'Je vérifie tout de suite.',
      promptApproval: what => `Hermes veut ${what}. Il continue ? Dites oui ou non.`,
      promptChoices: list => `Vos options : ${list}.`,
      promptNotChosen: 'Je n’ai rien choisi.',
      fullAnswerInChat: 'La réponse complète est dans le chat.',
      progressCode: 'Je suis toujours dessus, je regarde les détails.',
      progressCodeLater: 'Je continue, je rassemble le tout.',
      progressDefault: 'Je suis toujours dessus.',
      progressDefaultLater: 'Je suis toujours dessus, ça prend un peu de temps.',
      progressRead: 'Je continue mes recherches, je lis les détails.',
      progressReadLater: "Je lis encore, je garde l'essentiel.",
      progressSearch: 'Je continue mes recherches, je parcours les sources.',
      progressSearchLater: "Je continue mes recherches, je compare ce que j'ai trouvé.",
      speechFailed: p => `Impossible de lire les réponses : ${p} a échoué. Les réponses restent dans le chat ; vérifiez Réglages > Voix.`,
      speechKeyRejected: p => `Impossible de lire les réponses : ${p} a refusé la clé. Corrigez-la dans Réglages > Voix.`,
      speechProviderUnknown: 'le fournisseur vocal',
      speechUnavailable: 'Impossible de lire les réponses : aucune voix n\'est configurée pour cet agent. Les réponses restent dans le chat.',
      recordingFailed: "Échec de l'enregistrement vocal",
      sayStopToEnd: phrase => `Dites « ${phrase} » pour terminer la conversation vocale.`,
      transcriptionFailed: 'Échec de la transcription vocale',
      transcriptionUnavailable: "La transcription vocale n'est pas encore disponible.",
      tryRecordingAgain: 'Essayez de réenregistrer.',
      unavailable: 'Voix indisponible',
      liveEnded: 'Session vocale en direct terminée',
      liveEndedConnectionLost: 'La session vocale en direct a perdu sa connexion.',
      liveEndedClosed: 'La session vocale en direct a été fermée par le service.',
      liveEndedSessionLimit: 'L’appel vocal en direct a atteint la limite de 10 minutes du service.',
      liveCallAgain: 'Rappeler',
      liveError: 'Voix en direct',
      liveDelegationFailed: 'Impossible de transmettre la demande à Hermes',
      liveUnavailable: reason =>
        `Le chat vocal en direct n'est pas disponible : ${reason}. Utilisation de la reconnaissance vocale à la place.`
    },
    native: {
      approvalTitle: 'Approbation requise',
      approvalTitleNamed: session => `Approbation requise — ${session}`,
      approveAction: 'Approuver',
      rejectAction: 'Rejeter',
      accessTitle: 'Accès au dossier requis',
      accessTitleNamed: session => `Accès au dossier requis — ${session}`,
      accessReadBody: folder => `Lecture seule : ${folder}`,
      accessReadWriteBody: folder => `Lecture et écriture : ${folder}`,
      networkTitle: 'Accès au site requis',
      networkTitleNamed: session => `Accès au site requis — ${session}`,
      scheduleTitle: 'Hermes veut planifier une tâche',
      scheduleTitleNamed: session => `Hermes veut planifier une tâche — ${session}`,
      scheduleEditTitle: 'Hermes veut modifier une tâche planifiée',
      scheduleEditTitleNamed: session => `Hermes veut modifier une tâche planifiée — ${session}`,
      spendTitle: 'Hermes veut lancer une vidéo payante',
      spendTitleNamed: session => `Hermes veut lancer une vidéo payante — ${session}`,
      allowAction: 'Autoriser',
      denyAction: 'Refuser',
      inputTitle: 'Saisie requise',
      inputTitleNamed: session => `Saisie requise — ${session}`,
      inputBody: 'Hermes attend votre réponse.',
      turnDoneTitle: 'Hermes a terminé',
      turnDoneBody: '',
      turnErrorTitle: 'Échec du tour',
      backgroundDoneTitle: 'Tâche en arrière-plan terminée',
      backgroundFailedTitle: 'Échec de la tâche en arrière-plan',
      creditsTitle: 'Crédits'
    }
  },
  ...frNotices,
  sendDiagnostics: {
    title: 'Envoyer les diagnostics à Nous',
    privacyNotice:
      "Cela téléverse un paquet de débogage vers un stockage interne de Nous, et non vers un service de partage public. Il contient des informations système (système d'exploitation, versions, fournisseur et clés API configurées — jamais les clés elles-mêmes) ainsi que les journaux complets de l'agent, du gateway et du Desktop (jusqu'à 512 Ko chacun), susceptibles de contenir des conversations, des résultats d'outils et des chemins de fichiers. Les secrets sont expurgés avant l'envoi. Seuls le personnel de Nous et les modérateurs Discord autorisés peuvent consulter le paquet, qui est automatiquement supprimé après 14 jours.",
    upload: 'Envoyer',
    uploading: 'Envoi en cours…',
    cancel: 'Annuler',
    close: 'Fermer',
    copyLink: 'Copier le lien',
    uploadIdFallback: id => `Aucun lien de consultation renvoyé — indiquez l'identifiant ${id} au support`,
    doneTitle: 'Diagnostics envoyés',
    doneDescription:
      "Votre paquet a été téléversé de manière privée. Partagez le lien ci-dessous dans votre fil d'assistance afin que l'équipe puisse consulter vos journaux.",
    failedTitle: "Échec de l'envoi",
    failedHint:
      'Vous pouvez également exécuter `hermes debug share --nous` dans un terminal, ou `hermes debug share --local` pour afficher le rapport sans le téléverser.',
    handoffLead: 'Poursuivez la discussion sur :',
    links: {
      github: 'Issues GitHub',
      portal: 'Assistance du portail Nous',
      discord: 'Discord'
    }
  },
  titlebar: {
    hideSidebar: 'Masquer la barre latérale',
    showSidebar: 'Afficher la barre latérale',
    search: 'Rechercher',
    searchTitle: 'Rechercher des sessions, vues et actions',
    swapSidebarSides: 'Inverser les côtés de la barre latérale',
    hideRightSidebar: 'Masquer la barre latérale droite',
    showRightSidebar: 'Afficher la barre latérale droite',
    unreadSessions: count => (count === 1 ? '1 session non lue' : `${count} sessions non lues`),
    muteHaptics: 'Couper les vibrations',
    unmuteHaptics: 'Réactiver les vibrations',
    openSettings: 'Ouvrir les paramètres',
    openStarmap: 'Ouvrir le graphe de mémoire',
    enterHud: 'Mode HUD',
    exitHud: 'Quitter le mode HUD',
    resetHudLayout: 'Réinitialiser la taille et la position du HUD',
    layoutEditor: 'Éditeur de disposition',
    layoutEditorTitle: mod => `Éditeur de disposition — ${mod}-clic réinitialise la disposition`
  },
  keybinds: {
    title: 'Raccourcis clavier',
    subtitle: open => `Cliquez sur un raccourci pour le réaffecter · ${open} rouvre ce panneau.`,
    search: 'Rechercher des raccourcis…',
    rebind: 'Réaffecter',
    reset: 'Réinitialiser',
    resetAll: 'Tout réinitialiser',
    pressKey: 'Appuyez sur une touche…',
    set: 'défini',
    conflictWith: label => `Également affecté à « ${label} »`,
    categories: {
      composer: 'Compositeur',
      profiles: 'Profils',
      session: 'Session',
      navigation: 'Navigation',
      view: 'Affichage',
      editor: 'Éditeur de fichiers (touches fixes)'
    },
    actions: {
      'keybinds.openPanel': 'Ouvrir les raccourcis clavier',
      'nav.commandPalette': 'Ouvrir la palette de commandes',
      'nav.commandCenter': 'Ouvrir le centre de commandes',
      'nav.settings': 'Ouvrir les paramètres',
      'nav.profiles': 'Ouvrir les profils',
      'nav.capabilities': 'Ouvrir les skills',
      'nav.messaging': 'Ouvrir la messagerie',
      'nav.artifacts': 'Ouvrir les artefacts',
      'nav.cron': 'Ouvrir les tâches planifiées',
      'nav.agents': 'Ouvrir les agents',
      'nav.back': 'Retour',
      'nav.forward': 'Suivant',
      'session.new': 'Nouvelle session',
      'session.newTab': 'Nouvel onglet de session',
      'session.newWindow': 'Nouvelle fenêtre',
      'session.next': 'Session suivante',
      'session.prev': 'Session précédente',
      'session.slot.1': 'Basculer vers la session récente 1',
      'session.slot.2': 'Basculer vers la session récente 2',
      'session.slot.3': 'Basculer vers la session récente 3',
      'session.slot.4': 'Basculer vers la session récente 4',
      'session.slot.5': 'Basculer vers la session récente 5',
      'session.slot.6': 'Basculer vers la session récente 6',
      'session.slot.7': 'Basculer vers la session récente 7',
      'session.slot.8': 'Basculer vers la session récente 8',
      'session.slot.9': 'Basculer vers la session récente 9',
      'session.focusSearch': 'Rechercher des sessions',
      'session.togglePin': 'Épingler / désépingler la session actuelle',
      'session.archive': 'Archiver la session actuelle',
      'session.undoArchive': "Annuler l'archivage",
      'workspace.newWorktree': 'Nouveau worktree',
      'workspace.openFolder': 'Ouvrir le dossier comme projet',
      'composer.focus': 'Mettre le focus sur le compositeur',
      'composer.modelPicker': 'Ouvrir le sélecteur de modèle',
      'composer.voice': 'Démarrer / arrêter la conversation vocale',
      'composer.dictate': 'Démarrer / arrêter la dictée',
      'composer.reasoningUp': 'Augmenter le niveau de raisonnement',
      'composer.reasoningDown': 'Réduire le niveau de raisonnement',
      'view.toggleSidebar': 'Basculer la barre latérale des sessions',
      'view.cycleSidebarGrouping': 'Changer le regroupement des sessions',
      'view.toggleRightSidebar': "Basculer la barre latérale droite",
      'view.toggleReview': 'Basculer le panneau de révision',
      'view.toggleStatusbar': 'Basculer la barre de statut',
      'view.toggleTabStrip': 'Basculer les onglets',
      'view.toggleProfileRail': 'Afficher ou masquer la barre des profils',
      'view.toggleSimpleMode': 'Activer ou désactiver le mode simple',
      'view.showFiles': "Afficher l'explorateur de fichiers",
      'view.showBrowser': 'Basculer le navigateur',
      'view.toggleHud': 'Basculer le mode HUD',
      'hud.snapToPointer': 'Déplacer le HUD vers le pointeur (global, lorsque le HUD est ouvert)',
      'view.showTerminal': 'Basculer le terminal',
      'view.newTerminal': 'Nouveau terminal',
      'view.nextTerminal': 'Terminal suivant',
      'view.prevTerminal': 'Terminal précédent',
      'view.closeTerminal': 'Fermer le terminal',
      'view.selectionToComposer': 'Envoyer la sélection au compositeur',
      'view.terminalCopy': 'Copier la sélection du terminal',
      'view.terminalPaste': 'Coller dans le terminal',
      'view.closeTab': "Fermer l'onglet",
      'view.reopenTab': "Rouvrir l'onglet fermé",
      'view.flipPanes': 'Inverser les côtés de la barre latérale',
      'view.findInPage': 'Rechercher dans la page',
      'view.findNext': 'Rechercher la correspondance suivante',
      'view.findPrevious': 'Rechercher la correspondance précédente',
      'view.editPreview': 'Modifier le fichier affiché en aperçu',
      'view.tabSlot.1': "Basculer vers l'onglet 1",
      'view.tabSlot.2': "Basculer vers l'onglet 2",
      'view.tabSlot.3': "Basculer vers l'onglet 3",
      'view.tabSlot.4': "Basculer vers l'onglet 4",
      'view.tabSlot.5': "Basculer vers l'onglet 5",
      'view.tabSlot.6': "Basculer vers l'onglet 6",
      'view.tabSlot.7': "Basculer vers l'onglet 7",
      'view.tabSlot.8': "Basculer vers l'onglet 8",
      'view.tabSlot.9': "Basculer vers l'onglet 9",
      'appearance.toggleMode': 'Basculer clair / sombre',
      'profile.default': 'Basculer vers le profil par défaut',
      'profile.switch.1': 'Basculer vers le profil 1',
      'profile.switch.2': 'Basculer vers le profil 2',
      'profile.switch.3': 'Basculer vers le profil 3',
      'profile.switch.4': 'Basculer vers le profil 4',
      'profile.switch.5': 'Basculer vers le profil 5',
      'profile.switch.6': 'Basculer vers le profil 6',
      'profile.switch.7': 'Basculer vers le profil 7',
      'profile.switch.8': 'Basculer vers le profil 8',
      'profile.switch.9': 'Basculer vers le profil 9',
      'profile.switch.10': 'Basculer vers le profil 10',
      'profile.switch.11': 'Basculer vers le profil 11',
      'profile.switch.12': 'Basculer vers le profil 12',
      'profile.switch.13': 'Basculer vers le profil 13',
      'profile.switch.14': 'Basculer vers le profil 14',
      'profile.switch.15': 'Basculer vers le profil 15',
      'profile.switch.16': 'Basculer vers le profil 16',
      'profile.switch.17': 'Basculer vers le profil 17',
      'profile.switch.18': 'Basculer vers le profil 18',
      'profile.next': 'Profil suivant',
      'profile.prev': 'Profil précédent',
      'profile.toggleAll': 'Basculer la vue tous profils',
      'profile.create': 'Créer un profil',
      'agents.new': 'Nouveau profil (page Profils)',
      'composer.send': 'Envoyer le message',
      'composer.newline': 'Insérer un saut de ligne',
      'composer.steer': 'Diriger le tour en cours',
      'composer.queue': 'Mettre le message en file',
      'composer.sendQueued': 'Envoyer le tour suivant en file',
      'composer.mention': 'Référencer des fichiers, dossiers, URLs',
      'composer.slash': 'Palette de commandes slash',
      'composer.help': 'Aide rapide',
      'composer.history': 'Parcourir le popover / historique',
      'composer.cancel': "Fermer le popover · annuler l'exécution",
      'browser.reload': 'Page du navigateur : recharger',
      'browser.hardReload': 'Page du navigateur : recharger sans le cache',
      'browser.address': 'Page du navigateur : aller à l’adresse',
      'browser.print': 'Page du navigateur : imprimer en PDF',
      'editor.save': 'Enregistrer le fichier',
      'editor.comment': 'Commenter ou décommenter les lignes',
      'editor.indent': 'Augmenter le retrait',
      'editor.outdent': 'Diminuer le retrait',
      'editor.moveLine': 'Déplacer la ligne vers le haut / bas',
      'editor.deleteLine': 'Supprimer la ligne',
      'editor.undo': 'Annuler la dernière action',
      'editor.redo': 'Rétablir',
      'editor.cancel': 'Annuler la modification'
    }
  },
  findInPage: {
    next: 'Correspondance suivante',
    previous: 'Correspondance précédente'
  },
  language: {
    label: 'Langue',
    description: "Choisissez la langue de l'interface du desktop.",
    saving: 'Enregistrement de la langue…',
    saveError: 'Échec de la mise à jour de la langue',
    switchTo: 'Changer de langue',
    searchPlaceholder: 'Rechercher des langues…',
    noResults: 'Aucune langue trouvée'
  },
  settings: {
    memoryLayers: frMemoryLayers,
    personalities: frPersonalities,
    subpages: {
      appearanceTheme: 'Thème',
      appearanceTypography: 'Typographie',
      appearanceWindowLayout: 'Fenêtre et disposition',
      appearanceChatDisplay: 'Affichage des conversations',
      appearancePet: 'Compagnon',
      appearanceGeneral: 'Général',
      modelMain: 'Modèle principal',
      modelAuxiliary: 'Modèles auxiliaires',
      modelMoa: 'Mixture of Agents',
      modelFallbacks: 'Modèles de secours',
      chatBehavior: 'Comportement',
      chatAttachments: 'Pièces jointes',
      workspaceProjects: 'Projets et découverte',
      workspaceShell: 'Environnement du shell',
      workspaceFiles: 'Fichiers et exécution',
      safetyApprovals: 'Approbations',
      safetyPrivacy: 'Confidentialité et réseau',
      safetyCheckpoints: 'Points de restauration',
      browserProfile: 'Profil du navigateur',
      browserNetwork: 'URL locales et privées',
      memoryPersistent: 'Mémoire persistante',
      memoryContext: 'Contexte et compression',
      voiceConversation: 'Conversation vocale',
      voiceTranscription: 'Reconnaissance vocale',
      voiceSpeech: 'Synthèse vocale',
      advancedRuntime: "Limites de l'agent",
      advancedTools: 'Accès aux outils',
      advancedTerminal: 'Backend du terminal',
      advancedOutput: 'Limites de sortie',
      advancedDelegation: 'Sous-agents',
      advancedDesktop: 'Desktop et démarrage',
      gatewayConnection: 'Gateway principal',
      gatewayDevices: 'Connexions enregistrées',
      gatewayManagedUpdates: 'Mises à jour à distance',
      gatewayManagedUpdatesUnavailable:
        'Les mises à jour à distance nécessitent une version de Desktop prenant en charge les mises à jour SSH gérées.',
      gatewayManagedUpdatesEmpty:
        'Ajoutez une connexion SSH dans Connexions enregistrées pour gérer ses mises à jour ici.',
      keyboardShortcuts: 'Raccourcis clavier',
      hudGesture: 'Geste du HUD',
      screenCapture: "Capture d'écran",
      notificationAlerts: 'Alertes du bureau',
      notificationSounds: 'Sons',
      archivedSessions: 'Archives et conservation',
      defaultDirectory: 'Dossier de projet par défaut',
      vaultCredentials: 'Identifiants enregistrés',
      vaultSources: 'Gestionnaires de mots de passe',
      appUpdates: 'Version et mises à jour',
      uninstall: 'Désinstaller',
      billingOverview: "Vue d'ensemble",
      billingPlans: 'Forfaits'
    },
    closeSettings: 'Fermer les paramètres',
    exportConfig: 'Exporter la configuration',
    importConfig: 'Importer la configuration',
    resetToDefaults: 'Réinitialiser aux valeurs par défaut',
    resetConfirm: 'Réinitialiser tous les paramètres aux valeurs par défaut de Hermes ?',
    exportFailed: "Échec de l'export",
    resetFailed: 'Échec de la réinitialisation',
    pluginPages: {
      blurb:
        'Options ajoutées par les plugins installés. Chaque plugin a sa propre page, et certains ajoutent des sous-pages.',
      empty: "Aucun plugin n'a encore de réglages.",
      manage: 'Gérer les plugins',
      agentSettings: "Réglages de l'agent",
      pageCount: (n: number) => (n === 1 ? '1 page' : `${n} pages`),
      missing: "Ce plugin n'a pas de page de réglages. Il est peut-être désactivé ou désinstallé."
    },
    nav: {
      providers: 'Fournisseurs',
      providerAccounts: 'Comptes',
      providerApiKeys: 'Clés API',
      providerCustomEndpoints: 'Points de terminaison personnalisés',
      providerLocalModels: 'Modèles locaux',
      gateway: 'Gateway',
      apiKeys: 'Outils et clés',
      keybinds: 'Raccourcis clavier',
      keysTools: 'Outils',
      keysSettings: 'Paramètres',
      keysCustom: 'Personnalisées',
      mcp: 'MCP',
      archivedChats: 'Conversations archivées',
      sessions: 'Sessions',
      usage: 'Utilisation',
      system: 'Système',
      backup: 'Sauvegarde et transfert',
      backupOnly: 'Sauvegarde',
      about: 'À propos',
      billing: 'Facturation',
      notifications: 'Notifications',
      vault: 'Mots de passe et identifiants'
    },
    plugins: {
      title: 'Plugins du desktop',
      openFolder: 'Ouvrir le dossier des plugins Desktop',
      rescan: 'Re-analyser',
      reveal: 'Afficher dans le gestionnaire de fichiers',
      failed: 'échec',
      kinds: {
        bundled: 'intégré',
        disk: 'sur le disque',
        runtime: "à l'exécution"
      },
      installModal: {
        runInBackground: 'Exécuter en arrière-plan',
        installFromGit: 'Installer depuis Git',
        reviewRepository: 'Examiner le dépôt',
        repoPlaceholder: 'https://github.com/proprietaire/depot',
        title: 'Installer le plugin',
        description: "Vérifiez le contenu de ce dépôt avant d'installer quoi que ce soit.",
        repoLabel: 'Dépôt',
        includesHeading: 'Ce paquet comprend',
        agentLabel: "Plugin de l'agent",
        desktopLabel: 'Interface Desktop',
        profileLabel: 'Installer pour le profil',
        agentTargetLocal: (profile, dir) => `Installe dans le backend ${profile} (${dir})`,
        agentTargetRemote: profile => `S'installe dans le backend ${profile} connecté`,
        toolsConnected: n => (n === 1 ? '1 outil connecté' : `${n} outils connectés`),
        skillsReady: names => (names.length === 1 ? `skill ${names[0]} prêt` : `${names.length} skills prêts`),
        nextChat: "d'autres outils disponibles dans votre prochaine conversation",
        serverNotConnected: (server, reason) =>
          `Le serveur MCP ${server} n'est pas connecté${reason ? ` : ${reason}` : '.'}`,
        missingEnvAction: 'Le configurer',
        alreadyInstalled: name => `${name} est déjà installé.`,
        desktopTarget: "S'installe dans le dossier local desktop-plugins de cette application",
        desktopTargetFromPackage:
          'Chargé dans cette application depuis le paquet ci-dessus — identique pour tous les profils',
        desktopOnlyNote: "Les paquets réservés au Desktop n'installent aucun plugin dans le backend.",
        insecureWarning:
          'Cette URL utilise un protocole non sécurisé ou local. Préférez https:// ou git@ en production.',
        securityIntro:
          'Installez uniquement des sources de confiance — consultez le dépôt ci-dessous pour vérifier ce qui sera ajouté.',
        sourceHeading: 'Code source',
        viewRepository: 'Voir le dépôt',
        viewPluginFiles: 'Voir les fichiers du plugin',
        enableAgent: "Activer le plugin de l'agent après l'installation",
        forceReinstall: 'Forcer la réinstallation (remplacer la version existante)',
        pinToCommit: 'Épingler à un commit (facultatif)',
        pinToCommitPlaceholder: 'SHA complet du commit sur 40 caractères',
        pinToCommitHint:
          "Toute personne installant ce SHA obtient le même code ; le plugin refusera ensuite les mises à jour jusqu'à un nouvel épinglage. Laissez vide pour utiliser le dernier commit.",
        pinToCommitInvalid:
          'Le SHA doit contenir exactement 40 caractères (les branches et tags ne sont pas acceptés).',
        install: 'Installer',
        installing: 'Installation…',
        probing: 'Inspection du dépôt…',
        probeUnavailable: "L'inspection du plugin n'est pas disponible dans cet environnement.",
        desktopUnavailable: "L'installation du plugin Desktop n'est pas disponible dans cet environnement.",
        selectComponent: 'Sélectionnez au moins un composant à installer.',
        agentSuccess: name => `Plugin de l'agent ${name} installé`,
        desktopSuccess: name => `Plugin Desktop ${name} installé`,
        agentFailed: "Échec de l'installation du plugin de l'agent",
        installUncertain:
          "Hermes n'attend plus le résultat de l'installation, mais le plugin est peut-être encore en cours d'installation. Fermez cette fenêtre et actualisez la liste des plugins avant de relancer l'installation.",
        desktopFailed: "Échec de l'installation du plugin Desktop",
        missingEnv: (name, vars) =>
          `${name} est installé, mais a besoin d'une clé pour fonctionner : ${vars}. Ajoutez-la maintenant, sinon les outils du plugin échoueront.`,
        verified: 'Vérifié',
        unverified: 'Non vérifié',
        reviewedByNous: 'Examiné par Nous.',
        installsAndEnables: profile => `S’installe pour ${profile} et s’active tout de suite.`,
        installsOnly: profile => `S’installe pour ${profile}.`,
        advanced: 'Avancé',
        versionLabel: 'Version',
        reviewedPin: sha => (sha ? `Pin examiné ${sha}` : 'Pin examiné'),
        latestCommit: 'Dernier commit',
        sourceMoved: sha =>
          sha
            ? `Le dépôt a changé depuis votre examen. Examinez la nouvelle version (commit ${sha}) avant de l'installer.`
            : 'Le dépôt a changé depuis votre examen. Lecture de la nouvelle version…',
        legacyBackendConfirm:
          "Ce backend est plus ancien que cette application : il ne peut pas garantir que la version examinée est celle qui sera installée. Si le dépôt a changé depuis, c'est la version plus récente qui s'installe. Mettez à jour le backend pour obtenir cette garantie.",
        installAnyway: 'Installer quand même',
        partialInstall: sha =>
          sha
            ? `Le plugin n'est installé qu'en partie : la partie agent est installée au commit ${sha}, mais la partie bureau n'a pas pu suivre car le dépôt a changé depuis votre examen. Activez Forcer la réinstallation dans Avancé pour remplacer les deux parties par la version affichée, ou annulez pour ne garder que la partie agent.`
            : "Le plugin n'est installé qu'en partie : la partie agent est installée, mais la partie bureau n'a pas pu suivre car le dépôt a changé depuis votre examen. Activez Forcer la réinstallation dans Avancé pour remplacer les deux parties par la version affichée, ou annulez pour ne garder que la partie agent.",
        nothingToInstall: 'Ce paquet n’a rien à installer ici.'
      }
    },
    vault: {
      title: 'Mots de passe et identifiants',
      blurb:
        "Demandez à l'agent de se connecter à un site : il vous demandera l'identifiant la première fois, puis pourra le réutiliser. Les mots de passe sont chiffrés sur cet ordinateur et remplis directement dans la page ; le modèle ne les voit jamais.",
      count: n => `${n} enregistré${n === 1 ? '' : 's'}`,
      loadFailed: 'Impossible de charger les éléments du coffre',
      empty: 'Aucun élément enregistré',
      emptyDesc:
        "Vous n'avez rien à ajouter à l'avance. Demandez à l'agent de se connecter à un site et il vous demandera l'identifiant au moment voulu.",
      add: 'Ajouter',
      addTitle: 'Ajouter un identifiant, une carte ou une adresse',
      addDescription: "Enregistré chiffré sur cet ordinateur. L'agent ne voit jamais le mot de passe.",
      added: 'Enregistré.',
      adding: 'Enregistrement…',
      addConfirm: 'Enregistrer',
      kindField: 'Type',
      kinds: {
        login: 'Identifiant',
        payment: 'Carte bancaire',
        address: 'Adresse'
      },
      labelField: 'Libellé',
      labelPlaceholder: 'par ex. compte GitHub professionnel',
      labelRequired: 'Un libellé est requis.',
      originField: 'Origine du site',
      originPlaceholder: 'https://github.com',
      originPlaceholderCheckout: 'https://shop.example.com',
      originInvalid: 'Saisissez une URL valide, par exemple https://exemple.fr.',
      identifierTypeField: "Type d'identifiant",
      identifierTypes: {
        email: 'E-mail',
        phone: 'Téléphone',
        username: "Nom d'utilisateur"
      },
      identifierField: 'Identifiant',
      identifierShown: identifier => identifier,
      passwordField: 'Mot de passe',
      loginFieldsRequired: "L'identifiant et le mot de passe sont requis.",
      cardNumberField: 'Numéro de carte',
      cardNameField: 'Nom sur la carte',
      expMonthField: "Mois d'expiration",
      expYearField: "Année d'expiration",
      cvcField: 'CVC',
      postalField: 'Code postal',
      addressLine1Field: 'Adresse ligne 1',
      addressLine2Field: 'Adresse ligne 2',
      cityField: 'Ville',
      stateField: 'État / région',
      countryField: 'Pays',
      optional: '(facultatif)',
      createdOn: date => `Ajouté ${date}`,
      deleteAction: "Supprimer l'élément enregistré",
      editAction: "Modifier l'élément enregistré",
      editTitle: "Modifier l'élément enregistré",
      editDescription:
        'Les secrets enregistrés ne sont plus jamais affichés. Laissez un champ secret vide pour conserver sa valeur enregistrée.',
      editConfirm: 'Enregistrer les modifications',
      saving: 'Enregistrement…',
      updated: 'Élément enregistré mis à jour',
      keepSecretPlaceholder: 'Laisser vide pour conserver',
      editOutdated: 'Cet élément a changé. Fermez-le et rouvrez-le pour modifier la dernière version.',
      editUnsupported:
        'Cette version de Hermes ne peut pas encore modifier les éléments enregistrés. Mettez Hermes à jour, ou supprimez cet élément et ajoutez-le de nouveau.',
      otpField: "Clé d'authentificateur",
      otpPlaceholder: 'Secret Base32 ou lien otpauth://',
      otpHint:
        "La « clé d'installation » que le site affiche lorsque vous activez 2FA. Avec elle enregistrée, Hermes génère lui-même les codes.",
      twoFactorBadge: '2FA auto',
      deleteTitle: 'Supprimer cet élément ?',
      deleteDescription: label => `« ${label} » sera supprimé définitivement.`,
      deleteConfirm: 'Supprimer',
      sources: {
        title: 'Gestionnaires de mots de passe',
        blurb:
          "Les gestionnaires de mots de passe installés sont repérés automatiquement. L'agent vous demande de déverrouiller l'un la première fois qu'il en a besoin (une fois par session) ; seul un jeton de session reste en mémoire, et l'agent ne voit jamais votre mot de passe principal ou aucun identifiant.",
        toggleFailed: 'Impossible de mettre à jour le gestionnaire de mots de passe',
        notInstalled: name =>
          `Non détecté. Installez l’outil en ligne de commande ${name} et connectez-vous ; Hermes le repère automatiquement.`,
        disabledDesc: 'Détecté mais désactivé pour Hermes.',
        lockedDesc:
          "Détecté. L'agent vous demandera de le déverrouiller lorsqu'il en a besoin, ou déverrouillez maintenant.",
        unlockedDesc:
          'Reste déverrouillé jusqu’à ce que vous sélectionniez Verrouiller ou que Hermes s’arrête. Les tâches planifiées et les discussions conservent ainsi leur accès. Les sessions interactives de 1Password peuvent expirer plus tôt.',
        statusLocked: 'Verrouillé',
        statusNotDetected: 'Non détecté',
        statusOff: 'Désactivé',
        statusUnlocked: 'Déverrouillé',
        unlock: 'Déverrouiller',
        unlocking: 'Déverrouillage…',
        lock: 'Verrouiller',
        unlocked: name => `${name} est déverrouillé pour cette session.`,
        unlockTitle: name => `Déverrouiller ${name}`,
        unlockDescription:
          "Entrez votre mot de passe principal. Il est transmis au gestionnaire de mots de passe sur cette machine et jeté — il n'est jamais stocké, enregistré, ni montré à l'agent.",
        masterPasswordPlaceholder: 'Mot de passe principal'
      }
    },
    notifications: frNotifications,
    sections: {
      model: 'Modèle',
      chat: 'Conversation',
      appearance: 'Apparence',
      workspace: 'Espace de travail',
      safety: 'Sécurité',
      memory: 'Mémoire et contexte',
      voice: 'Voix',
      advanced: 'Avancé'
    },
    searchPlaceholder: {
      about: 'À propos de Hermes Desktop',
      config: 'Rechercher dans les paramètres...',
      gateway: 'Connexion au gateway...',
      keys: 'Rechercher des clés API...',
      mcp: 'Rechercher des serveurs MCP...',
      sessions: 'Rechercher des sessions archivées...'
    },
    modeOptions: {
      light: {
        label: 'Clair',
        description: 'Surfaces lumineuses'
      },
      dark: {
        label: 'Sombre',
        description: 'Espace de travail sans éblouissement'
      },
      system: {
        label: 'Automatique',
        description: "Suivre l'apparence du système"
      }
    },
    appearance: {
      redesign: {
        toolViewTitle: "Appels d'outils",
        toolViewDesc:
          'Le mode Simple masque les charges utiles brutes des outils ; le mode Technique affiche les entrées/sorties complètes.',
        product: 'Simple',
        introSplashTitle: "Écran d'accueil",
        embedsTitle: 'Aperçus des liens'
      },
      chatTextScaleTitle: 'Taille du texte du chat',
      chatTextScaleDesc:
        'Ajuste le texte des conversations et de la saisie par rapport à l’échelle de l’interface. Les barres latérales et les contrôles gardent leur taille.',
      title: 'Apparence',
      intro:
        'Exclusif au desktop. Le mode contrôle la luminosité ; le thème contrôle la palette et le chrome de la conversation.',
      colorMode: 'Mode couleur',
      colorModeDesc: 'Choisissez un mode fixe ou laissez Hermes suivre le paramètre système.',
      toolViewTitle: "Affichage des appels d'outil",
      toolViewDesc:
        'Le mode Produit masque les charges utiles brutes ; le mode Technique affiche les entrées/sorties complètes.',
      hideCodeDiffsTitle: 'Masquer les diffs de code',
      hideCodeDiffsDesc:
        'Afficher les modifications de fichiers sous forme de lignes d’outil avec le nombre de lignes ajoutées/supprimées, sans le code.',
      hideThreadTimelineTitle: 'Masquer les barres de chronologie',
      hideThreadTimelineDesc: 'Masquer les barres de navigation le long du bord droit de chaque conversation.',
      reasoningCollapsedTitle: 'Réduire le raisonnement par défaut',
      reasoningCollapsedDesc:
        "Conserver le raisonnement diffusé en continu sans le développer tant que vous ne l'ouvrez pas.",
      turnWorkFoldTitle: 'Réduire les tours terminés en une ligne',
      turnWorkFoldDesc:
        'Quand un tour se termine, ses lignes d’outils et les notes entre elles sont regroupées en une seule ligne « A travaillé ». Désactivez cette option pour garder le journal du travail dans la conversation.',
      uiScaleTitle: "Échelle de l'interface",
      uiScaleDesc: (percent: number) =>
        `Redimensionne le texte et les contrôles dans toute l'application. Cmd/Ctrl avec +, - et 0 fonctionne aussi. Actuel : ${percent}%.`,
      sessionDensityTitle: 'Densité de la liste des sessions',
      sessionDensityDesc:
        'Choisissez la quantité de contexte affichée sous les titres de session dans la barre latérale.',
      sessionDensityCompact: 'Compacte',
      sessionDensityComfortable: 'Confortable',
      sessionDensityDetailed: 'Détaillée',
      tabStripTitle: "Barre d'onglets",
      tabStripDesc:
        "Affiche les onglets au-dessus d'une zone. Le mode automatique les masque lorsqu'une zone ne contient qu'un seul panneau.",
      tabStripAuto: 'Automatique',
      tabStripAlways: 'Toujours',
      tabStripNever: 'Jamais',
      appActionsTitle: "Actions de l'application",
      appActionsDesc:
        'Choisissez le côté de la barre de titre où placer Paramètres, Disposition et HUD. Le côté droit laisse de la place aux onglets à gauche.',
      appActionsLeft: 'À gauche',
      appActionsRight: 'À droite',
      terminalFontTitle: 'Police du terminal',
      terminalFontDesc:
        'Choisissez une police installée pour les terminaux Desktop. Les Nerd Fonts affichent correctement Powerlevel10k et les icônes du shell ; laissez vide pour utiliser JetBrains Mono intégré.',
      terminalFontPlaceholder: 'MesloLGS NF ou une pile de polices CSS',
      terminalFontPreview: 'Aperçu des glyphes',
      terminalFontReset: 'Utiliser la valeur par défaut',
      chatFontTitle: 'Police de la conversation',
      chatFontDesc:
        "Choisissez une police installée pour la conversation et le reste de l'application. Pratique pour des polices plus lisibles comme OpenDyslexic ; laissez vide pour utiliser celle du thème.",
      chatFontPlaceholder: 'OpenDyslexic ou une pile de polices CSS',
      chatFontPreview: 'Aperçu',
      chatFontSample: 'Portez ce vieux whisky au juge blond qui fume. 0123456789',
      chatFontReset: 'Utiliser la police du thème',
      translucencyTitle: 'Translucidité de la fenêtre',
      translucencyDesc: 'Voir votre bureau à travers toute la fenêtre. macOS et Windows uniquement.',
      translucencyGlassDesc:
        'Verre mat : le bureau reste visible à travers un flou uniforme tandis que le texte demeure net. macOS uniquement.',
      translucencyModeClear: 'Transparent',
      translucencyModeGlass: 'Verre',
      translucencyTintTitle: 'Teinte',
      translucencyFadeTitle: 'Atténuation',
      translucencyFrostTitle: 'Givre',
      translucencyFrost: {
        'under-window': 'Profond',
        popover: 'Doux',
        titlebar: 'Clair',
        header: 'Éclat'
      },
      translucencyScopeTitle: 'Zone',
      translucencyScope: {
        window: 'Fenêtre entière',
        sidebar: 'Barre latérale uniquement'
      },
      backdropTitle: 'Arrière-plan de la conversation',
      backdropDesc: "L'image de statue discrète derrière la conversation.",
      edgeHoverRevealTitle: 'Afficher les barres latérales masquées au survol du bord',
      edgeHoverRevealDesc: "Survoler le bord de la fenêtre fait glisser la barre latérale ou le panneau de fichiers masqué. Désactivé, ils restent fermés jusqu'au bouton ou au raccourci.",
      composerAutopredictTitle: 'Suggestions du champ de saisie',
      composerAutopredictDesc:
        "Affiche pendant la saisie des complétions en texte fantôme issues de prompts précédents et des suggestions de prochain message.",
      userBubbleTitle: 'Bulle des messages',
      userBubbleDesc: 'Transparence de vos messages : fond opaque à 0 ; seul le contour reste visible à 100.',
      textDirectionTitle: 'Sens du texte',
      textDirectionDesc:
        "Sens d'écriture des messages et du champ de saisie. Auto suit la première lettre de chaque paragraphe ; choisissez un sens quand un texte mixte s'aligne mal. Le code reste toujours de gauche à droite.",
      textDirection: { auto: 'Auto', rtl: 'De droite à gauche', ltr: 'De gauche à droite' },
      introSplashTitle: "Écran d'accueil",
      introSplashDesc: "Le logo et l'invite affichés dans une conversation vide.",
      modelPricingTitle: 'Tarifs des modèles',
      modelPricingDesc:
        "Affiche les prix d'entrée, de sortie et de lecture du cache par million de jetons dans le sélecteur de modèle.",
      reactionsTitle: 'Réactions aux messages',
      reactionsDesc: 'Réactions emoji façon iMessage — réagissez aux messages, et Hermes peut réagir aux vôtres.',
      tipsTitle: "Astuces dans l'application",
      tipsDesc:
        "Une petite bulle désigne occasionnellement une partie de l'application lorsque vous êtes inactif ou lorsque Hermes peut vous aider. Fermer une astuce la masque définitivement.",
      tipsReset: (count: number) =>
        `Réafficher ${count} astuce${count === 1 ? '' : 's'} fermée${count === 1 ? '' : 's'}`,
      toursTitle: 'Visites guidées',
      toursDesc:
        "Laissez Hermes vous guider dans l'application en assombrissant l'écran et en mettant chaque étape en évidence.",
      composerPopoutTitle: 'Détacher la zone de saisie',
      composerPopoutDesc:
        'Permet de faire glisser la zone de saisie hors de son emplacement. Désactivé, elle reste ancrée en bas.',
      fileBrowserTitle: 'Navigateur de fichiers',
      fileBrowserDesc:
        "Affiche le navigateur de fichiers à côté du chat lorsqu'un espace de travail est ouvert. Le bouton de la barre de titre modifie aussi ce réglage.",
      vibeHeartsTitle: "Cœurs d'ambiance",
      vibeHeartsDesc:
        "Des cœurs flottants apparaissent lorsque vous dites merci, « je t'aime », « good bot » ou envoyez un cœur. Cette option est indépendante des réactions aux messages ci-dessus.",
      embedsTitle: 'Intégrations en ligne',
      embedsDesc:
        "Les aperçus enrichis se chargent depuis des sites tiers (YouTube, X, …). Demander affiche un espace réservé jusqu'à ce que vous autorisiez chacun ; Toujours les charge automatiquement ; Désactivé conserve les liens simples.",
      embedsAsk: 'Demander',
      embedsAlways: 'Toujours',
      embedsOff: 'Désactivé',
      embedsReset: (count: number) =>
        `Réinitialiser ${count} ${count === 1 ? 'service autorisé' : 'services autorisés'}`,
      resumeLastSessionTitle: 'Rouvrir la dernière conversation au lancement',
      resumeLastSessionDesc:
        "Lorsque cette option est activée, l'application rouvre votre conversation la plus récente après un démarrage à froid. Désactivez-la pour toujours commencer par une nouvelle conversation.",
      product: 'Produit',
      productDesc: 'Activité des outils lisible avec des résumés concis.',
      technical: 'Technique',
      technicalDesc: 'Inclure les arguments/résultats bruts des outils et les détails de bas niveau.',
      themeTitle: 'Thème',
      themeDesc: "Palettes desktop uniquement. Le mode sélectionné s'applique par-dessus.",
      themeSearchPlaceholder: 'Rechercher dans vos thèmes ou sur le Marketplace VS Code…',
      themeProfileNote: profile => `Enregistré pour le profil ${profile} — chaque profil conserve son propre thème.`,
      installTitle: 'Installer depuis VS Code',
      installDesc:
        "Collez un identifiant d'extension Marketplace (ex. dracula-theme.theme-dracula) pour convertir son thème de couleur en palette desktop.",
      installPlaceholder: 'éditeur.extension',
      installButton: 'Installer',
      installing: 'Installation…',
      installError: "Impossible d'installer ce thème.",
      installed: name => `« ${name} » installé.`,
      removeTheme: 'Supprimer le thème',
      importedBadge: 'Importé',
      pet: {
        title: 'Animal de compagnie',
        intro:
          "Adoptez une mascotte petdex animée qui flotte au-dessus de l'application et réagit aux actions de Hermes — court pendant l'exécution des outils, fête les réussites, boude les erreurs.",
        restartHint:
          "Les animaux de compagnie nécessitent un redémarrage rapide — l'application en cours a démarré avant l'ajout de cette fonctionnalité. Fermez et rouvrez Hermes, puis revenez ici.",
        scaleTitle: 'Taille',
        scaleDesc: "Redimensionnez la mascotte flottante. S'applique partout instantanément.",
        roamTitle: 'Errer',
        roamDesc: "Laissez l'animal errer dans la fenêtre pendant les moments d'inactivité.",
        chooseTitle: 'Choisir un animal',
        chooseDesc: "Le choisir l'installe (si nécessaire) et l'active.",
        searchPlaceholder: 'Rechercher des animaux…',
        unreachable: "Impossible d'atteindre la galerie petdex. Vérifiez votre connexion et rouvrez cette page.",
        noMatch: query => `Aucun animal ne correspond à « ${query} ».`,
        installedTag: 'installé',
        generatedTag: 'Généré',
        countCapped: (cap, total) => `Affichage de ${cap} sur ${total} — tapez pour affiner.`,
        count: n => `${n} animal${n === 1 ? '' : 's'}.`,
        uninstall: name => `Désinstaller ${name}`,
        delete: name => `Supprimer ${name}`,
        deleteTitle: name => `Supprimer ${name} ?`,
        deleteBody: "Cela supprime définitivement l'animal — il ne peut pas être réinstallé.",
        deleteConfirm: 'Supprimer',
        rename: name => `Renommer ${name}`,
        renameTitle: "Renommer l'animal",
        renamePlaceholder: 'Nommez votre animal',
        renameSave: 'Enregistrer',
        exportPet: name => `Exporter ${name}`,
        adoptFailed: slug => `Impossible d'adopter ${slug}`,
        uninstallFailed: slug => `Impossible de désinstaller ${slug}`,
        renameFailed: slug => `Impossible de renommer ${slug}`,
        exportFailed: slug => `Impossible d'exporter ${slug}`,
        noneAvailable: 'Aucun animal disponible pour le moment.',
        turnOnFailed: "Impossible d'activer l'animal.",
        turnOffFailed: "Impossible de désactiver l'animal."
      }
    },
    fieldLabels: defineFieldCopy({
      'voice.clientDirect': 'Appeler directement les fournisseurs vocaux',
      'stt.streaming': 'Transcription en direct',
      'stt.openai.streamingModel': 'Modèle de transcription en direct OpenAI',
      'stt.xai.model': 'Modèle STT xAI',
      'stt.deepinfra.model': 'Modèle STT DeepInfra',
      model: 'Modèle par défaut',
      modelContextLength: 'Fenêtre de contexte du modèle principal (forçage)',
      fallbackProviders: 'Modèles de secours',
      toolsets: "Ensembles d'outils activés",
      timezone: 'Fuseau horaire',
      display: {
        personality: 'Personnalité',
        showReasoning: 'Blocs de raisonnement'
      },
      desktop: {
        repoScanEnabled: 'Découverte automatique de dépôts',
        repoScanRoots: 'Racines de découverte de dépôts',
        repoScanExcludePaths: 'Chemins de dépôt exclus'
      },
      agent: {
        maxTurns: "Étapes max. de l'agent",
        imageInputMode: "Pièces jointes d'image",
        apiMaxRetries: 'Nouveaux essais API',
        serviceTier: 'Niveau de service',
        toolUseEnforcement: "Contrôle de l'utilisation des outils"
      },
      terminal: {
        cwd: 'Répertoire de travail',
        backend: "Backend d'exécution",
        timeout: "Délai d'expiration de la commande",
        persistentShell: 'Shell persistant',
        envPassthrough: "Transmission de l'environnement",
        dockerImage: 'Image Docker',
        singularityImage: 'Image Singularity',
        modalImage: 'Image Modal',
        daytonaImage: 'Image Daytona'
      },
      fileReadMaxChars: 'Limite de lecture de fichier',
      toolOutput: {
        maxBytes: 'Limite de sortie du terminal',
        maxLines: 'Limite de pagination de fichier',
        maxLineLength: 'Limite de longueur de ligne'
      },
      codeExecution: { mode: "Mode d'exécution du code" },
      approvals: {
        mode: "Mode d'approbation",
        timeout: "Délai d'expiration de l'approbation",
        mcpReloadConfirm: 'Confirmer les rechargements MCP'
      },
      commandAllowlist: "Liste d'autorisation des commandes",
      security: {
        redactSecrets: 'Masquer les secrets',
        allowPrivateUrls: 'Autoriser les adresses web privées'
      },
      browser: {
        allowPrivateUrls: 'Adresses web privées du navigateur',
        autoLocalForPrivateUrls: 'Navigateur local pour les adresses web privées',
        useRealProfile: 'Utiliser mon vrai profil de navigateur'
      },
      checkpoints: {
        enabled: 'Points de contrôle de fichiers',
        maxSnapshots: 'Limite de points de contrôle'
      },
      voice: {
        instructions: 'Instructions vocales',
        conciseResponses: 'Réponses parlées courtes',
        maxRecordingSeconds: "Durée maximale d'enregistrement",
        autoTts: 'Lire les réponses à haute voix',
        voiceChatMode: 'Type d’appel',
        gptLive: {
          model: 'Modèle GPT-Live',
          voice: 'Voix GPT-Live',
          instructions: 'Personnalité GPT-Live'
        },
        greeting: 'Saluer à la connexion',
        grokLive: {
          model: 'Modèle Grok Voice',
          voice: 'Voix Grok Voice',
          instructions: 'Persona Grok Voice'
        },
        elevenlabsLive: {
          model: 'Modèle ElevenLabs Realtime',
          voice: 'Voix ElevenLabs Realtime',
          instructions: 'Persona ElevenLabs Realtime'
        },
        geminiLive: {
          model: 'Modèle Gemini Live',
          voice: 'Voix Gemini Live',
          instructions: 'Personnalité Gemini Live',
          googleSearch: 'Recherche Google Gemini Live',
          turnDetection: 'Détection des tours Gemini Live'
        }
      },
      stt: {
        language: 'Langue parlée',
        enabled: 'Reconnaissance vocale',
        echoTranscripts: 'Réémettre les transcriptions',
        provider: 'Fournisseur de reconnaissance vocale',
        local: {
          model: 'Modèle de transcription local',
          language: 'Langue de transcription'
        },
        openai: {
          model: 'Modèle STT OpenAI'
        },
        groq: {
          model: 'Modèle STT Groq'
        },
        mistral: {
          model: 'Modèle STT Mistral'
        },
        elevenlabs: {
          modelId: 'Modèle STT ElevenLabs',
          languageCode: 'Langue ElevenLabs',
          tagAudioEvents: 'Étiqueter les événements audio',
          diarize: 'Diarisation des locuteurs'
        }
      },
      tts: {
        provider: 'Fournisseur de synthèse vocale',
        edge: {
          voice: 'Voix Edge'
        },
        openai: {
          model: 'Modèle TTS OpenAI',
          voice: 'Voix OpenAI'
        },
        elevenlabs: {
          voiceId: 'Voix ElevenLabs',
          modelId: 'Modèle ElevenLabs'
        },
        xai: {
          voiceId: 'Voix xAI (Grok)',
          language: 'Langue xAI',
          speed: 'Vitesse de lecture xAI',
          autoSpeechTags: 'Étiquettes vocales automatiques xAI',
          optimizeStreamingLatency: 'Optimisation de la latence streaming xAI',
          sampleRate: "Fréquence d'échantillonnage xAI",
          bitRate: 'Débit binaire xAI'
        },
        minimax: {
          model: 'Modèle TTS MiniMax',
          voiceId: 'Voix MiniMax'
        },
        mistral: {
          model: 'Modèle TTS Mistral',
          voiceId: 'Voix Mistral'
        },
        gemini: {
          model: 'Modèle TTS Gemini',
          voice: 'Voix Gemini'
        },
        neutts: {
          model: 'Modèle NeuTTS',
          device: 'Appareil NeuTTS'
        },
        kittentts: {
          model: 'Modèle KittenTTS',
          voice: 'Voix KittenTTS'
        },
        piper: {
          voice: 'Voix Piper'
        },
        deepinfra: {
          model: 'Modèle TTS DeepInfra',
          voice: 'Voix DeepInfra'
        }
      },
      memory: {
        memoryEnabled: 'Mémoire persistante',
        userProfileEnabled: 'Profil utilisateur',
        memoryCharLimit: 'Budget mémoire',
        userCharLimit: 'Budget profil',
        provider: 'Fournisseur de mémoire'
      },
      context: {
        engine: 'Moteur de contexte'
      },
      compression: {
        enabled: 'Auto-compression',
        threshold: 'Seuil de compression',
        codexGpt55Autoraise: 'Relèvement automatique de la compression Codex',
        targetRatio: 'Objectif de compression',
        protectLastN: 'Messages récents protégés'
      },
      auxiliary: {
        compression: {
          timeout: 'Délai du modèle de compression (s)'
        }
      },
      delegation: {
        model: 'Modèle sous-agent',
        provider: 'Fournisseur sous-agent',
        maxIterations: 'Limite de tours sous-agent',
        maxConcurrentChildren: 'Sous-agents parallèles',
        childTimeoutSeconds: 'Délai sous-agent',
        reasoningEffort: 'Intensité du raisonnement sous-agent'
      },
      updates: {
        nonInteractiveLocalChanges: 'Modifications locales à la mise à jour intégrée'
      }
    }),
    fieldDescriptions: defineFieldCopy({
      'voice.clientDirect':
        'Quand cette app est connectée à une machine distante, elle appelle elle-même les fournisseurs de reconnaissance et de synthèse vocale avec les réglages et la clé de cette machine, au lieu de faire transiter l’audio par elle. Désactivé : tout l’audio passe par la machine.',
      'stt.streaming':
        'Affiche le texte pendant que vous parlez (OpenAI, xAI, ElevenLabs). En cas d’échec, l’enregistrement est utilisé.',
      model: 'Utilisé pour les nouvelles conversations sauf si vous choisissez un autre modèle dans le compositeur.',
      modelContextLength:
        'Remplace la fenêtre de contexte détectée du modèle de conversation PRINCIPAL uniquement (en jetons). Laissez 0 pour utiliser la valeur détectée du modèle sélectionné. N’affecte pas les modèles auxiliaires/MoA.',
      fallbackProviders: 'Entrées fournisseur:modèle de secours à essayer si le modèle par défaut échoue.',
      display: {
        personality: "Style par défaut de l'assistant pour les nouvelles sessions.",
        showReasoning: 'Afficher les sections de raisonnement quand le backend les fournit.'
      },
      desktop: {
        repoScanEnabled: 'Analyser les dossiers locaux à la recherche de dépôts Git à afficher dans Projets.',
        repoScanRoots: 'Dossiers à analyser. Laissez vide pour analyser votre répertoire personnel.',
        repoScanExcludePaths: 'Dossiers et leurs descendants à ignorer lors de la découverte de dépôts.'
      },
      timezone: 'Identifiant de fuseau horaire IANA. Si vide, utilise le fuseau horaire du système.',
      browser: {
        useRealProfile:
          'La navigation locale utilise vos vraies connexions. Hermes copie le profil de votre navigateur par défaut (cookies, connexions, préférences) dans un instantané géré et le pilote avec son Chromium intégré — votre profil actif n’est jamais ouvert directement, et la copie est actualisée à chaque exécution. Permet aussi à l’agent d’ouvrir sur demande une session locale avec votre vrai profil, même si un backend de navigateur cloud est configuré. Seuls les navigateurs Chromium (Chrome, Edge, Brave, Brave Origin, Chromium) sont pris en charge ; un navigateur par défaut non Chromium échoue avec un message clair. Désactivé par défaut.'
      },
      agent: {
        imageInputMode: 'Contrôle la façon dont les pièces jointes image sont envoyées au modèle.',
        maxTurns: "Limite supérieure de tours d'appel d'outils avant que Hermes n'arrête une exécution."
      },
      terminal: {
        cwd: 'Dossier de projet par défaut pour les outils et le terminal.',
        persistentShell: "Conserve l'état du shell entre les commandes lorsque le backend le permet.",
        envPassthrough: "Variables d'environnement à transmettre à l'exécution des outils.",
        dockerImage: "Image de conteneur utilisée lorsque le backend d'exécution est Docker.",
        singularityImage: "Image utilisée lorsque le backend d'exécution est Singularity.",
        modalImage: "Image utilisée lorsque le backend d'exécution est Modal.",
        daytonaImage: "Image utilisée lorsque le backend d'exécution est Daytona."
      },
      codeExecution: {
        mode: "Degré de restriction de l'exécution du code au projet actuel."
      },
      fileReadMaxChars: 'Nombre maximal de caractères que Hermes peut lire dans une demande de fichier.',
      approvals: {
        mode: 'Comment Hermes gère les commandes nécessitant une approbation explicite.',
        timeout: "Durée d'attente des invites d'approbation avant expiration."
      },
      security: {
        redactSecrets: "Masque les secrets détectés du contenu visible par le modèle lorsque c'est possible."
      },
      checkpoints: {
        enabled: 'Créer des instantanés de restauration avant les modifications de fichiers.'
      },
      memory: {
        memoryEnabled: 'Sauvegarder des mémoires durables pouvant aider les sessions futures.',
        userProfileEnabled: 'Maintenir un profil compact des préférences utilisateur.',
        memoryCharLimit: 'Ce que Hermes note sur son travail et votre environnement. Compté en caractères.',
        userCharLimit: 'Ce que Hermes sait de vous. Compté en caractères.'
      },
      context: {
        engine: 'Stratégie pour gérer les longues conversations proches de la limite de contexte.'
      },
      compression: {
        enabled: 'Résumer le contexte ancien quand les conversations grossissent.',
        codexGpt55Autoraise: 'Relever la compression à 85 % pour les modèles ChatGPT Codex OAuth pris en charge.'
      },
      auxiliary: {
        compression: {
          timeout:
            'Secondes d’attente du modèle de compression auxiliaire par appel (120 par défaut). Augmentez pour les modèles locaux lents.'
        }
      },
      voice: {
        instructions: 'Comment Hermes doit vous parler dans chaque conversation vocale, avec vos propres mots (langue, niveau de détail, prononciation). Envoyées avec chaque tour parlé et ajoutées à la personnalité GPT-Live ; les messages tapés ne les voient jamais.',
        conciseResponses: 'Demande quelques phrases courtes et faciles à dire (sans tableaux ni blocs de code) quand la réponse sera lue à voix haute. Désactivez pour traiter la dictée comme une saisie au clavier.',
        autoTts: "Lit automatiquement les réponses de l'assistant à voix haute.",
        voiceChatMode:
          'chained : reconnaissance vocale → Hermes → synthèse vocale avec les fournisseurs ci-dessous. gpt-live : un modèle vocal OpenAI full-duplex écoute et parle, et confie chaque vraie demande à Hermes — le modèle que vous avez sélectionné répond avec l’ensemble des outils. Fonctionne avec votre connexion ChatGPT ou une clé API OpenAI (avec la clé, la couche vocale est facturée 0,05 $ par minute) ; les comptes ci-dessous choisissent lequel. En mode Auto, gpt-live utilise d’abord la connexion, puis la clé, et en dernier vos crédits Nous (compte Nous avec accès payant, facturés à la seconde), y compris quand les autres ne peuvent pas prendre l’appel.',
        gptLive: {
          model:
            'Modèle vocal en direct d’OpenAI. Laissez vide pour utiliser gpt-live-1.2 avec les crédits Nous et gpt-live-1.1 avec une clé API OpenAI ; une connexion ChatGPT utilise toujours son propre modèle. gpt-live-1 est obsolète.',
          voice: 'Voix du mode GPT-Live. Les identifiants de voix personnalisés sont acceptés.',
          instructions:
            'Phrases supplémentaires pour la personnalité vocale en direct (ton, rythme, langue). Hermes conserve son propre prompt système.'
        },
        greeting: 'La voix en direct dit un bref bonjour (« Salut, que puis-je faire ? ») dès qu’un appel est connecté.',
        grokLive: {
          model: 'Modèle vocal temps réel de xAI utilisé pour le chat vocal en duplex intégral.',
          voice: 'Voix pour le mode Grok Voice.',
          instructions: 'Phrases supplémentaires pour la persona Grok Voice (ton, rythme, langue). Hermes conserve son propre prompt système.'
        },
        elevenlabsLive: {
          model: 'Modèle ElevenLabs Realtime : Mini est le plus rapide et le moins cher, Max réfléchit avant de répondre.',
          voice: 'Voix du mode ElevenLabs Realtime (un nom de voix ElevenLabs Realtime).',
          instructions: 'Phrases supplémentaires pour la persona vocale ElevenLabs (ton, rythme, langue). Hermes conserve son propre prompt système.'
        },
        geminiLive: {
          model: 'Modèle audio natif Gemini Live utilisé pour la conversation vocale en duplex intégral.',
          voice: 'Voix du mode Gemini Live.',
          instructions:
            'Phrases supplémentaires pour la personnalité vocale Gemini Live (ton, rythme, langue). Hermes conserve son propre prompt système.',
          googleSearch: 'Autorise Gemini Live à appuyer ses réponses rapides sur la recherche Google.',
          turnDetection: 'Sensibilité de la détection d’activité vocale pour les tours Gemini Live.'
        }
      },
      tts: {
        xai: {
          voiceId: 'ID de voix xAI (ex. eve) ou un ID de voix personnalisé.',
          language: 'Code de langue parlée (ex. en, pt-BR) ou "auto" pour la détection automatique.',
          speed: 'Vitesse de lecture. 0.7 = plus lent, 1.0 = normal, 1.5 = plus rapide.',
          autoSpeechTags:
            'Laisser un LLM insérer des balises audio expressives ([laughing], [sighs]) dans le script avant la synthèse.',
          optimizeStreamingLatency: 'Compromis latence/qualité. 0 = meilleure qualité, 2 = latence minimale.',
          sampleRate:
            "Fréquence d'échantillonnage audio en Hz. Plus élevée = meilleure qualité, fichiers plus volumineux.",
          bitRate: "Débit binaire MP3 en bps. S'applique uniquement lorsque le codec est mp3."
        },
        neutts: {
          device: "Périphérique d'inférence local pour NeuTTS."
        }
      },
      stt: {
        language: 'La langue que vous parlez, transmise à chaque fournisseur de transcription comme indice (en, es, …). Laissez vide pour la détection automatique.',
        enabled: 'Activer la transcription vocale locale ou via fournisseur.',
        echoTranscripts: 'Publier la transcription brute 🎙️ des messages vocaux dans la conversation.',
        elevenlabs: {
          languageCode: 'Code de langue ISO-639-3 facultatif. Vide = détection automatique par ElevenLabs.'
        }
      },
      updates: {
        nonInteractiveLocalChanges:
          "Quand Hermes se met à jour depuis l'application (sans invite de terminal), conserve les modifications locales (stash) ou les abandonne (discard). Les mises à jour via le terminal demandent toujours confirmation."
      }
    }),
    uninstallSection: {
      dangerZone: 'Zone dangereuse',
      checkingInstalled: 'Vérification des éléments installés…',
      uninstallHermes: 'Désinstaller Hermes',
      chooseHowMuch:
        'Choisissez ce que vous souhaitez supprimer. L’application se ferme pour terminer ; rouvrez le programme d’installation à tout moment pour revenir.',
      confirmUninstall: 'Confirmer la désinstallation',
      confirmBody: what => `Cette action supprime ${what}. Elle est irréversible.`,
      appLabel: 'Application :',
      couldNotStart: 'La désinstallation n’a pas pu démarrer.',
      uninstalling: 'Désinstallation…',
      yesUninstall: 'Oui, désinstaller',
      options: {
        gui: {
          title: 'Désinstaller uniquement l’interface de chat',
          description:
            'Supprime cette application de bureau. L’agent Hermes, votre configuration et vos conversations sont conservés.',
          consequence: 'l’interface de chat de bureau (cette application et ses données)'
        },
        lite: {
          title: 'Désinstaller l’interface et l’agent, conserver mes données',
          description:
            'Supprime l’application et l’agent Hermes, mais conserve la configuration, les conversations et les secrets pour une future réinstallation.',
          consequence:
            'l’interface de chat et l’agent Hermes (la configuration, les conversations et les secrets sont conservés)'
        },
        full: {
          title: 'Tout désinstaller',
          description:
            'Supprime l’application, l’agent et toutes les données utilisateur : configuration, conversations, tâches planifiées, secrets, journaux.',
          consequence:
            'TOUT — l’interface de chat, l’agent Hermes et l’ensemble de votre configuration, de vos conversations, secrets et journaux'
        }
      }
    },
    customEndpoints: {
      active: 'Actif',
      apiKeySet: 'Clé API définie',
      use: 'Utiliser',
      editTitle: 'Modifier le point de terminaison',
      addTitle: 'Ajouter un point de terminaison',
      fields: {
        name: 'Nom',
        providerId: 'ID du fournisseur',
        endpointUrl: 'URL du point de terminaison',
        defaultModel: 'Modèle par défaut',
        context: 'Contexte',
        apiKey: 'Clé API',
        apiKeyNewPlaceholder: 'Laissez vide pour conserver la clé actuelle',
        apiKeyPlaceholder: 'Facultatif',
        useNewChats: 'Utiliser pour les nouvelles conversations',
        discoverModels: 'Découvrir les modèles'
      },
      test: 'Tester',
      save: 'Enregistrer',
      newEndpoint: 'Nouveau point de terminaison',
      apiMode: 'Mode API',
      autoDetect: 'Détection automatique',
      couldNotLoad: 'Impossible de charger les points de terminaison personnalisés',
      endpointSaved: 'Point de terminaison personnalisé enregistré.',
      saveFailed: 'Échec de l’enregistrement',
      endpointReachable: 'Le point de terminaison est joignable.',
      endpointReachableTransport: transport => `Le point de terminaison est joignable (route ${transport} servie).`,
      endpointReachableModels: (reachable, count) =>
        `${reachable} ${count} modèle${count > 1 ? 's' : ''} trouvé${count > 1 ? 's' : ''}.`,
      endpointValidationFailed: 'La validation du point de terminaison a échoué.',
      validationFailed: 'Échec de la validation',
      activationFailed: 'Échec de l’activation',
      deleteConfirm: name => `Supprimer ${name} ?`,
      deleteFailed: 'Échec de la suppression',
      title: 'Points de terminaison personnalisés',
      deleteEndpoint: 'Supprimer le point de terminaison',
      emptyDescription:
        'Chaque agent a ses propres points de terminaison personnalisés. Ajoutez ci-dessous un point de terminaison compatible OpenAI.',
      emptyTitle: 'Aucun point de terminaison personnalisé',
      namePlaceholder: 'Proxy Axet',
      contextPlaceholder: 'Auto'
    },
    computerUse: {
      accessibility: 'Accessibilité',
      screenRecording: "Enregistrement de l'écran",
      driverHealth: 'État du pilote'
    },
    about: {
      updates: 'Mises à jour',
      channel: frUpdateChannel,
      prestageTitle: 'Préparer les mises à jour en arrière-plan',
      prestageDesc: 'Télécharger et préparer les mises à jour pendant que Hermes tourne pour un redémarrage en quelques secondes.',
      prestageFailed: 'Impossible d’enregistrer le réglage de préparation en arrière-plan'
    },
    config: {
      minimizeToTrayTitle: 'Réduire dans la barre d’état',
      minimizeToTrayDesc:
        'Réduire les fenêtres ou fermer la fenêtre principale les masque dans la zone de notification (barre des menus sur macOS) et Hermes continue de s’exécuter. Utilisez Quitter Hermes dans le menu de la zone de notification ou Cmd+Q pour quitter. Désactivé par défaut ; s’applique uniquement à cet appareil.',
      minimizeToTrayUnavailable:
        'La zone de notification est indisponible. Les fenêtres seront réduites et fermées normalement. Désactivez puis réactivez cette option pour réessayer.',
      none: 'Aucun',
      noneParen: '(aucun)',
      builtinEngine: 'Intégré',
      builtinOnly: 'Intégré uniquement',
      notSet: 'Non défini',
      commaSeparated: 'valeurs séparées par des virgules',
      searchPlaceholder: 'Rechercher…',
      noResults: 'Aucun résultat trouvé',
      systemDefault: 'Par défaut du système',
      loading: 'Chargement de la configuration Hermes...',
      emptyTitle: 'Rien à configurer',
      emptyDesc: 'Cette section ne contient aucun paramètre ajustable.',
      failedLoad: 'Échec du chargement des paramètres',
      autosaveFailed: "Échec de l'enregistrement automatique",
      imported: 'Configuration importée',
      invalidJson: 'JSON de configuration invalide',
      toolsetsWipeConfirm:
        "Retirer tous les ensembles d'outils activés ? Cela désactive la mémoire, le terminal, la recherche web, la délégation et la plupart des autres outils jusqu'à leur réactivation.",
      keepAwakeTitle: "Garder l'ordinateur éveillé",
      keepAwakeDesc:
        "Empêcher cette machine de se mettre en veille. « Pendant le travail » ne s'applique que pendant qu'un tour est en cours : les exécutions nocturnes continuent sans garder le portable éveillé toute la semaine. L'écran peut toujours s'obscurcir.",
      keepAwakeOff: 'Désactivé',
      keepAwakeWhileWorking: 'Pendant le travail',
      keepAwakeAlways: 'Toujours',
      disableF12Title: 'Désactiver les outils de développement avec F12',
      disableF12Desc:
        "Empêcher F12 d'ouvrir les outils de développement. Ctrl+Maj+I (ou Cmd+Option+I sur Mac) continue de fonctionner.",
      attachmentSizeTitle: 'Taille maximale de chargement des aperçus / images',
      attachmentSizeDesc:
        "Taille maximale d'un fichier local que Desktop chargera pour les aperçus et les pièces jointes image, en Mo. La valeur par défaut est 16. Les pièces jointes distantes non-image utilisent une limite distincte de 256 Mo. Une valeur très élevée charge le fichier entier en mémoire et peut figer ou planter l'application.",
      attachmentSizeUnit: 'Mo',
      attachmentSizeLabel: 'Taille maximale de chargement des aperçus / images en mégaoctets',
      voiceShortcutHintTitle: 'Raccourci d’enregistrement vocal',
      voiceShortcutHintDesc:
        'Définissez le raccourci d’enregistrement vocal dans Réglages → Raccourcis clavier (« Démarrer / arrêter la conversation vocale »). La valeur de configuration voice.record_key ne s’applique qu’à la CLI et à la TUI.',
      desktopReadAloudTitle: 'Lire les réponses à haute voix dans cette app',
      desktopReadAloudDesc:
        "Lit chaque réponse terminée dans Desktop. Même interrupteur que celui du compositeur ; il s'applique à toutes les fenêtres ouvertes, et le désactiver coupe une réponse en pleine phrase. « Lire les réponses à haute voix » ci-dessous concerne la messagerie et la CLI.",
      showOptions: 'Afficher les options'
    },
    hudModifier: {
      title: 'Toucher pour afficher le HUD',
      description:
        'Appuyez puis relâchez ⌘ + Option sur Mac, ou Ctrl + Alt sous Windows/Linux, pour afficher le HUD depuis n’importe quelle application. Désactivé par défaut ; s’applique uniquement à cet appareil.',
      permission:
        'Autorisez Hermes dans Réglages Système → Confidentialité et sécurité → Surveillance de l’entrée, puis réessayez. Ce geste n’enregistre pas les frappes et ne capture pas votre écran.',
      unavailable:
        'L’assistant du geste HUD n’a pas pu démarrer ou s’est arrêté de manière inattendue. Réessayez ou redémarrez Hermes. Le raccourci HUD existant fonctionne toujours dans Hermes.',
      missingHelper:
        'Il manque l’assistant du geste HUD dans cette installation de Hermes. Mettez à jour ou réinstallez Hermes, puis réessayez.',
      unsupportedSession:
        'Cette session de bureau ne prend pas en charge les appuis globaux sur les touches de modification. Linux nécessite X11 ; Wayland n’est pas pris en charge.'
    },
    screenshot: {
      enabledTitle: "Raccourci de capture d'écran",
      enabledDesc:
        "Appuyez simultanément sur les deux touches Commande depuis n'importe quelle application pour capturer sa fenêtre au premier plan et la joindre au brouillon Hermes actuel. Rien n'est envoyé automatiquement. Désactivé par défaut et limité à ce Mac. Le contenu peut être sensible : vérifiez la pièce jointe avant l'envoi.",
      statusTitle: "État du raccourci de capture d'écran",
      checking: "Vérification du raccourci de capture d'écran…",
      disabled: "Le raccourci de capture d'écran est désactivé.",
      starting: "Démarrage de l'écouteur du raccourci ; il n'est pas encore prêt.",
      ready: "Le raccourci est prêt. Les captures d'écran sont jointes au brouillon actuel sans être envoyées.",
      inputPermission:
        "L'autorisation Surveillance de l'entrée permet à Hermes de détecter les deux touches Commande lorsqu'une autre application est active. Autorisez Hermes dans Réglages Système → Confidentialité et sécurité → Surveillance de l'entrée, puis réessayez.",
      screenPermission:
        "L'autorisation Enregistrement de l'écran permet à Hermes de capturer la fenêtre au premier plan. Autorisez Hermes dans Réglages Système → Confidentialité et sécurité → Enregistrement de l'écran, puis réessayez. Redémarrez Hermes si macOS le demande.",
      openSettings: 'Ouvrir les Réglages Système',
      retry: 'Réessayer',
      unavailable: "Le raccourci de capture d'écran est indisponible. Réessayez ou désactivez-le.",
      errorTitle: "Erreur du raccourci de capture d'écran",
      loadFailed: "Impossible de lire l'état du raccourci. Réessayez pour vérifier son réglage actuel.",
      saveFailed: 'Impossible de confirmer la modification du raccourci. Réessayez pour vérifier son réglage actuel.',
      permissionFailed:
        "Impossible d'ouvrir les Réglages Système. Ouvrez manuellement Confidentialité et sécurité, puis réessayez.",
      captureFailed: "Impossible de capturer la fenêtre au premier plan. Rien n'a été joint ni envoyé.",
      contextChanged: "Le brouillon actuel a changé pendant la capture. L'image n'a pas été jointe ni envoyée."
    },
    quickEntry: {
      enabledTitle: 'Saisie rapide',
      enabledDesc:
        "Faites apparaître un petit compositeur depuis n'importe où avec un raccourci global et envoyez une invite sans ouvrir Hermes.",
      shortcutTitle: 'Raccourci de saisie rapide',
      shortcutDesc: 'Nécessite au moins un modificateur, par ex. CommandOrControl+Shift+Espace.',
      active: 'Le raccourci est actif.',
      takenBy: 'Une autre application utilise déjà ce raccourci — choisissez-en un autre.',
      invalidShortcut: 'Raccourci invalide. Incluez au moins une touche modificateur.',
      ask: 'Demander à Hermes…',
      disconnected: 'Hors ligne — ouvrez Hermes pour vous reconnecter',
      sendTo: 'Envoyer à',
      targetSession: 'Session cible',
      currentChat: 'Discussion actuelle',
      newSession: 'Nouvelle session',
      captureExpired: 'Cette capture de fenêtre a expiré.',
      unconfirmed: 'Envoi non confirmé. Vérifiez la discussion avant de renvoyer. Échap pour fermer.',
      sendFailed: 'Impossible d’envoyer le message.',
      wrongChat: 'Le message a peut-être été envoyé dans une autre discussion. Vérifiez avant de le renvoyer.',
      attachWindow: 'Fenêtre…',
      windowSearch: 'Chercher une fenêtre par nom',
      windowNone: 'Aucune fenêtre ouverte ne correspond.',
      windowRemove: 'Retirer la fenêtre',
      windowCaptureFailed: 'Cette fenêtre est fermée ou n’a pas pu être capturée. Rien n’a été joint.',
      windowExpired: 'Cette liste de fenêtres est périmée. Relancez la recherche.',
      windowPermission: 'Autorisez l’enregistrement de l’écran pour Hermes afin de capturer la fenêtre d’une autre app.',
      windowOwnerUnavailable: 'Impossible de vérifier à quelle application appartiennent ces fenêtres. Essayez une fenêtre d’une autre application.',
      windowX11FrameUnavailable: 'Impossible de vérifier les cadres X11. Utilisez un gestionnaire qui attribue un cadre à chaque fenêtre ou envoyez seulement le texte.',
      windowX11Unavailable: 'Liste des fenêtres indisponible. Vérifiez que X11 ou XWayland fonctionne et que xprop et xwininfo sont installés.',
      windowListFailed: 'Impossible de lister les fenêtres ouvertes.',
      windowReattach: 'L’image de la fenêtre n’a pas été envoyée. Joignez de nouveau la fenêtre pour l’inclure.'
    },
    credentials: {
      pasteKey: 'Coller la clé',
      pasteLabelKey: label => `Coller la clé ${label}`,
      optional: 'Facultatif',
      enterValueFirst: "Saisissez d'abord une valeur.",
      couldNotSave: "Impossible d'enregistrer l'identifiant.",
      remove: 'Supprimer',
      getKey: 'Obtenir une clé',
      saving: 'Enregistrement'
    },
    envActions: {
      actions: 'Actions',
      manageInKeys: 'Gérer dans les clés API',
      docs: 'Documentation',
      hideValue: 'Masquer la valeur',
      revealValue: 'Afficher la valeur',
      replace: 'Remplacer',
      set: 'Définir',
      clear: 'Effacer'
    },
    connections: {
      title: 'Connexions',
      intro:
        'Enregistrez tous les emplacements où vivent vos agents : cet appareil, les gateways distantes de votre réseau et les instances Hermes Cloud. Ils sont tous conservés ici.',
      stagedNote:
        'Chaque gateway reste connectée. Les profils, conversations, messageries et tâches cron restent sur leur gateway, et Sessions peut toutes les afficher à la fois.',
      launchModeTitle: 'Au démarrage, revenir aux sessions de la dernière gateway utilisée',
      launchModeDesc: "Si cette option est désactivée, les sessions s'ouvrent sur la gateway principale.",
      searchPlaceholder: 'Rechercher des gateways…',
      noSearchResults: 'Aucune gateway ne correspond à votre recherche.',
      loadFailed: 'Impossible de charger les connexions',
      currentPill: 'Actuelle',
      primaryPill: 'Principale',
      managedPill: 'Cet appareil',
      addConnection: 'Ajouter une connexion',
      editConnection: 'Modifier',
      removeConnection: 'Supprimer',
      removeConfirmTitle: 'Supprimer cette connexion ?',
      removeConfirmDesc: label =>
        `« ${label} » sera supprimée de cette application. L'instance elle-même ne sera pas modifiée ; vous pourrez la rajouter à tout moment.`,
      makePrimary: 'Définir comme principale',
      testConnection: 'Tester',
      testOk: 'Accessible',
      testFailed: 'Le test de connexion a échoué',
      saveFailed: "Impossible d'enregistrer la connexion",
      removeFailed: 'Impossible de supprimer la connexion',
      updateAll: 'Mettre à jour toutes les instances',
      updateAllRunning: 'Mise à jour de toutes les instances…',
      updateAllDone: 'Mises à jour envoyées',
      updateAllFailed: "L'envoi groupé des mises à jour a échoué",
      updateAllConfirmTitle: 'Mettre à jour Hermes partout ?',
      updateAllConfirmDesc:
        'Hermes est mis à jour et redémarré sur chacun d’eux. Les tours en cours s’arrêtent jusqu’à son retour.',
      updateSkippedCloud: 'Gérée par Hermes Cloud',
      updateSkippedRunningWork: 'Pas encore mis à jour : un travail est toujours en cours ici',
      updateSkippedTargetChanged: 'Non mise à jour : elle pointe désormais vers une autre adresse que celle confirmée',
      updateUpToDate: 'À jour',
      updateAvailableShort: 'Mise à jour disponible',
      updateAllNothing: 'Toutes les instances sont à jour.',
      updateAllUnknown: 'Vérification impossible, laissée telle quelle',
      kindLocal: 'Locale',
      kindRemote: 'Gateway distante',
      kindCloud: 'Hermes Cloud',
      kindSsh: 'SSH',
      kindLocalDesc: "L'environnement Hermes géré par cette application.",
      kindRemoteDesc: 'Une gateway Hermes accessible en HTTP(S), par le LAN, Tailscale ou Internet.',
      kindCloudDesc: 'Une machine Hermes Cloud, enregistrée automatiquement une fois connecté.',
      kindSshDesc: 'Une installation Hermes accessible en SSH.',
      labelTitle: 'Nom',
      labelDesc:
        'Obligatoire. Affiché partout où cette instance apparaît et nécessairement unique (par exemple « Homelab » ou « PC professionnel »).',
      labelPlaceholder: 'Homelab',
      urlTitle: 'URL de la gateway',
      sshHostTitle: 'Hôte SSH',
      headersTitle: 'En-têtes supplémentaires du gateway',
      headersDesc:
        "Envoyés avec chaque requête HTTP et WebSocket vers ce gateway, notamment pour les proxys d'accès comme Cloudflare Access (CF-Access-Client-Id / CF-Access-Client-Secret). Les valeurs sont stockées chiffrées. Les en-têtes gérés par Hermes (Authorization, Cookie, Host…) sont ignorés.",
      headerValuePlaceholder: 'Valeur',
      headerValueSaved: 'Enregistrée — laissez vide pour la conserver',
      headerAdd: 'Ajouter un en-tête',
      headerRemove: 'Supprimer',
      duplicateLocal: "Cette application gère déjà une connexion locale — il ne peut y en avoir qu'une.",
      duplicateUrl: label => `Une connexion à cette URL de gateway existe déjà (« ${label} »).`,
      duplicateSsh: label => `Une connexion à cet hôte SSH existe déjà (« ${label} »).`,
      sameBackendHint: label => `Même backend que « ${label} »`,
      localAddHint:
        "La connexion locale est indisponible : la connexion gérée existe déjà (il ne peut y en avoir qu'une).",
      cloudAddHint:
        "Astuce : connectez-vous à Hermes Cloud ci-dessus pour ajouter automatiquement vos machines — utilisez ce formulaire uniquement pour enregistrer manuellement l'URL d'une machine connue.",
      save: 'Enregistrer la connexion',
      saving: 'Enregistrement…',
      cancel: 'Annuler',
      empty: 'Aucune connexion enregistrée.'
    },
    managedUpdates: {
      title: 'Mises à jour gérées',
      intro:
        'Mettez à jour de manière transactionnelle les installations SSH gérées par le Desktop : les sessions actives sont laissées se terminer, le dépôt distant est mis à jour, puis chaque profil est restauré avec un reçu corrélé.',
      sshConnection: 'Installation SSH gérée par le Desktop',
      update: 'Mettre à jour',
      updating: 'Mise à jour…',
      progress: 'Fin des sessions actives, mise à jour de l’installation distante et restauration des profils…',
      updated: 'Mise à jour terminée',
      partial: 'Mise à jour terminée — échec de la restauration',
      refused: 'Refusée',
      failed: 'Échec de la mise à jour',
      alreadyRunning: 'Une mise à jour est déjà en cours',
      receipt: (id: string, outcome: string) => `Reçu ${id} · ${outcome}`,
      receiptVersions: (pre: string, post: string) => `${pre} → ${post}`,
      scopesRestored: (profiles: string) => `Profils restaurés : ${profiles}`,
      scopeNotRestored: (profile: string, error: string) => `Profil « ${profile} » non restauré : ${error}`
    },
    gateway: {
      loading: 'Chargement des paramètres du gateway...',
      ...frGatewayHost,
      title: 'Connexion au gateway',
      envOverride: "remplacement par variable d'environnement",
      intro:
        'Local par défaut. Utilisez distant quand cette application doit piloter un backend Hermes ailleurs. Remplacements par profil ci-dessous.',
      envOverrideTitle: "Des variables d'environnement contrôlent cette session desktop.",
      envOverrideDesc:
        'Supprimez les variables HERMES_DESKTOP_REMOTE_URL et HERMES_DESKTOP_REMOTE_TOKEN pour utiliser le paramètre enregistré ci-dessous.',
      modeTitle: 'Mode de connexion',
      localTitle: 'Gateway local',
      localDesc:
        "Démarrer un backend Hermes privé sur localhost. C'est la valeur par défaut et cela fonctionne hors ligne.",
      remoteTitle: 'Gateway distant',
      remoteDesc: 'Connecter ce shell desktop à un backend Hermes distant.',
      remoteAuthHint:
        "Les gateways hébergés utilisent OAuth ou un nom d'utilisateur et un mot de passe ; les auto-hébergés peuvent utiliser un jeton de session.",
      cloudTitle: 'Hermes Cloud',
      cloudDesc:
        "Connectez-vous une fois à Hermes Cloud et choisissez parmi les agents de votre compte — pas d'URL à coller.",
      ...frCloudSignIn,
      cloudConnectFailed: 'Impossible de se connecter à cet agent',
      cloudSignInFailed: 'Échec de la connexion à Hermes Cloud',
      remoteUrlTitle: 'URL distante',
      remoteUrlDesc:
        'URL de base du backend de tableau de bord distant. Les préfixes de chemin sont pris en charge, par exemple /hermes.',
      probing: "Vérification de la méthode d'authentification de ce gateway…",
      probeError:
        "Impossible d'atteindre ce gateway pour le moment. Vérifiez l'URL — la méthode d'authentification apparaîtra une fois qu'il répondra.",
      signedIn: 'Connecté',
      signIn: 'Se connecter',
      signOut: 'Se déconnecter',
      signInWith: provider => `Se connecter avec ${provider}`,
      authTitle: 'Authentification',
      authSignedInPassword:
        "Ce gateway utilise un nom d'utilisateur et un mot de passe. Vous êtes connecté ; la session se rafraîchit automatiquement.",
      authSignedInOauth: 'Ce gateway utilise OAuth. Vous êtes connecté ; la session se rafraîchit automatiquement.',
      authNeedsPassword:
        "Ce gateway utilise un nom d'utilisateur et un mot de passe. Connectez-vous pour autoriser cette application desktop.",
      authNeedsOauth: provider =>
        `Ce gateway utilise OAuth. Connectez-vous avec ${provider} pour autoriser cette application desktop.`,
      tokenTitle: 'Jeton de session',
      tokenDesc:
        "Le jeton de session du tableau de bord utilisé pour l'accès REST et WebSocket. Laissez vide pour conserver le jeton enregistré.",
      existingToken: value => `Jeton existant ${value}`,
      savedToken: 'enregistré',
      pasteSessionToken: 'Coller le jeton de session',
      plainTextConfirmTitle: 'Stocker le jeton du gateway en clair ?',
      plainTextConfirmDesc:
        'Aucun service de trousseau système n’a été trouvé sur cette machine : le jeton serait donc enregistré sans chiffrement dans le fichier des paramètres de connexion de l’application, lisible par tout processus exécuté par cet utilisateur. Installez ou activez le trousseau de votre système (GNOME Keyring ou KWallet sous Linux) pour un stockage chiffré.',
      plainTextConfirmAction: 'Enregistrer en clair',
      plainTextStoredTitle: 'Jeton stocké en clair',
      plainTextStoredDesc:
        'Le stockage sécurisé est indisponible : le jeton enregistré est donc stocké sans chiffrement dans le fichier des paramètres de connexion de l’application sur cette machine. Installez ou activez le trousseau de votre système (GNOME Keyring ou KWallet sous Linux) pour le chiffrer.',
      keychainEncryptionTitle: 'Chiffrer les secrets enregistrés avec le trousseau du système',
      keychainEncryptionDesc:
        "Désactivé par défaut. Une fois activé, les jetons du gateway et les identifiants de connexion sont chiffrés avec le trousseau du système (Trousseaux d'accès, GNOME Keyring ou Windows DPAPI) ; le système peut demander une autorisation ou un mot de passe. Sinon, ils sont stockés dans des fichiers ordinaires lisibles uniquement par votre compte utilisateur.",
      keychainEncryptionFailed: 'Impossible de modifier le chiffrement des secrets',
      testRemote: 'Tester le distant',
      saveForRestart: 'Enregistrer pour le prochain redémarrage',
      saveAndReconnect: 'Enregistrer et se reconnecter',
      diagnostics: 'Diagnostiques',
      diagnosticsDesc: 'Afficher desktop.log dans votre gestionnaire de fichiers — utile quand le gateway ne démarre pas.',
      openLogs: 'Ouvrir les journaux',
      incompleteTitle: 'Gateway distant incomplet',
      incompleteSignIn: 'Saisissez une URL distante et connectez-vous avant de passer en distant.',
      incompleteToken: 'Saisissez une URL distante et un jeton de session avant de passer en distant.',
      incompleteSignInTest: 'Saisissez une URL distante et connectez-vous avant de tester.',
      incompleteTokenTest: 'Saisissez une URL distante et un jeton de session avant de tester.',
      enterUrlFirst: "Saisissez d'abord une URL distante.",
      restartingTitle: 'Reconnexion du gateway',
      savedTitle: 'Paramètres du gateway enregistrés',
      restartingMessage: 'Hermes Desktop va se reconnecter avec les paramètres enregistrés — le shell reste ouvert.',
      savedMessage: 'Enregistré pour le prochain redémarrage.',
      connectedTo: (baseUrl, version) => `Connecté à ${baseUrl}${version ? ` · Hermes ${version}` : ''}`,
      reachableTitle: 'Gateway distant accessible',
      signedOutTitle: 'Déconnecté',
      signOutUnconfirmed: 'Déconnexion locale effectuée. La déconnexion à distance n’a pas été confirmée.',
      signedOutMessage: 'Session du gateway distant effacée.',
      failedLoad: 'Échec du chargement des paramètres du gateway',
      signInFailed: 'Échec de la connexion',
      signOutFailed: 'Échec de la déconnexion',
      testFailed: 'Échec du test du gateway distant',
      applyFailed: "Impossible d'appliquer les paramètres du gateway",
      saveFailed: "Impossible d'enregistrer les paramètres du gateway",
      sshTitle: 'Se connecter via SSH',
      sshDesc:
        "Hermes est lancé sur la machine distante via SSH et acheminé vers cette application — rien à démarrer ou exposer soi-même. Nécessite un accès SSH par clé fonctionnel vers l'hôte.",
      sshTrustHint:
        "La première clé d'hôte présentée est approuvée et fixée ; les changements ultérieurs échouent en mode fermé.",
      sshHostTitle: 'Hôte',
      sshHostDesc: 'utilisateur@hôte, ou un alias Host de ~/.ssh/config.',
      sshHostPick: 'Sélectionner un hôte…',
      sshHostPickTitle: 'Hôte',
      sshHostPickDesc: 'Un alias Host de ~/.ssh/config, ou Personnalisé pour en saisir un.',
      sshHostCustom: 'Personnalisé (saisie manuelle)…',
      sshUserTitle: 'Utilisateur',
      sshUserDesc: 'Vide = ~/.ssh/config ou votre utilisateur actuel.',
      sshUserPlaceholder: 'de ~/.ssh/config',
      sshPortTitle: 'Port',
      sshPortDesc: 'Vide = 22 ou le port de ~/.ssh/config.',
      sshKeyTitle: "Fichier d'identité",
      sshKeyDesc: 'Chemin de la clé privée. Vide = ssh-agent ou ~/.ssh/config.',
      sshHermesPathTitle: 'Chemin Hermes (facultatif)',
      sshHermesPathDesc: 'Chemin complet vers le binaire hermes distant. Vide = détection automatique.',
      sshHermesPathPlaceholder: 'détection automatique',
      sshTestConnection: 'Tester SSH',
      sshConnect: 'Se connecter',
      sshButtonsHint: "Enregistrer s'applique au prochain lancement. Connecter se reconnecte immédiatement.",
      sshReachable: (host, platform) => `Accessible : ${host} (${platform}) — Hermes trouvé`,
      sshIncompleteHost: 'Saisissez un hôte SSH avant de vous connecter.',
      sshErrUnreachable: "Impossible d'atteindre cet hôte via SSH. Vérifiez l'hôte, le port et votre réseau.",
      sshErrAuth:
        "Échec de l'authentification SSH. Chargez votre clé dans ssh-agent (ssh-add) ou définissez un IdentityFile dans ~/.ssh/config — Hermes exécute ssh de manière non interactive.",
      sshErrHostKey:
        "La clé de l'hôte a changé depuis votre dernière connexion. Vérifiez que ce changement est attendu, puis exécutez ssh-keygen -R <host> et reconnectez-vous.",
      sshErrNotInstalled:
        "Hermes n'est pas installé sur l'hôte distant. Installez-le là-bas (curl -fsSL https://hermes-agent.nousresearch.com/install.sh | sh) ou définissez le chemin Hermes.",
      sshErrPlatform:
        'Plateforme distante non prise en charge. Le mode SSH de Hermes Desktop supporte les hôtes distants Linux, macOS et Windows.',
      sshRetryPaused: (seconds: number) => `Nouvelle tentative suspendue pendant ${seconds} s.`,
      sshErrTimeout:
        "Expiration de la connexion SSH. L'hôte peut être inaccessible ou en veille. Si votre clé SSH nécessite une approbation, vérifiez si une demande est en attente.",
      sshErrUpdateRequired: "Mettez à jour Hermes sur l'hôte distant avant de vous connecter avec Desktop SSH.",
      sshErrInteractiveAuth:
        'Tailscale SSH exige une vérification interactive dans le navigateur. Exécutez `ssh <host> true` dans le terminal, terminez la vérification, puis réessayez — Hermes exécute SSH de façon non interactive.',
      sshErrUnknown: 'Échec de la connexion SSH.'
    },
    keys: {
      loading: 'Chargement des clés API et des identifiants...',
      failedLoad: 'Échec du chargement des clés API',
      empty: 'Rien configuré dans cette catégorie pour le moment.',
      customTitle: 'Clés personnalisées',
      customHint:
        'Variables d\'environnement du .env que Hermes ne définit pas lui-même. Utilisez-les pour des skills, des scripts, des serveurs MCP ou vos propres outils.',
      addCustomKey: 'Ajouter une clé personnalisée',
      customKeyName: 'Nom de la variable',
      customKeyNamePlaceholder: 'ex. MY_SERVICE_API_KEY',
      customKeyExists: 'Une variable portant ce nom existe déjà.',
      invalidKeyName: 'Utilisez uniquement des lettres, des chiffres et des tirets bas (doit commencer par une lettre ou un tiret bas).',
      add: 'Ajouter'
    },
    search: {
      placeholder: 'Rechercher dans tous les paramètres…',
      pill: 'Rechercher',
      menuPlaceholder: 'Rechercher dans les paramètres…',
      menuLabel: 'Rechercher des paramètres',
      appearancePlaceholder: "Rechercher dans l'apparence…",
      advancedPlaceholder: 'Rechercher dans les paramètres avancés…',
      noResults: query => `Aucun paramètre ne correspond à « ${query} ».`,
      searchAll: 'Rechercher dans tous les paramètres',
      agentPrefix: 'Agent'
    },
    profileScope: {
      appliesTo: "S'applique à",
      editsProfile: profile => `Les modifications de cette page s'appliquent au profil « ${profile} ».`
    },
    mcp: {
      loading: 'Chargement des serveurs MCP...',
      invalidJson: 'MCP JSON invalide',
      saveFailed: "Échec de l'enregistrement",
      removeFailed: 'Échec de la suppression',
      reloadFailed: 'Échec du rechargement MCP',
      savedTitle: 'Serveur MCP enregistré',
      savedMessage: name => `${name} s'applique après le rechargement de MCP.`,
      disabled: 'désactivé',
      name: 'Nom',
      serverJson: 'JSON du serveur',
      remove: 'Supprimer',
      test: 'Tester la connexion',
      capabilitySummary: (tools, prompts, resources) =>
        `${[`${tools} outils`, ...(prompts ? [`${prompts} invites`] : []), ...(resources ? [`${resources} ressources`] : [])].join(', ')} activés`,
      costTokens: tokens => `~${tokens} jetons/appel`,
      usage30d: uses => `${uses} utilisations/30 j`,
      statusConnecting: 'Connexion…',
      statusNeedsAuth: 'Nécessite une authentification',
      statusError: 'Erreur',
      statusOff: 'Désactivé',
      allServers: 'Tous les serveurs',
      authenticatedTitle: 'Authentifié',
      authenticatedMessage: (server, count) => `${server} : ${count} outils`,
      authenticate: 'Authentifier',
      signInKept: server => `Votre connexion précédente à ${server} est toujours utilisée.`,
      keepSignIn: 'Conserver',
      signedOut: server => `Déconnecté de ${server}.`,
      noOutput: 'Aucune sortie pour le moment.',
      deepLinkTitle: 'Ajouter un serveur MCP ?',
      deepLinkDescription:
        "Un lien demande d'ajouter ce serveur MCP à Hermes. Vérifiez attentivement la configuration ci-dessous : elle provient du lien, pas de Hermes.",
      deepLinkStdioWarning:
        'Ce serveur exécute sur votre machine un processus local avec la commande affichée ci-dessous. Continuez uniquement si vous faites confiance à sa source.',
      deepLinkConfirm: 'Ajouter le serveur',
      deepLinkNameInvalid: 'Les noms utilisent 1 à 64 lettres, chiffres, points, tirets ou underscores.',
      deepLinkNameConflict: name => `Un serveur nommé ${name} existe déjà — choisissez un autre nom ou annulez.`,
      deepLinkErrorTitle: "Lien d'installation MCP rejeté",
      deepLinkErrorName: 'Le nom du serveur est absent ou invalide dans le lien.',
      deepLinkErrorConfig: "La configuration du lien n'est pas un JSON valide encodé en base64.",
      deepLinkErrorShape: 'La configuration doit être un objet JSON comportant un champ chaîne `url` ou `command`.',
      deepLinkErrorUrl: 'Seules les URL de serveur http:// et https:// sont autorisées.',
      deepLinkErrorTooLarge: 'La configuration dépasse la limite de 32 Ko.'
    },
    model: frModelSettings,
    localModels: frLocalModels,
    billing: {
      perMonth: (amount: string) => `${amount}/mois`,
      creditsPerMonth: (amount: string) => `${amount} crédits/mois`,
      usageLabel: (label: string) => `Utilisation ${label}`,
  freeTier: {
        signIn: 'Se connecter',
        title: 'Vous utilisez l’offre gratuite Nous',
        message: 'Connectez-vous avec un compte Nous pour débloquer davantage de modèles et d’outils.',
        caption:
          'Fonctionne avec nous/welcome, connecteurs inclus. La connexion conserve vos connecteurs et ajoute les outils qui nécessitent un compte ainsi que tous les autres modèles.',
        name: 'Nous · offre gratuite',
        footnote:
          'L’offre gratuite n’a ni solde ni rien à payer. Le paiement et l’utilisation apparaissent une fois connecté avec un compte Nous.',
        plan: 'Offre gratuite',
        model: 'Modèle',
        connectors: 'Connecteurs',
        included: 'Inclus'
      },
      amountValidation: {
        reloadTo: 'Recharger jusqu’à',
        greaterThanThreshold: 'Le montant de recharge doit être supérieur au seuil.',
        decimal: (label: string) => `${label} : saisissez un montant en dollars avec au plus 2 décimales.`,
        positive: (label: string) => `${label} : le montant doit être supérieur à 0 $.`,
        minimum: (label: string, amount: string) => `${label} : le minimum est de ${amount}.`,
        maximum: (label: string, amount: string) => `${label} : le maximum est de ${amount}.`
      },
      stepUp: {
        openVerification: 'Ouvrir la page de vérification',
        dismiss: 'Ignorer',
        waiting: 'En attente du lien de vérification…',
        verify: 'Vérifier pour continuer',
        deniedTitle: 'La vérification n’a pas été approuvée',
        deniedBody: 'La vérification s’est terminée sans autoriser les dépenses à distance pour ce terminal.',
        successTitle: 'Vérification terminée',
        successBody: 'Les dépenses à distance sont autorisées pour ce terminal.'
      },
      charge: {
        added: (amount?: string) => (amount ? `${amount} $ ajoutés.` : 'Crédits ajoutés.'),
        failedTitle: 'Échec du paiement',
        unconfirmedTitle: 'Résultat du paiement non confirmé',
        unconfirmedBody: (message: string) =>
          `${message} Le résultat de votre dernier paiement n’est pas confirmé - vérifiez votre solde/historique avant de réessayer.`,
        checkTitle: 'Impossible de vérifier le paiement',
        checkBody: 'Impossible de vérifier le paiement.',
        untrackedTitle: 'Le paiement n’a pas pu être suivi',
        untrackedBody: 'Le service de facturation a accepté la demande mais n’a renvoyé aucun identifiant de paiement.',
        timeoutTitle: 'Toujours en cours après 5 minutes',
        timeoutBody: 'Le paiement peut encore aboutir. Consultez le portail avant de réessayer.',
        authenticationRequired:
          'Votre banque exige une vérification (3DS). Terminez-la sur le portail pour finaliser cet achat.',
        expired: 'Votre carte a expiré. Mettez-la à jour sur le portail.',
        declined: 'Votre carte a été refusée. Essayez une autre carte sur le portail.',
        failedBody: (reason: string) => `Le paiement n’a pas abouti (${reason}).`
      },
      title: 'Facturation',
      preview: 'aperçu',
      summary: {
        balance: 'Solde',
        plan: 'Forfait',
        autoRefill: 'Recharge auto'
      },
      sections: {
        invoices: 'Factures',
        plan: 'Forfait',
        paymentAndCredits: 'Paiement et crédits',
        usage: 'Limites du forfait'
      },
      usage: {
        title: 'Limites du forfait'
      },
      buyCredits: {
        customAmount: 'Montant de crédits personnalisé',
        title: 'Acheter des crédits maintenant',
        buyButton: 'Acheter',
        processing: 'Traitement… vérification du règlement',
        added: (amount: string) => `${amount} ajoutés. Actualisation du solde.`,
        retry: 'Réessayer',
        openPortal: 'Ouvrir le portail'
      },
      plan: {
        title: 'Forfaits',
        changePlan: 'Changer de forfait',
        viewPlans: 'Voir les forfaits',
        backAria: 'Retour à la facturation',
        current: 'Forfait actuel',
        scheduled: 'Planifié',
        empty: 'Aucun forfait n’est disponible pour le moment.',
        undo: 'Annuler',
        undoing: 'Annulation…',
        downgrade: 'Rétrograder',
        confirmDowngrade: 'Confirmer la rétrogradation',
        tryAgain: 'Réessayer',
        checkingChange: 'Vérification de ce changement…',
        cannotChange: 'Ce changement ne peut pas être effectué ici.',
        alreadyOn: (name: string) => `Vous avez déjà le forfait ${name} — rien à changer.`,
        notScheduleable: 'Ce changement ne peut pas être planifié ici.',
        scheduling: 'Planification…',
        cancel: 'Annuler',
        effectScheduled: (targetName: string, effectiveAt: string, creditsDelta?: string) =>
          `Passage à ${targetName} — effectif ${effectiveAt}. Aucun débit maintenant ; vous conservez votre forfait actuel jusque-là.${creditsDelta ? ` Variation des crédits mensuels : ${creditsDelta}.` : ''}`
      },
      keepGoingOnCredits: {
        title: 'Continuer avec les crédits',
        description:
          'Utilise vos crédits quand l’usage inclus est épuisé. Désactivé : Hermes attend la réinitialisation.',
        approveInBrowser:
          "Approuvez Remote Spending dans votre navigateur pour modifier ce réglage. Il s'applique dès votre approbation.",
        openAgain: 'Rouvrir',
        cancel: 'Annuler',
        approvedRetry: "Remote Spending est approuvé, mais la modification n'a pas été enregistrée.",
        tryAgain: 'Réessayer'
      },
      autoReload: {
        threshold: 'Seuil',
        thresholdAria: 'Seuil de recharge automatique',
        reloadTo: 'Recharger jusqu’à',
        reloadToAria: 'Montant cible de la recharge automatique',
        turnOffConfirm: 'Désactiver la recharge automatique ?',
        turnOff: 'Désactiver',
        disable: 'Désactiver',
        updated: 'Recharge automatique mise à jour.',
        turnedOff: 'Recharge automatique désactivée.',
        manage: 'Gérer',
        save: 'Enregistrer',
        saving: 'Enregistrement…',
        cancel: 'Annuler'
      },
      state: {
        notice: {
          loggedOut: {
            title: 'Connectez votre compte Nous',
            message:
              'Connectez-vous avec votre compte Nous pour voir ici votre solde, votre offre et votre utilisation.',
            action: 'Se connecter'
          },
          openPortal: 'Ouvrir le portail ↗',
          noCard: {
            title: 'Aucun moyen de paiement enregistré',
            message:
              'L’achat de crédits et la recharge automatique restent désactivés tant qu’aucune carte n’est enregistrée. Ajoutez-en une sur le portail.',
            action: 'Ajouter une carte ↗'
          }
        },
        paymentMethod: {
          title: 'Moyen de paiement',
          description: 'Gérez la carte utilisée pour les recharges et les renouvellements d’abonnement.',
          addAction: 'Ajouter un moyen de paiement',
          updateAction: 'Mettre à jour',
          provenance: {
            autoRefill: 'carte de recharge automatique',
            customerDefault: 'carte client par défaut',
            subPin: 'carte d’abonnement',
            suffix: (label: string) => ` - ${label}`
          }
        },
        buyCredits: {
          description: 'Un débit unique sur votre carte, ajouté à votre solde dès aujourd’hui.'
        },
        autoRefill: {
          title: 'Recharger quand le solde est bas',
          genericDescription: 'Maintenez votre solde approvisionné lorsqu’il passe sous votre seuil.',
          offPill: 'Désactivée',
          enabledPill: 'Activée',
          notAvailablePill: '—',
          manageCaption: 'Gérez la recharge automatique depuis le portail.',
          turnOnCaption: 'Activez la recharge automatique depuis le portail',
          chargesDescription: (reloadTo: string, threshold: string) =>
            `Débite automatiquement ${reloadTo} lorsque votre solde passe sous ${threshold}.`,
          distinctCardCaption: (cardLabel: string) =>
            `La recharge automatique débite ${cardLabel} — harmonisez sur le portail`,
          distinctCardFallback: 'une autre carte',
          reconcileAction: 'Harmoniser ↗'
        },
        usage: {
          subscriptionCredits: {
            title: 'Crédits d’abonnement',
            barLabel: 'Crédits d’abonnement restants',
            captionResets: (date: string) => `Réinitialisation ${date}`,
            valueOf: (remaining: string, monthly: string) => `${remaining} sur ${monthly} restants`,
            valueOver: (remaining: string, monthly: string, over: string) =>
              `${remaining} sur ${monthly} restants · ${over} de dépassement`
          },
          topupCredits: {
            title: 'Crédits rechargés',
            caption: 'N’expirent pas'
          },
          monthlyCap: {
            title: 'Plafond de dépenses mensuel',
            barLabel: 'Plafond de dépenses mensuel utilisé',
            captionDefault: 'Plafond par défaut',
            captionSpending: 'Dépenses mensuelles à distance',
            valueUsed: (spent: string, limit: string) => `${spent} sur ${limit} utilisés`
          },
          window: {
            today: "Aujourd'hui",
            week: 'Cette semaine',
            month: 'Ce mois-ci',
            topTier: 'Grands modèles (mensuel)',
            barLabel: (title: string) => `${title} : usage inclus consommé`,
            captionPaused: "En pause : échec du paiement de l'abonnement",
            captionPausedOther: 'En pause : voir Facturation dans le Portail',
            captionTopTierUsedUp: 'Quota mensuel épuisé, les crédits couvrent le reste',
            captionTopTierUsedUpKeepGoingOff: 'Quota mensuel épuisé, les autres modèles inclus fonctionnent toujours',
            captionResetsIn: (duration: string) => `Réinitialisation dans ${duration}`,
            captionIncluded: 'Usage inclus',
            valueUsed: (percent: string) => `${percent} utilisé`
          }
        },
        planCard: {
          freeTier: 'Gratuit',
          chooseAction: 'Choisir ↗',
          adjustPlanAction: 'Ajuster le forfait ↗',
          unavailableCaption:
            'Les détails de l’abonnement sont indisponibles ; vous pouvez toujours ouvrir le portail.',
          downgradeCaption: (tierName: string, when: string) => `Passe à ${tierName} le ${when}.`,
          cancellationCaption: (when: string) => `Résiliation le ${when}.`,
          renewsCaption: (date: string) => `Renouvellement ${date}`,
          noSubscriptionCaption: 'Aucun abonnement actif — les modèles payants consomment les crédits rechargés.'
        }
      },
      errors: {
        consentRequired: {
          title: 'Confirmation de la carte requise',
          message: 'Confirmez cette carte pour les débits du terminal dans le portail'
        },
        insufficientScope: {
          title: 'Les dépenses à distance doivent être approuvées',
          message:
            'Cette action nécessite l’autorisation des dépenses à distance. Lancez une recharge pour l’autoriser, puis réessayez.'
        },
        remoteSpendingRevoked: {
          title: 'Les dépenses à distance ont été arrêtées',
          messageByAdmin: 'Un administrateur a arrêté les dépenses à distance pour ce terminal.',
          messageBySelf: 'Vous avez arrêté les dépenses à distance pour ce terminal.'
        },
        remoteSpendingReconnect: (who: string) =>
          `${who} Reconnectez-vous depuis Paramètres -> Gateway pour réautoriser cet appareil.`,
        sessionRevoked: {
          title: 'Session déconnectée',
          message: 'Votre session a été déconnectée. Reconnectez-vous depuis Paramètres → Gateway.'
        },
        cliBillingDisabled: {
          title: 'Les dépenses à distance sont désactivées',
          message:
            'Les dépenses à distance sont désactivées pour ce compte — un administrateur de facturation peut les activer depuis la page Hermes Agent du portail.'
        },
        roleRequired: {
          title: 'Rôle administrateur requis',
          message:
            'L’ajout de fonds nécessite un administrateur ou propriétaire de l’organisation. Demandez à un administrateur, ou gérez-le sur le portail.'
        },
        idempotencyConflict: {
          title: 'Lancez une nouvelle recharge',
          message: '🔴 Cette clé de paiement a déjà été utilisée pour un autre montant. Lancez une nouvelle recharge.'
        },
        noPaymentMethod: {
          title: 'Aucune carte enregistrée',
          message:
            '💳 Aucune carte enregistrée pour les débits du terminal. Configurez-en une sur le portail ' +
            '(les achats ponctuels de crédits n’enregistrent pas de carte réutilisable).'
        },
        orgAccessDenied: {
          title: 'Accès à l’organisation refusé',
          message: 'Ce jeton n’est lié à aucune organisation que vous pouvez gérer'
        },
        monthlyCapExceeded: {
          title: 'Plafond de dépenses mensuel atteint',
          messageReached: '🔴 Plafond de dépenses mensuel atteint.',
          messageHeadroom: (remaining: string) =>
            `🔴 Plafond de dépenses mensuel atteint — marge restante : ${remaining} $.`
        },
        rateLimited: {
          title: 'Trop de paiements pour le moment',
          message: (mins: number) =>
            mins > 0
              ? `🟡 Trop de paiements pour le moment (réessayez dans ~${mins} min). Il ne s’agit pas d’un échec de paiement.`
              : '🟡 Trop de paiements pour le moment. Il ne s’agit pas d’un échec de paiement.'
        },
        stripeUnavailable: {
          title: 'Stripe rencontre des difficultés',
          message: (mins: number) =>
            mins > 0
              ? `Stripe rencontre des difficultés — réessayez dans ~${mins} min`
              : 'Stripe rencontre des difficultés — réessayez sous peu'
        },
        upgradeCapExceeded: {
          title: 'Limite quotidienne de changements de forfait atteinte',
          message: 'Limite quotidienne de changements de forfait atteinte — réessayez demain'
        },
        endpointUnavailable: {
          title: 'Point de terminaison de facturation indisponible',
          message:
            'Le point de terminaison de facturation a renvoyé une réponse non JSON (il n’est peut-être pas disponible sur ce déploiement).'
        },
        timeout: {
          title: 'Délai de la requête de facturation dépassé',
          message: 'Délai de la requête de facturation dépassé.'
        },
        transport: {
          title: 'Échec de la connexion de facturation',
          message: 'La requête de facturation a échoué avant d’atteindre le gateway.'
        },
        default: {
          title: 'Échec de la requête de facturation',
          message: 'La requête de facturation a échoué.'
        }
      }
    },
    providers: {
      connectAccount: 'Connecter un compte',
      signInCheckFailed: 'Impossible de vérifier cette connexion',
      haveApiKey: 'Vous avez une clé API ?',
      intro:
        "Connectez-vous avec un abonnement — pas de clé API à copier. Hermes lance la connexion navigateur pour vous, directement dans l'application.",
      connected: 'Connecté',
      collapse: 'Réduire',
      connectAnother: 'Connecter un autre fournisseur',
      otherProviders: 'Autres fournisseurs',
      disconnect: 'Déconnecter',
      disconnectInTerminal: 'Déconnecter (exécute la commande de suppression dans le terminal)',
      removeConfirm: provider => `Supprimer ${provider} ?`,
      removeExternalGeneric: provider => `${provider} est géré par sa propre CLI — supprimez-le là-bas.`,
      openDefaultProfile: 'Ouvrir les comptes du profil par défaut',
      removeInherited: (provider, command) =>
        `${provider} est connecté via le profil par défaut ; déconnectez-le là-bas. \`${command}\` donne à ce profil une connexion qui lui est propre.`,
      removeKeyManaged: provider => `${provider} est configuré depuis une clé API. Supprimez-le depuis les clés API.`,
      removeTerminalConfirm: (provider, command) =>
        `Déconnecter ${provider} ? Cela exécute « ${command} » dans le terminal pour effacer l'identifiant.`,
      removeTerminalRunning: provider => `Exécution de la déconnexion ${provider} dans le terminal…`,
      removedTitle: 'Compte supprimé',
      removedMessage: provider => `${provider} a été supprimé.`,
      revokeFailedTitle: 'Identifiants locaux supprimés — échec de la révocation distante',
      revokeFailedMessage: provider => `La connexion locale à ${provider} a été supprimée, mais la révocation distante a échoué.`,
      revokeFailedMessageWithUrl: (provider, url) => `La connexion locale à ${provider} a été supprimée, mais la révocation distante a échoué. Révoquez l'accès sur ${url}.`,
      manageConnections: 'Gérer les applications connectées',
      signOutLocal: 'Se déconnecter sur cet appareil',
      disconnectAccount: 'Dissocier le compte',
      signOutConfirm: 'Les autres appareils connectés à ce compte restent connectés.',
      disconnectConfirm: 'Cela révoque l\'accès de Hermes auprès du fournisseur et supprime les identifiants de cet appareil.',
      failedRemove: provider => `Impossible de supprimer ${provider}`,
      noProviderKeys: 'Aucune clé API de fournisseur disponible.',
      searchKeys: 'Rechercher des fournisseurs…',
      noKeysMatch: 'Aucun fournisseur ne correspond à votre recherche.',
      localEndpoint: {
        title: 'Point de terminaison local / personnalisé',
        description:
          "Pointez Hermes vers n'importe quel point de terminaison compatible OpenAI (Zyphra, vLLM, llama.cpp, Ollama, etc)."
      },
      loading: 'Chargement des fournisseurs...'
    },
    sessions: {
      loading: 'Chargement des sessions archivées…',
      archivedTitle: 'Sessions archivées',
      archivedIntro:
        'Les conversations archivées sont masquées de la barre latérale mais conservent tous leurs messages. Alt/⌥+Maj/⇧-clic sur une conversation de la barre latérale pour l’archiver.',
      emptyArchivedTitle: "Rien d'archivé",
      emptyArchivedDesc: 'Archivez une conversation pour la masquer ici.',
      unarchive: 'Restaurer',
      deletePermanently: 'Supprimer définitivement',
      messages: count => `${count} ${count === 1 ? 'message' : 'messages'}`,
      restored: 'Restauré',
      deleteConfirm: title => `Supprimer définitivement « ${title} » ? Cela ne peut pas être annulé.`,
      autoArchiveTitle: 'Auto-archiver les conversations inactives',
      autoArchiveDesc:
        "Archivez automatiquement les conversations que vous n'avez pas touchées depuis un moment. Les conversations épinglées ne sont jamais archivées et rien n'est supprimé — les conversations archivées se déplacent simplement ici.",
      autoArchiveDaysLabel: 'Archiver après',
      autoArchiveDaysUnit: "jours d'inactivité",
      autoArchiveFailed: "Impossible de mettre à jour l'auto-archivage",
      defaultDirTitle: 'Répertoire de projet par défaut',
      defaultDirDesc:
        'Les nouvelles sessions commencent dans ce dossier sauf si vous en choisissez un autre. Laissez-le non défini pour utiliser votre répertoire personnel.',
      defaultDirUpdated: shortcut =>
        `Répertoire de projet par défaut mis à jour — commencez une nouvelle conversation${shortcut ? ` (${shortcut})` : ''} pour qu'il prenne effet`,
      defaultsTo: label => `Par défaut : ${label}.`,
      change: 'Modifier',
      choose: 'Choisir',
      clear: 'Effacer',
      notSet: 'Non défini',
      failedLoad: 'Impossible de charger les sessions archivées',
      unarchiveFailed: 'Échec de la restauration',
      deleteFailed: 'Échec de la suppression',
      updateDirFailed: 'Impossible de mettre à jour le répertoire par défaut',
      clearDirFailed: 'Impossible de vider le répertoire par défaut'
    },
    backup: {
      sourceChanged: 'L’adresse source a changé ou n’a pas pu être vérifiée. Recommencez pour confirmer la source avant le transfert.',
      allowAccessTitle: 'Autoriser l’accès à vos machines Hermes Cloud',
      allowAccessHelp: 'Vous êtes connecté à Nous Portal. Autorisez une fois ce Hermes à ouvrir vos machines Hermes Cloud, et elles apparaîtront ici.',
      allowAccess: 'Autoriser l’accès à vos machines Hermes Cloud',
      machinesNotListed: 'Impossible de lister vos machines cloud pour le moment.',
      newAgentTitle: 'Nouvelle machine cloud',
      pitchTitle: 'Pourquoi passer à Hermes Cloud ?',
      pitchPoints: [
        'Toujours actif : vos agents continuent de travailler, de répondre et d’exécuter leurs routines quand cet ordinateur est en veille ou éteint.',
        'Fluide dans l’app mobile : discutez avec les mêmes agents, historique compris, depuis votre téléphone.',
        'Les mêmes agents partout : bureau, web et mobile parlent tous au même endroit.',
        'Votre ordinateur reste tel quel : cela copie vos agents, sans les lui retirer.'
      ],
      agentsTitle: 'Agents à copier',
      collision: (cloud, name) => `${cloud} a déjà un agent nommé ${name}. Choisissez un nouveau nom pour celui-ci.`,
      invalidName: 'Utilisez des minuscules, des chiffres, - et _ (pas « default »).',
      duplicateName: 'Un autre agent d’ici reçoit déjà ce nom.',
      renameLabel: agent => `Nouveau nom pour ${agent}`,
      copyAgents: (count, cloud) => `Copier ${count} ${count === 1 ? 'agent' : 'agents'} vers ${cloud}`,
      doneAgents: (count, cloud) =>
        `${count} ${count === 1 ? 'agent est' : 'agents sont'} désormais sur ${cloud}, à côté de ceux qui y étaient.`,
      signInsAgain: (providers, cloud) =>
        `Reconnectez-vous sur ${cloud} à ${providers} : les connexions ne quittent jamais cet ordinateur.`,
      notAdded: (name, error) => `Non ajouté : ${name}. ${error}`,
      unavailableHere:
        'Indisponible pour cet agent : ses réglages sont stockés dans une configuration distante plutôt que dans un fichier de réglages sur sa machine, et la sauvegarde comme le transfert copient ce fichier.'
    },
    toolsets: {
      loadingConfig: 'Chargement de la configuration',
      savedTitle: 'Identifiant enregistré',
      savedMessage: key => `${key} mis à jour.`,
      removedTitle: 'Identifiant supprimé',
      removedMessage: key => `${key} supprimé.`,
      failedSave: key => `Échec de l'enregistrement de ${key}`,
      failedRemove: key => `Échec de la suppression de ${key}`,
      failedReveal: key => `Échec de l'affichage de ${key}`,
      removeConfirm: key => `Supprimer ${key} de .env ?`,
      set: 'Définir',
      notSet: 'Non défini',
      selectedTitle: 'Fournisseur sélectionné',
      selectedMessage: provider => `${provider} est maintenant actif.`,
      failedSelect: provider => `Échec de la sélection de ${provider}`,
      failedLoad: 'Échec du chargement de la configuration des outils',
      noProviderOptions:
        "Cet ensemble d'outils n'a pas d'options de fournisseur — activez-le et il fonctionne avec votre configuration actuelle.",
      noProviders: "Aucun fournisseur n'est disponible pour cet ensemble d'outils pour le moment.",
      ready: 'Prêt',
      needsSignIn: 'Nécessite une connexion',
      needsSetup: 'Nécessite une configuration',
      activeBackend: 'Actif',
      activeBackendHint: "Il s'agit de votre backend actif",
      useBackend: 'Utiliser ce backend',
      nousIncluded: 'Inclus avec un abonnement Nous — connectez-vous au portail Nous pour activer.',
      nousAuthNeededTitle: 'Se connecter au portail Nous',
      nousAuthNeededMessage: provider =>
        `${provider} est enregistré mais ne s'activera pas tant que vous ne vous serez pas connecté au portail Nous.`,
      nousAuthSignIn: 'Se connecter',
      nousAuthDoneTitle: 'Portail Nous connecté',
      nousAuthDoneMessage: "Vos backends d'abonnement sont maintenant actifs.",
      nousAuthFailed: "La connexion au portail Nous n'a pas été terminée",
      nousAuthFailedMessage: 'Réessayez.',
      nousAuthTryAgain: 'Réessayer',
      oauthAuthDoneTitle: provider => `${provider} connecté`,
      oauthAuthDoneMessage: 'Connexion terminée. Ce backend est prêt à être utilisé.',
      oauthAuthFailed: provider => `La connexion à ${provider} n’a pas abouti`,
      noApiKeyRequired: 'Aucune clé API requise.',
      postSetupHint: step =>
        `Ce backend nécessite une installation unique (${step}). S'exécute sur cette machine — peut prendre quelques minutes.`,
      postSetupInstalledHint: 'Installé. Relancez la configuration uniquement si quelque chose est cassé.',
      postSetupRun: 'Exécuter la configuration',
      postSetupRerun: 'Relancer la configuration',
      postSetupInstalled: 'Installé',
      postSetupRunning: 'Installation…',
      postSetupStarting: 'Démarrage…',
      postSetupCompleteTitle: 'Configuration terminée',
      postSetupCompleteMessage: step => `${step} installé.`,
      postSetupErrorTitle: 'Configuration terminée avec des erreurs',
      postSetupErrorMessage: step => `Consultez le journal ${step}.`,
      postSetupOpenLogs: 'Ouvrir les journaux',
      postSetupRunAgain: 'Relancer',
      postSetupFailed: step => `Échec de l'exécution de la configuration ${step}`,
      webSearchActive: backend => `Recherche : ${backend}`,
      webExtractActive: backend => `Extraction : ${backend}`,
      webCapabilityUnset: 'non défini',
      webUseForSearch: 'Utiliser pour la recherche',
      webUseForExtract: "Utiliser pour l'extraction",
      webUsedForSearch: 'Backend de recherche',
      webUsedForExtract: "Backend d'extraction",
      webCapabilitySelectedMessage: (provider, capability) =>
        `${provider} gère maintenant ${capability === 'search' ? 'la recherche web' : 'l’extraction de contenu web'}.`,
      failedSelectCapability: provider => `Échec de la définition de ${provider}`,
      loadingModels: 'Chargement du catalogue de modèles...',
      modelSectionTitle: 'Modèle',
      modelCount: count => `${count} modèle${count === 1 ? '' : 's'}`,
      modelInUse: 'En utilisation',
      modelDefault: 'par défaut',
      modelInactiveHint: "Sélectionnez d'abord ce backend pour changer son modèle.",
      modelSelectedTitle: 'Modèle sélectionné',
      modelSelectedMessage: model => `${model} s'applique aux nouvelles sessions.`,
      failedSelectModel: model => `Échec de la sélection de ${model}`,
      terminalBackend: {
        sectionTitle: "Backend d'exécution",
        loading: "Vérification des backends d'exécution…",
        failedLoad: 'Impossible de charger les backends de terminal',
        ready: 'Prêt',
        needsSetup: 'Nécessite une configuration',
        unavailable: 'Indisponible',
        inUse: 'En utilisation',
        selectedTitle: 'Backend sélectionné',
        selectedMessage: backend =>
          `Les commandes de terminal s'exécutent maintenant via ${backend}. S'applique aux nouvelles sessions.`,
        failedSelect: backend => `Échec de la sélection de ${backend}`,
        needsSetupHint:
          'Ce backend est sélectionné sans configuration complète — les commandes échoueront tant que la configuration n’est pas terminée.',
        needsSetupConfirmTitle: (backend: string) => `Sélectionner ${backend} quand même ?`,
        needsSetupConfirmDescription: (detail: string) =>
          `${detail} Les sessions démarrées après ce changement n’auront ni outils de terminal ni outils de fichiers tant que la configuration n’est pas terminée.`,
        needsSetupConfirmDescriptionGeneric:
          'Ce backend n’est pas encore configuré. Les sessions démarrées après ce changement n’auront ni outils de terminal ni outils de fichiers tant que la configuration n’est pas terminée.',
        needsSetupConfirmAction: 'Sélectionner quand même',
        unavailableTitle: 'Commandes de terminal indisponibles',
        unavailableMessage: backend =>
          `Hermes ne peut pas exécuter de commandes shell pour le moment : ${backend} n'est pas prêt. Passez en Local ou terminez la configuration de ${backend}, puis réessayez.`,
        openBackendSettings: 'Ouvrir les paramètres du terminal',
        useLocal: 'Utiliser Local',
        switchedToLocal:
          "Les commandes de terminal s'exécutent maintenant localement. S'applique aux nouvelles sessions."
      },
      browserRealProfile: {
        unavailable:
          "Indisponible : la machine qui exécute Hermes n'a ni Chrome, ni Edge, ni Brave, ni Chromium comme navigateur par défaut, il n'y a donc aucun profil à copier. Les agents cloud n'en ont jamais.",
        unavailableNoProfile:
          "Pas encore disponible : le navigateur par défaut de la machine qui exécute Hermes n'a jamais été ouvert, il n'a donc aucun profil à copier. Ouvrez-le une fois pour en créer un, puis revenez.",
        label: 'Utiliser mon profil de navigateur réel',
        description:
          "Copie les identifiants de connexion et les cookies de votre navigateur dans un instantané géré que l'agent utilise pour naviguer, et connecte aussi le navigateur intégré avec eux. Votre profil actif n'est jamais ouvert directement. S'applique aux nouvelles sessions.",
        enabledTitle: 'Navigation avec le profil réel activée',
        enabledMessage: 'Les nouvelles sessions utiliseront un instantané de votre profil de navigateur.',
        disabledTitle: 'Navigation avec le profil réel désactivée',
        disabledMessage:
          "L'instantané du profil sera supprimé et le navigateur intégré en sera déconnecté ; les nouvelles sessions utiliseront un navigateur vierge.",
        failedSave: "Impossible d'enregistrer le paramètre du profil réel",
        reimportSignins: 'Réimporter les connexions',
        importingSignins: 'Importation des connexions…',
        signinsImportedTitle: 'Connexions du navigateur intégré',
        signinsImported: count =>
          `Navigateur intégré connecté avec ${count} cookie${count === 1 ? '' : 's'} de votre profil de navigateur.`,
        signinsRemote:
          "Ce backend s'exécute sur une autre machine, son profil de navigateur n'est donc pas importé dans le navigateur intégré.",
        signinsFailed: "Impossible d'importer les connexions dans le navigateur intégré",
        picker: {
          browserLabel: 'Navigateur',
          browserDescription: "Le navigateur installé dont l'agent utilise les connexions.",
          profileLabel: 'Profil du navigateur',
          profileDescription: "Le profil de ce navigateur. Ses cookies déterminent les comptes auxquels l'agent est connecté.",
          systemDefault: 'Navigateur par défaut',
          systemDefaultNamed: (browser: string) => `Navigateur par défaut (${browser})`,
          lastUsed: 'Dernier utilisé',
          lastUsedNamed: (profile: string) => `Dernier utilisé (${profile})`,
          notInstalled: 'Non installé',
          noProfile: 'Jamais ouvert',
          noAccess: 'Accès refusé',
          noAccessHelp: (browser: string) =>
            `Hermes ne peut pas lire les fichiers de ${browser}. Corrigez leurs autorisations ou choisissez un autre navigateur.`,
          failedLoad: 'Impossible de lister les navigateurs de cette machine',
          browsingAs: (target: string) => `Navigue en tant que ${target}`
        },
        prompt: {
          title: 'Restez connecté à vos sites',
          body: 'Autorisez Hermes à naviguer avec un instantané de votre profil de navigateur afin que les sites s\'ouvrent avec vos sessions déjà connectées, pour l\'agent et dans le navigateur intégré.',
          bulletSnapshot: 'Les cookies et identifiants de connexion sont copiés dans un instantané géré.',
          bulletLiveProfile: "Votre profil de navigateur actif n'est jamais ouvert directement.",
          bulletLocal: 'Rien ne quitte cet ordinateur.',
          bulletTarget: (target: string) => `Utilise ${target}. Modifiable à tout moment dans les paramètres.`,
          dontShowAgain: 'Ne plus afficher',
          notNow: 'Pas maintenant',
          enable: 'Utiliser mon profil'
        }
      }
    }
  },
  skills: {
    inventoryScopeHint:
      'Les installations concernent l’agent et l’ordinateur sélectionnés. L’activation des outils et les réglages propres à chaque agent se gèrent dans ses paramètres. Les comptes de connecteurs hébergés sont partagés par les agents utilisant le même compte Nous.',
    agentScopeHint:
      'Les modifications s’appliquent uniquement à cet agent. Les conversations existantes conservent leurs outils actuels.',
    toolSecretsHint:
      'Clés API, points de terminaison et fournisseurs utilisés par cet agent. Les connexions aux fournisseurs peuvent être partagées entre agents ; les comptes de connecteurs hébergés sont partagés par les agents utilisant le même compte Nous.',
    openAgentSettings: 'Paramètres du profil',
    openToolLibrary: 'Parcourir la bibliothèque d’outils',
    remotePluginHint:
      'Ouvrez ce profil sur son gateway pour gérer ses plugins. L’installation des plugins utilise le gateway connecté.',
    showAllToolsets: (count: number) => `Afficher les ${count}`,
    tabSkills: 'Skills',
    tabToolsets: 'Outils',
    configuringProfile: 'Configuration de :',
    all: 'Tout',
    searchSkills: 'Rechercher des skills...',
    searchToolsets: 'Rechercher des outils...',
    refresh: 'Actualiser les skills',
    refreshing: 'Actualisation des skills',
    loading: 'Chargement des capacités...',
    noSkillsTitle: 'Aucun skill trouvé',
    noSkillsDesc: 'Essayez une recherche plus large ou une catégorie différente.',
    noToolsetsTitle: "Aucun ensemble d'outils trouvé",
    noToolsetsDesc: 'Essayez une requête de recherche plus large.',
    noDescription: 'Aucune description.',
    configured: 'Configuré',
    needsKeys: 'Nécessite des clés',
    visionModelHint:
      "La vision utilise votre configuration de modèle auxiliaire — le modèle capable d'images est choisi là-bas, pas par fournisseur ici.",
    visionModelLink: 'Choisissez le modèle de vision dans Paramètres → Modèles',
    toolsetsEnabled: (enabled, total) => `${enabled}/${total} ensembles d'outils activés`,
    configureToolset: label => `Configurer ${label}`,
    toggleToolset: (label, enabled) => `${enabled ? 'Activer' : 'Désactiver'} l'ensemble d'outils ${label}`,
    skillsLoadFailed: 'Échec du chargement des skills',
    toolsetsRefreshFailed: "Échec de l'actualisation des ensembles d'outils",
    skillEnabled: 'Skill activé',
    skillDisabled: 'Skill désactivé',
    toolsetEnabled: "Ensemble d'outils activé",
    toolsetDisabled: "Ensemble d'outils désactivé",
    appliesToNewSessions: name => `${name} s'applique aux nouvelles sessions.`,
    failedToUpdate: name => `Échec de la mise à jour de ${name}`,
    sortMostUsed: 'Plus utilisés',
    sortAlpha: 'A–Z',
    sortMostUsedDesc: '↓ Plus utilisés',
    sortLeastUsedAsc: '↑ Moins utilisés',
    enableAll: 'Tout activer',
    disableAll: 'Tout désactiver',
    disableUnused: 'Désactiver les inutilisés',
    bulkUpdated: count => `${count} ${count === 1 ? 'élément' : 'éléments'} mis à jour pour les nouvelles sessions.`,
    bulkNoChange: 'Rien à changer.',
    usageCount: count => `utilisé ${count}×`,
    provenance: {
      agent: 'Appris',
      bundled: 'Intégrés',
      hub: 'Hub'
    },
    emptyNoneFound: noun => `Aucun ${noun} trouvé`,
    emptyNothingMatches: query => `Rien ne correspond à « ${query} ».`,
    emptyNoneAvailable: noun => `Aucun ${noun} disponible pour le moment.`,
    changesApplyNewSessions: "Les modifications s'appliquent aux nouvelles sessions.",
    skillUpdated: 'Skill mis à jour',
    edit: 'Modifier',
    lock: 'Verrouiller',
    locked: 'Verrouillé',
    lockHint:
      'L’agent ne peut pas modifier ce skill tant qu’il est verrouillé. Vous pouvez toujours le modifier vous-même.',
    unlockedHint:
      'Verrouillez-le pour que l’agent ne puisse pas modifier ce skill. Vous pouvez toujours le modifier vous-même.',
    archive: 'Archiver',
    skillArchivedTitle: 'Skill archivé',
    skillArchivedMessage: 'Restaurable via hermes curator restore.',
    tabPlugins: 'Plugins',
    plugins: {
      agentTitle: "Plugins de l'agent",
      agentBlurb:
        "Étendez l'agent du profil sélectionné avec des outils, hooks et fournisseurs. Les changements prennent effet après le redémarrage du gateway.",
      pageBlurb:
        'Un plugin peut étendre cette application, l’agent ou les deux — chaque moitié a son propre interrupteur.',
      halfDesktop: 'Desktop',
      halfDesktopHint: 'cette application, identique pour tous les profils',
      halfAgent: 'Agent',
      halfAgentIn: profile => `Agent dans ${profile}`,
      defaultProfile: 'Hermes (par défaut)',
      kindAgent: 'Agent',
      kindDesktop: 'Desktop',
      kindBoth: 'Agent + Desktop',
      installAgentHere: 'Installer ici',
      installAgentHereTip: profile =>
        `La partie Desktop est chargée dans cette application, mais la partie agent n'est pas installée dans ${profile}. Installez-la dans ce profil.`,
      installAgentHereNoOrigin:
        "La partie agent n'est pas installée dans ce profil et ce paquet a été copié manuellement, sans entrée de catalogue ni dépôt Git. Copiez son dossier dans le profil ou réinstallez-le depuis Git.",
      desktopHalfPending: 'copie…',
      desktopHalfPendingTip:
        "Ce paquet contient une partie Desktop qui n'a pas encore été copiée dans l'application. Relancez l'analyse ou redémarrez l'application.",
      desktopHalfRemote: 'indisponible (backend distant)',
      desktopHalfRemoteTip:
        'La moitié bureau de ce paquet se trouve sur le disque du backend distant, que cette application ne peut pas lire. Pour l’utiliser ici, lancez Installer depuis Git avec l’URL du dépôt du paquet et la cible Bureau cochée — cela clone la moitié bureau sur cette machine.',
      emptyAll: 'Aucun plugin pour le moment.',
      empty: "Aucun plugin d'agent installé pour ce profil.",
      emptyHint: 'Parcourez le catalogue ci-dessous pour installer un plugin vérifié en un clic.',
      loadFailed: "Impossible de charger les plugins de l'agent",
      toggleFailed: name => `Impossible de modifier l'état de ${name}`,
      restartRequired: 'Redémarrage requis',
      restartRequiredTip: 'Redémarrez Hermes pour que ce plugin prenne effet.',
      restartRequiredToast: (name: string) => `${name} est activé. Redémarrez Hermes pour qu’il prenne effet.`,
      restartRequiredBanner: (count: number, names: string) =>
        count === 1
          ? `${names} nécessite un redémarrage de Hermes pour prendre effet.`
          : `${count} plugins nécessitent un redémarrage de Hermes pour prendre effet : ${names}.`,
      toolsetOn: (name: string, profile: string) => `Outils agent de ${name} activés pour ${profile}`,
      toolsetOff: (name: string, profile: string) => `Outils agent de ${name} désactivés pour ${profile}`,
      toolsetToggleFailed: (name: string) =>
        `Impossible de modifier les outils agent de ${name} ; le panneau Desktop reste inchangé`,
      legacyBackend: 'Ce backend est trop ancien pour gérer les plugins depuis cet écran ; mettez Hermes à jour.',
      portableBadge: 'portable',
      serverStates: {
        connected: 'connecté',
        app_not_running: 'application non lancée',
        hermes_not_connected: 'connexion MCP manquante',
        endpoint_unavailable: 'point de terminaison indisponible',
        no_interactive_session: 'aucune session interactive',
        version_too_old: 'version trop ancienne',
        missing_app: 'application manquante',
        unsupported_gpu: 'GPU non prise en charge',
        unknown: 'état inconnu'
      },
      alreadyInstalled: (name: string) => `${name} est déjà installé dans ce profil.`,
      catalogProvenance: (sha: string) =>
        `Installé depuis le catalogue Hermes${sha ? ` au commit épinglé ${sha}` : ''}.`,
      pinnedProvenance: (sha: string) =>
        `Épinglé au commit ${sha}. Les mises à jour sont refusées tant qu’il n’est pas réinstallé avec un nouvel épinglage.`,
      pinnedBadge: (sha: string) => `épinglé @ ${sha}`,
      ...frPluginUpdate,
      ...frPluginUpdateAll,
      ...frDesktopHalf,
      ...frPluginPreviewAccess,
      uninstall: 'Désinstaller',
      uninstallTip: (name: string, profile: string) => `Désinstaller ${name} de ${profile}`,
      uninstallConfirmTitle: (name: string) => `Désinstaller ${name} ?`,
      uninstallConfirmBody: (name: string, profile: string) =>
        `Cette action supprime les fichiers du plugin du profil ${profile}. Toute moitié bureau fournie est supprimée avec lui. Réinstallez-le depuis le catalogue ou depuis Git à tout moment.`,
      uninstallFailed: (name: string) => `Impossible de désinstaller ${name}`,
      uninstalled: (name: string) => `${name} désinstallé. Redémarrez le gateway pour le décharger.`,
      uninstallDesktopTip: (name: string) => `Désinstaller ${name} de cette application`,
      uninstallDesktopConfirmBody: (name: string) =>
        `Cette action supprime ${name} du dossier desktop-plugins de cet ordinateur et le décharge immédiatement. Réinstallez-le depuis Git ou remettez le dossier en place à tout moment.`,
      uninstalledDesktop: (name: string) => `${name} désinstallé.`,
      deepLinkErrorTitle: 'Lien d’installation de plugin refusé',
      deepLinkCatalogInvalidName: 'Le nom de catalogue du lien est manquant ou invalide.',
      deepLinkCatalogUnknown: (name: string) =>
        `\u00AB\u00A0${name}\u00A0\u00BB ne figure pas dans le catalogue de plugins Hermes. Rien n’a été installé.`,
      deepLinkCatalogUnavailable:
        'Impossible de charger le catalogue de plugins Hermes. Vérifiez votre connexion et rouvrez le lien.',
      settingsToggle: (name: string) => `Paramètres : ${name}`,
      settingsForm: {
        save: 'Enregistrer les paramètres',
        saved: (name: string) => `Paramètres de ${name} enregistrés.`,
        saveFailed: (name: string) => `Impossible d’enregistrer les paramètres de ${name}`,
        required: 'Obligatoire',
        secretSet: '•••••••• (défini)',
        secretStoredAs: (env: string) =>
          `Stocké dans le .env du profil sous ${env}, jamais dans config.yaml ; laissez vide pour conserver la valeur actuelle.`
      }
    },
    officialCatalog: "Disponibles à l'installation",
    officialPill: 'Officiel',
    hub: {
      searchPlaceholder: 'Rechercher dans le hub de skills',
      search: 'Rechercher',
      searching: 'Recherche...',
      connectingHubs: 'Connexion aux hubs de skills...',
      connectedHubs: 'Hubs connectés :',
      featured: 'Skills en vedette',
      landingHint:
        "Recherchez dans le hub pour parcourir les skills installables depuis l'index officiel, GitHub et les sources communautaires.",
      noResults: 'Aucun skill correspondant trouvé dans le hub.',
      resultCount: (count, ms) => `${count} résultat${count === 1 ? '' : 's'}${ms !== null ? ` en ${ms} ms` : ''}`,
      timedOut: sources => `Expiration : ${sources}`,
      installed: 'Installé',
      install: 'Installer',
      installing: 'Installation...',
      uninstall: 'Désinstaller',
      uninstalling: 'Désinstallation...',
      updateAll: 'Mettre à jour les installés',
      updating: 'Mise à jour...',
      preview: 'Aperçu',
      scan: 'Analyser',
      scanning: 'Analyse...',
      close: 'Fermer',
      files: 'Fichiers',
      noReadme: "Ce skill n'a pas d'aperçu SKILL.md.",
      trust: {
        builtin: 'intégré',
        trusted: 'approuvé',
        community: 'communauté'
      },
      verdictSafe: 'Sûr',
      verdictCaution: 'Prudence',
      verdictDangerous: 'Dangereux',
      policyAllow: 'Installation autorisée',
      policyAsk: "Réviser avant d'installer",
      policyBlock: 'Installation bloquée par la politique',
      findings: count => `${count} résultat${count === 1 ? '' : 's'} de scan`,
      noFindings: 'Aucun résultat de scan de sécurité.',
      installStarted: name => `Installation de ${name}...`,
      uninstallStarted: name => `Désinstallation de ${name}...`,
      uninstallConfirmTitle: name => `Retirer ${name} ?`,
      uninstallConfirmBody: name =>
        `${name} sera retiré de cet agent. Vous pourrez le réinstaller depuis le hub de skills plus tard.`,
      updateOneUnsupported:
        'Le Hermes sur lequel tourne cet agent est trop ancien pour mettre à jour un seul skill. Utilisez « Mettre à jour les installés » ou mettez ce Hermes à jour.',
      updateSkillStarted: name => `Mise à jour de ${name}...`,
      updateStarted: 'Mise à jour des skills installés...',
      actionFailed: "Échec de l'action du skill",
      installBlockedTitle: name => `Impossible d'installer ${name}`,
      installBlockedMessage: (findings, unverified) =>
        `Le scan de sécurité a signalé ${findings > 0 ? `${findings} élément${findings === 1 ? '' : 's'}` : 'des motifs risqués'} à examiner${unverified ? " et le skill provient d'une source non vérifiée" : ''}. Consultez le scan avant de décider si vous faites confiance à l'auteur.`,
      viewScan: 'Voir le scan',
      openLog: 'Ouvrir le journal',
      actionLog: "Journal d'action",
      alreadyInstalled: name => `« ${name} » est déjà installé`,
      loadFailed: 'Échec du chargement du hub de skills',
      previewFailed: "Échec de l'aperçu du skill",
      scanFailed: 'Échec du scan de sécurité',
      searchFailed: 'Échec de la recherche dans le hub'
    }
  },
  starmap: {
    title: 'Graphique de mémoire',
    subtitle: (nodes, clusters) => `${nodes} skills dans ${clusters} catégories`,
    close: 'Fermer le graphique de mémoire',
    refresh: 'Actualiser',
    memory: 'Mémoire',
    filterAll: 'Tout',
    filterUsed: 'Utilisés',
    filterLearned: 'Appris',
    viewGraph: 'Graphique',
    loadFailed: 'Impossible de charger le graphique de mémoire',
    loading: 'Chargement…',
    emptyTitle: "Rien d'appris pour le moment",
    emptyDesc:
      'Au fur et à mesure que Hermes construit des skills et des mémoires pour votre travail, ils apparaissent ici.',
    share: 'Partager la carte',
    shareHint:
      'Copiez le code pour partager cette carte, ou collez-en un pour le charger. Il inclut uniquement la disposition, pas votre texte de mémoire ou de skill.',
    shareTitle: 'Importer / exporter la carte',
    sharePlaceholder: 'Collez un code de carte…',
    copy: 'Copier le code de la carte',
    copied: 'Copié !',
    importMap: 'Importer une carte',
    importBtn: 'Charger',
    importEmpty: 'Collez un code de carte pour le charger.',
    importSuccess: nodes => `Carte chargée avec ${nodes} ${nodes === 1 ? 'nœud' : 'nœuds'}.`,
    importedBadge: 'carte importée',
    resetToMine: 'Retour à ma carte'
  },
  agents: {
    extendedTranscript: 'Transcription étendue',
    transcriptTruncated: 'Affichage des 16 Kio les plus récents',
    transcriptUnavailable: 'Transcription en direct indisponible',
    close: 'Fermer les agents',
    title: 'Arbre de création',
    subtitle: 'Activité en direct des sous-agents pour le tour en cours.',
    emptyTitle: 'Aucun sous-agent en direct',
    emptyDesc: 'Quand un tour délègue du travail, les sous-agents diffusent leur progression ici.',
    running: 'En cours',
    failed: 'Échoué',
    done: 'Terminé',
    streaming: 'Diffusion',
    files: 'Fichiers',
    moreFiles: count => `+${count} fichiers supplémentaires`,
    moreAgents: count => `+${count} agents supplémentaires`,
    queued: 'En attente',
    waitingActivity: "En attente d'activité",
    steer: 'Orienter',
    steerPlaceholder: 'Instructions pour ce sous-agent',
    steerQueued: 'Instructions prévues au prochain point de contrôle',
    stopRequested: 'Arrêt demandé',
    requestRejected: "Le sous-agent n'a pas accepté la demande",
    requestUnconfirmed: 'Envoi non confirmé. Vérifiez la progression du sous-agent avant de renvoyer la demande.',
    steerUnavailable: "La version de Hermes qui héberge cette conversation ne peut pas guider les sous-agents. Mettez-le à jour là où elle s'exécute.",
    stopUnavailable: "La version de Hermes qui héberge cette conversation ne peut pas arrêter un seul sous-agent. Mettez-le à jour là où elle s'exécute, ou arrêtez tout le tour.",
    delegation: index => `Délégation ${index}`,
    workers: count => `${count} travailleurs`,
    workersActive: count => `${count} actifs`,
    agentsCount: count => `${count} ${count === 1 ? 'agent' : 'agents'}`,
    activeCount: count => `${count} actifs`,
    failedCount: count => `${count} échoués`,
    toolsCount: count => `${count} outil${count > 1 ? 's' : ''}`,
    filesCount: count => `${count} fichiers`,
    updatedAgo: age => `mis à jour il y a ${age}`,
    ageNow: 'maintenant',
    ageSeconds: seconds => `il y a ${seconds}s`,
    ageMinutes: minutes => `il y a ${minutes}m`,
    ageHours: hours => `il y a ${hours}h`,
    ageDays: days => `il y a ${days}j`,
    durationSeconds: seconds => `${seconds}s`,
    durationMinutes: (minutes, seconds) => `${minutes}m ${seconds}s`,
    tokens: value => `${value} tok`
  },
  commandCenter: {
    close: 'Fermer le centre de commandes',
    paletteTitle: 'Palette de commandes',
    back: 'Retour',
    searchPlaceholder: 'Rechercher des sessions, vues et actions',
    goTo: 'Aller à',
    goToSession: 'Aller à la session',
    branches: 'Branches',
    projects: 'Projets',
    openFolder: 'Ouvrir un dossier en tant que projet…',
    openFolderAt: path => `Ouvrir le dossier en tant que projet — ${path}`,
    newSessionInProject: project => `Nouvelle session dans ${project}`,
    commands: 'Commandes',
    startInBranch: branch => `Nouvelle conversation dans ${branch}`,
    commandCenter: 'Centre de commandes',
    appearance: 'Apparence',
    settings: 'Paramètres',
    allAgents: 'Tous les agents',
    agentLabel: 'Agent',
    portalBilling: 'La facturation et les crédits sont gérés dans le portail',
    status: 'État',
    troubleshooting: 'Dépannage',
    logs: 'Journaux',
    thisDevice: 'Cet appareil',
    activeChats: 'Discussions actives',
    versionLabel: 'Version',
    changeTheme: 'Changer le thème',
    changeColorMode: 'Changer le mode couleur…',
    pets: {
      title: 'Animaux de compagnie',
      placeholder: 'Rechercher des animaux…',
      loading: 'Chargement de la galerie petdex…',
      error: "Impossible d'atteindre la galerie petdex…",
      staleBackend: 'Redémarrez Hermes pour utiliser les animaux — le backend précède cette fonctionnalité.',
      empty: 'Aucun animal correspondant.',
      turnOff: 'Éteindre',
      turnOn: 'Allumer',
      installed: 'Installé',
      generatedTag: 'Généré',
      adoptFailed: "Impossible d'adopter cet animal.",
      toggleFailed: enabled => `Impossible d'${enabled ? 'activer' : 'désactiver'} l'animal.`,
      noneAvailable: "Aucun animal disponible — choisissez-en un ci-dessous pour l'installer.",
      otherConnection: machine => `Cette discussion s'exécute sur ${machine}. Passez à ${machine} pour changer son animal.`,
      unclearConnection: "Impossible de savoir sur quelle machine cette discussion s'exécute. Ouvrez une autre discussion pour changer l'animal.",
      madeElsewhere: machine => `Cet animal a été créé sur ${machine}. Passez à ${machine} pour le terminer.`
    },
    generatePet: {
      title: 'Générer un animal',
      placeholder: 'Décrivez un animal à générer…',
      promptHint: 'Saisissez une description, puis appuyez sur Entrée pour générer quatre apparences.',
      readyHint: 'Appuyez sur Entrée pour générer quatre apparences à partir de votre description.',
      generate: 'Générer',
      generating: 'Génération…',
      retry: 'Réessayer',
      hatch: 'Éclore',
      spawning: 'Création…',
      hatching: 'Éclosion de votre animal…',
      hatchingSub: 'Donner vie…',
      hatched: 'Il est éclos !',
      hatchRow: (_state, done, total) => `Dessin de l'image ${done} sur ${total}…`,
      hatchComposing: 'Assemblage…',
      hatchSaving: 'Presque terminé…',
      namePlaceholder: 'Nommez votre animal',
      staleBackend: 'Mettez à jour Hermes pour générer des animaux…',
      backgroundHint: "Vous pouvez fermer — Hermes vous notifiera quand c'est terminé.",
      slowProviderHint: 'Cela peut prendre plusieurs minutes',
      remix: 'Remixer',
      remixConfirmTitle: 'Remixer cette apparence ?',
      remixConfirmBody:
        'Cela génère un nouvel ensemble de projets en utilisant celui-ci comme point de départ. Cela peut prendre plusieurs minutes.',
      genericError: 'Échec de la génération — réessayez ou choisissez une suggestion.',
      referenceImageTooLarge: "L'image de référence est trop volumineuse. Utilisez-en une inférieure à 16 Mo.",
      referenceImageInvalid: 'Impossible de lire cette image de référence. Essayez un PNG, JPG, WebP ou GIF.',
      adopt: 'Adopter',
      startOver: 'Recommencer'
    },
    installTheme: {
      title: 'Installer un thème…',
      pageTitle: 'Installer un thème',
      placeholder: 'Rechercher dans le Marketplace VS Code…',
      loading: 'Recherche dans le Marketplace...',
      error: "Impossible d'atteindre le Marketplace.",
      empty: 'Aucun thème correspondant.',
      install: 'Installer',
      installing: 'Installation...',
      installed: 'Installé',
      installs: count => `${count} installations`
    },
    settingsFields: 'Champs de paramètres',
    mcpServers: 'Serveurs MCP',
    archivedChats: 'Conversations archivées',
    sections: {
      maintenance: 'Maintenance',
      sessions: 'Sessions',
      system: 'Système',
      usage: 'Utilisation'
    },
    nav: {
      newChat: {
        title: 'Nouvelle session',
        detail: 'Commencer une session fraîche'
      },
      settings: {
        title: 'Paramètres',
        detail: 'Configurer Hermes Desktop'
      },
      capabilities: {
        title: 'Capacités',
        detail: 'Skills, outils, serveurs MCP et plugins'
      },
      messaging: {
        title: 'Messagerie',
        detail: 'Configurer Telegram, Slack, Discord et plus'
      },
      artifacts: {
        title: 'Artéfacts',
        detail: 'Parcourir les sorties générées'
      }
    },
    sectionEntries: {
      sessions: {
        title: 'Panneau de sessions',
        detail: 'Rechercher, épingler et gérer les sessions'
      },
      system: {
        title: 'Panneau système',
        detail: 'État du gateway, journaux, redémarrage/mise à jour'
      },
      usage: {
        title: "Panneau d'utilisation",
        detail: 'Activité des jetons et skills'
      }
    },
    providerNavigate: 'Naviguer',
    providerSessions: 'Sessions',
    refresh: 'Actualiser',
    refreshing: 'Actualisation...',
    noResults: 'Aucun résultat correspondant trouvé.',
    pinSession: 'Épingler la session',
    unpinSession: 'Désépingler la session',
    exportSession: 'Exporter la session',
    deleteSession: 'Supprimer la session',
    noSessions: 'Aucune session pour le moment.',
    gatewayRunning: 'Gateway de messagerie en cours',
    gatewayStopped: 'Gateway de messagerie arrêté',
    hermesActiveSessions: (version, count) => `Hermes ${version} · Sessions actives ${count}`,
    restartGateway: 'Redémarrer le gateway',
    openBrowser: 'Basculer le navigateur',
    toggleBrowser: 'Basculer le navigateur',
    gatewayRestartFailed: 'Échec du redémarrage du gateway.',
    sharedGatewayRestartTitle: 'Redémarrer le gateway partagé ?',
    sharedGatewayRestartDescription: bots => `Tous les bots de cet appareil se reconnecteront : ${bots}`,
    sharedGatewayRestartConfirm: 'Tout redémarrer',
    sharedGatewayRestarted: count => `Gateway partagé redémarré (${count} ${count === 1 ? 'bot' : 'bots'})`,
    updateHermes: 'Mettre à jour Hermes',
    reloadWindow: 'Recharger la fenêtre',
    actionRunning: 'en cours',
    actionDone: 'terminé',
    actionFailed: 'échoué',
    actionStartedWaiting: 'Action démarrée, attente du statut...',
    loadingStatus: 'Chargement du statut...',
    recentLogs: 'Journaux récents',
    noLogs: 'Aucun journal chargé pour le moment.',
    days: count => `${count}j`,
    statSessions: 'Sessions',
    statApiCalls: 'Appels API',
    statTokens: 'Jetons entrants/sortants',
    loadingUsage: "Chargement de l'utilisation...",
    noUsage: period => `Aucune utilisation au cours des ${period} derniers jours.`,
    retry: 'Réessayer',
    dailyTokens: 'Jetons quotidiens',
    input: 'entrant',
    output: 'sortant',
    noDailyActivity: 'Aucune activité quotidienne.',
    topModels: 'Principaux modèles',
    noModelUsage: 'Aucune utilisation de modèle pour le moment.',
    topSkills: 'Principaux skills',
    noSkillActivity: 'Aucune activité de skill pour le moment.',
    actions: count => `${count} actions`,
    logFile: 'Fichier journal',
    logLevel: 'Niveau',
    logSearchPlaceholder: 'Rechercher dans les journaux…',
    maintenance: {
      runOps: 'Diagnostiques',
      doctor: 'Exécuter le diagnostic',
      doctorDesc: "Vérifier l'installation, la configuration et les fournisseurs",
      securityAudit: 'Audit de sécurité',
      securityAuditDesc: 'Analyser la configuration et les skills à la recherche de paramètres risqués',
      backup: 'Créer une sauvegarde',
      backupDesc: 'Archiver en zip la configuration, les mémoires, les skills et les sessions',
      debugShare: 'Partage de débogage',
      debugShareDesc:
        'Envoyer un paquet de débogage avec les journaux complets en privé à l’équipe Nous (pas de paste public ; suppression automatique après 14 jours)',
      debugShareConfirm: 'Envoyer le rapport de débogage en privé à l’équipe Nous ?',
      debugShareConfirmDesc:
        'Téléverse un paquet de débogage vers le stockage interne de Nous, pas vers un paste public. Il contient des informations système (OS, versions de Python et de Hermes, fournisseur, clés d’API configurées, jamais les clés elles-mêmes) et les journaux complets de l’agent, du service Hermes et du Desktop (jusqu’à 512 Ko chacun, plus les journaux de mise à jour s’ils existent), qui contiennent probablement du contenu de conversation, des sorties d’outils et des chemins de fichiers. Les secrets sont masqués avant l’envoi. Seuls le personnel de Nous et les modérateurs Discord autorisés peuvent le consulter, et il est supprimé automatiquement après 14 jours.',
      debugShareSend: 'Envoyer à Nous',
      debugShareRunning: 'Envoi à Nous...',
      debugShareSent: 'Envoyé en privé à l’équipe Nous',
      debugShareSentDesc:
        'Seul le personnel de Nous peut ouvrir ce lien. Partagez-le, ou l’identifiant de référence, dans votre fil d’assistance. Le paquet est supprimé automatiquement après 14 jours.',
      debugShareViewLink: 'Lien réservé à l’équipe',
      debugShareReference: 'Identifiant de référence',
      debugShareFailed: 'Échec du partage de débogage',
      debugShareBackendTooOld:
        'Non envoyé : le Hermes auquel cette app est connectée est trop ancien pour le partage de débogage privé. Mettez Hermes à jour sur cette machine, puis réessayez.',
      copyLink: 'Copier le lien',
      linkCopied: 'Lien copié',
      copyId: 'Copier l’identifiant',
      idCopied: 'Identifiant de référence copié',
      curator: 'Curateur de skills',
      curatorDesc: 'Revue en arrière-plan qui archive les skills agent obsolètes',
      curatorPaused: 'En pause',
      curatorActive: 'Actif',
      curatorDisabled: 'Désactivé',
      curatorLastRun: when => `Dernière exécution ${when}`,
      curatorNeverRan: 'Jamais exécuté',
      pause: 'Mettre en pause',
      resume: 'Reprendre',
      runNow: 'Exécuter maintenant',
      memoryData: 'Données de mémoire',
      memoryFile: "Mémoire de l'agent (MEMORY.md)",
      userFile: 'Profil utilisateur (USER.md)',
      bytes: size => size,
      empty: 'vide',
      resetMemory: 'Réinitialiser la mémoire',
      resetUser: 'Réinitialiser le profil',
      resetAll: 'Réinitialiser les deux',
      resetConfirm: target => `Supprimer ${target} ? Cela ne peut pas être annulé.`,
      resetDone: files => `Supprimé ${files}.`,
      resetFailed: 'Échec de la réinitialisation de la mémoire',
      actionStarted: name => `${name} démarré — suivi du journal...`,
      actionFailed: name => `${name} a échoué au démarrage`,
      running: 'En cours...',
      viewLog: "Journal d'action"
    }
  },
  messaging: {
    sections: { setUp: 'Configuré', notSetUp: 'Non configuré' },
    manage: 'Gérer',
    setUp: 'Configurer',
    filter: 'Filtrer',
    filterShow: 'Afficher',
    clearSearch: 'Effacer la recherche',
    waitingChip: count => `${count} en attente`,
    turnOn: name => `Activer ${name}`,
    noChanges: 'Aucune modification à enregistrer',
    emptyTitle: 'Aucune plateforme de messagerie trouvée',
    emptyQuery: query => `Aucune plateforme ne correspond à « ${query} ».`,
    emptyBody: 'Essayez une autre recherche ou un autre filtre.',
    catalog: {
      sectionTitle: 'Disponibles à installer',
      badges: { official: 'Officiel', verified: 'Vérifié' },
      notInstalled: 'Non installé',
      intro: (name: string) => `${name} est un plugin du catalogue Hermes. L'installation l'active, puis vous pouvez saisir ses identifiants ici.`,
      disclosure: 'Divulgation :',
      install: 'Installer',
      installing: 'Installation…',
      installed: (name: string) => `${name} installé`,
      installedDetail: 'Saisissez ses identifiants pour le connecter.',
      installFailed: (name: string) => `Impossible d'installer ${name}`,
      lazyOff: 'Les installations automatiques de plugins sont désactivées (security.allow_lazy_installs) : Hermes ne l\'installe donc pas d\'ici.',
      pluginNeedsPackage: module => `Ce plugin a besoin du paquet Python ${module}, qui n’est pas installé. Mettez à jour ou réinstallez le plugin, puis redémarrez la passerelle.`,
      pluginNotLoaded: 'Impossible de charger ce plugin. Consultez le journal de la passerelle pour en connaître la cause.',
      runCommand: 'L\'installer depuis un terminal :',
    },
    search: 'Rechercher dans la messagerie...',
    statusFilter: {
      all: 'Tous',
      bad: 'Erreurs',
      good: 'Connectés',
      muted: 'Inactifs',
      warn: 'Attention requise'
    },
    loading: 'Chargement des plateformes de messagerie...',
    loadFailed: 'Échec du chargement des plateformes de messagerie',
    states: {
      connected: 'Connecté',
      connecting: 'Connexion',
      disabled: 'Désactivé',
      fatal: 'Erreur',
      gateway_stopped: 'Gateway de messagerie arrêté',
      not_configured: 'Nécessite une configuration',
      pending_restart: 'Redémarrage requis',
      retrying: 'Nouvelle tentative',
      startup_failed: 'Échec du démarrage'
    },
    unknown: 'Inconnu',
    hintPendingRestart: "Redémarrez le gateway depuis la barre d'état pour appliquer ce changement.",
    sharedListenerUrl: 'Servi sur le listener partagé du gateway à',
    hintGatewayStopped: "Démarrez le gateway depuis la barre d'état pour vous connecter.",
    credentialsSet: 'Identifiants définis',
    needsSetup: 'Nécessite une configuration',
    gatewayStopped: 'Gateway de messagerie arrêté',
    getCredentials: 'Obtenez vos identifiants',
    openSetupGuide: 'Ouvrir le guide de configuration',
    required: 'Requis',
    recommended: 'Recommandé',
    advanced: count => `Avancé (${count})`,
    noTokenNeeded:
      'Cette plateforme ne nécessite pas de jeton ici. Utilisez le guide de configuration ci-dessus, puis activez-la ci-dessous.',
    enabled: 'Activé',
    disabled: 'Désactivé',
    unsavedChanges: 'Modifications non enregistrées',
    saving: 'Enregistrement...',
    saveChanges: 'Enregistrer les modifications',
    saved: 'Enregistré',
    replaceValue: 'Remplacer la valeur actuelle',
    openDocs: 'Ouvrir la documentation',
    clearField: key => `Effacer ${key}`,
    clearConfirmTitle: key => `Effacer ${key} ?`,
    clearConfirmDesc: platform => `${platform} perd cette valeur enregistrée. Collez-la à nouveau pour la restaurer.`,
    addListEntry: 'Ajouter',
    removeListEntry: 'Retirer',
    listEntryPlaceholder: 'Saisir un identifiant',
    enableAria: name => `Activer ${name}`,
    disableAria: name => `Désactiver ${name}`,
    platformEnabled: name => `${name} activé`,
    platformDisabled: name => `${name} désactivé`,
    restartToApply: 'Ce changement prend effet après un redémarrage du gateway.',
    setupSaved: name => `Configuration ${name} enregistrée`,
    restartToReconnect: 'Les nouveaux identifiants prennent effet après un redémarrage du gateway.',
    appliedLive: 'Appliqué au gateway en cours d’exécution.',
    connectingLive: 'Le gateway en cours d’exécution se connecte avec les nouveaux identifiants.',
    keyCleared: key => `${key} effacé`,
    setupUpdated: name => `La configuration ${name} a été mise à jour.`,
    failedUpdate: name => `Échec de la mise à jour de ${name}`,
    failedSave: name => `Échec de l'enregistrement de ${name}`,
    failedClear: key => `Échec de l'effacement de ${key}`,
    pendingRequests: count => `Demandes en attente (${count})`,
    pendingAria: count =>
      `${count} ${count === 1 ? "demande d'appairage en attente" : "demandes d'appairage en attente"}`,
    approvedUsers: count => `Utilisateurs approuvés (${count})`,
    approve: 'Approuver',
    approving: 'Approbation…',
    revoke: 'Révoquer',
    revoking: 'Révocation…',
    revokeAria: name => `Révoquer l'accès de ${name}`,
    revokeTitle: "Révoquer l'accès",
    revokeDesc: name => `${name} perdra l'accès et ne sera plus reconnu à partir de son prochain message.`,
    approvedUser: name => `${name} approuvé`,
    approvedHint: 'Cet utilisateur sera reconnu automatiquement à partir de son prochain message.',
    revokedUser: name => `Accès de ${name} révoqué`,
    failedApprove: name => `Échec de l'approbation de ${name}`,
    failedRevoke: name => `Échec de la révocation de l'accès de ${name}`,
    pairingLockedOut:
      "Trop d'échecs d'approbation — cette plateforme est temporairement verrouillée. Réessayez plus tard.",
    waitingSince: minutes => (minutes < 1 ? "à l'instant" : `il y a ${minutes} min`),
    restartNeeded: 'Enregistré. Redémarrez le gateway de messagerie pour appliquer les nouveaux paramètres.',
    restartNow: 'Redémarrer maintenant',
    restarting: 'Redémarrage…',
    restartFailedManual: 'Le redémarrage du gateway a échoué — redémarrez-le manuellement et consultez ses journaux.',
    restartFailedManualDetail:
      'Réessayez le redémarrage ; si le problème persiste, ouvrez les journaux et envoyez les diagnostics.',
    restartAgain: 'Redémarrer à nouveau',
    openLogs: 'Ouvrir les journaux',
    relayLink: {
      title: 'Team Gateway',
      badge: 'Aucun jeton de bot requis',
      intro: (platform: string) =>
        `${platform} atteint cet agent via le bot Hermes partagé. Associez votre compte ${platform} et écrivez au bot pour parler à votre agent.`,
      link: (platform: string) => `Associer ${platform}`,
      linkAnother: (platform: string) => `Associer un autre compte ${platform}`,
      linkedAccounts: 'Comptes associés',
      unlink: 'Dissocier',
      unlinkFailed: 'Impossible de dissocier ce compte',
      unlinkConfirmTitle: 'Dissocier ce compte ?',
      unlinkConfirmDesc: (account, platform) =>
        `${account} ne pourra plus écrire à Hermes sur ${platform} tant qu’il n’est pas de nouveau associé.`,
      stepOpen: (platform: string) => `1. Scannez le code avec votre téléphone ou ouvrez le bot dans ${platform}.`,
      stepSend: '2. Envoyez ce message au bot depuis le compte à associer :',
      open: (platform: string) => `Ouvrir ${platform}`,
      copy: 'Copier le message',
      copied: 'Copié',
      copyFailed: (command: string) => `Échec de la copie. Tapez plutôt ${command}.`,
      waiting: 'En attente du message dans le bot. Le code ne sert qu’une fois.',
      linked: (platform: string) => `Compte ${platform} associé. Écrivez au bot pour parler à votre agent.`,
      expired: 'Le code a expiré avant d’être utilisé. Demandez-en un nouveau et réessayez.',
      refused: (platform: string) => `${platform} a refusé l’association. Demandez un nouveau code et réessayez.`,
      qrAlt: (platform: string) => `Code QR du bot ${platform} partagé`,
      managed: 'Géré par Team Gateway',
      managedNote: (platform: string) => `Team Gateway assure la messagerie sur cette instance : le gateway désactive donc la connexion directe ${platform} à chaque démarrage. Pour l’utiliser en plus du relais, définissez GATEWAY_RELAY_ALLOW_DIRECT_PLATFORMS=true dans l’environnement du gateway (une connexion directe empêche l’instance de descendre à zéro et peut livrer les messages deux fois).`,
      managedIntro: 'Les comptes de cet agent se lient depuis Nous Portal.',
      openPortal: 'Lier des comptes dans Nous Portal',
      noNewAccount: (platform: string) =>
        `Le code n’est plus actif et aucun nouveau compte n’est apparu. Si votre compte ${platform} n’est pas listé, obtenez un nouveau code et réessayez.`
    },
    telegramQr: {
      title: 'Choisissez comment connecter votre bot Telegram',
      subtitle:
        "Les deux méthodes connectent un bot que vous contrôlez et enregistrent ses identifiants uniquement dans cette installation d'Hermes.",
      quickSetup: 'Configuration rapide',
      recommended: 'Recommandé',
      quickHelp:
        "Scannez un code QR et confirmez dans Telegram. Hermes crée le bot et détecte automatiquement votre identifiant d'utilisateur Telegram.",
      createWithQr: 'Créer avec un code QR',
      starting: 'Démarrage…',
      replaceWarning:
        "Des identifiants Telegram sont déjà configurés. Une nouvelle configuration par QR ou un nouveau jeton remplacera le bot actuel lors de l'enregistrement.",
      scanHint: "Scannez avec l'application Telegram de votre téléphone ou ouvrez le lien sur cet ordinateur.",
      waiting: 'En attente de Telegram…',
      expiresIn: remaining => `Expire dans ${remaining}`,
      expired: 'Expiré',
      openTelegram: 'Ouvrir Telegram',
      ready: 'Bot créé',
      allowedUsers: 'Utilisateurs autorisés',
      ownerDetected: 'Propriétaire détecté',
      addAtLeastOne: "Ajoutez au moins un identifiant d'utilisateur Telegram.",
      userIdPlaceholder: "Identifiant d'utilisateur Telegram",
      add: 'Ajouter',
      numericOnly: "Les identifiants d'utilisateurs Telegram autorisés doivent être numériques.",
      saveAndRestart: 'Enregistrer et redémarrer',
      applying: 'Enregistrement…',
      pairingExpired: 'La liaison Telegram a expiré. Relancez une configuration par QR pour réessayer.',
      stillWaiting: detail => `Toujours en attente de Telegram. Nouvelle tentative après : ${detail}`,
      savedRestarting: 'Telegram enregistré ; redémarrage du gateway…',
      savedRestartFailed: detail => `Telegram enregistré ; le redémarrage du gateway a échoué${detail}`
    },
    fieldCopy: {
      TELEGRAM_BOT_TOKEN: {
        label: 'Jeton du bot',
        help: "Créez un bot avec @BotFather, puis collez le jeton qu'il vous fournit.",
        placeholder: 'Coller le jeton du bot Telegram'
      },
      TELEGRAM_ALLOWED_USERS: {
        label: "IDs d'utilisateurs Telegram autorisés",
        help: "Recommandé. IDs numériques (un par case) depuis @userinfobot. Sans cela, n'importe qui peut envoyer un message privé à votre bot."
      },
      TELEGRAM_PROXY: {
        label: 'URL du proxy',
        help: 'Uniquement nécessaire sur les réseaux où Telegram est bloqué.'
      },
      DISCORD_BOT_TOKEN: {
        label: 'Jeton du bot',
        help: 'Créez une application dans le Discord Developer Portal, ajoutez un bot, puis collez son jeton.'
      },
      DISCORD_ALLOWED_USERS: {
        label: "IDs d'utilisateurs Discord autorisés",
        help: "Recommandé. IDs d'utilisateurs Discord (un par case)."
      },
      DISCORD_REPLY_TO_MODE: {
        label: 'Style de réponse',
        help: 'first, all ou off.'
      },
      DISCORD_ALLOW_ALL_USERS: {
        label: 'Autoriser tous les utilisateurs Discord',
        help: "Développement uniquement. Quand vrai, n'importe qui peut envoyer un message privé au bot sans liste d'autorisation."
      },
      DISCORD_HOME_CHANNEL: {
        label: "ID du canal d'accueil",
        help: 'Canal où le bot envoie des messages proactifs (sortie cron, rappels).'
      },
      DISCORD_HOME_CHANNEL_NAME: {
        label: "Nom du canal d'accueil",
        help: "Nom d'affichage pour le canal d'accueil dans les journaux et la sortie d'état."
      },
      BLUEBUBBLES_ALLOW_ALL_USERS: {
        label: 'Autoriser tous les utilisateurs iMessage',
        help: "Quand vrai, ignorez la liste d'autorisation BlueBubbles."
      },
      MATTERMOST_ALLOW_ALL_USERS: {
        label: 'Autoriser tous les utilisateurs Mattermost'
      },
      MATTERMOST_HOME_CHANNEL: {
        label: "Canal d'accueil"
      },
      QQ_ALLOW_ALL_USERS: {
        label: 'Autoriser tous les utilisateurs QQ'
      },
      QQBOT_HOME_CHANNEL: {
        label: "Canal d'accueil QQ",
        help: 'Canal ou groupe par défaut pour la livraison cron.'
      },
      QQBOT_HOME_CHANNEL_NAME: {
        label: "Nom du canal d'accueil QQ"
      },
      SLACK_BOT_TOKEN: {
        label: 'Jeton du bot Slack',
        help: 'Utilisez le jeton du bot depuis OAuth & Permissions après avoir installé votre application Slack.',
        placeholder: 'Coller le jeton du bot Slack'
      },
      SLACK_APP_TOKEN: {
        label: "Jeton de l'application Slack",
        help: 'Utilisez le jeton de niveau application requis pour le Socket Mode.',
        placeholder: "Coller le jeton de l'application Slack"
      },
      SLACK_ALLOWED_USERS: {
        label: "IDs d'utilisateurs Slack autorisés",
        help: "Recommandé. IDs d'utilisateurs Slack (un par case)."
      },
      MATTERMOST_URL: {
        label: 'URL du serveur',
        placeholder: 'https://mattermost.example.com'
      },
      MATTERMOST_TOKEN: {
        label: 'Jeton du bot'
      },
      MATTERMOST_ALLOWED_USERS: {
        label: "IDs d'utilisateurs autorisés",
        help: "Recommandé. IDs d'utilisateurs Mattermost (un par case)."
      },
      MATRIX_HOMESERVER: {
        label: 'URL du homeserver',
        placeholder: 'https://matrix.org'
      },
      MATRIX_ACCESS_TOKEN: {
        label: "Jeton d'accès"
      },
      MATRIX_USER_ID: {
        label: "ID d'utilisateur du bot",
        placeholder: '@hermes:example.org'
      },
      MATRIX_ALLOWED_USERS: {
        label: "IDs d'utilisateurs Matrix autorisés",
        help: "Recommandé. IDs d'utilisateurs (un par case) au format @utilisateur:serveur."
      },
      SIGNAL_HTTP_URL: {
        label: 'URL du pont Signal',
        placeholder: 'http://127.0.0.1:8080',
        help: "URL d'un pont REST signal-cli en cours d'exécution."
      },
      SIGNAL_ACCOUNT: {
        label: 'Numéro de téléphone',
        help: 'Le numéro enregistré avec votre pont signal-cli.'
      },
      SIGNAL_ALLOWED_USERS: {
        label: 'Utilisateurs Signal autorisés',
        help: 'Recommandé. Identifiants Signal (un par case).'
      },
      WHATSAPP_ENABLED: {
        label: 'Activer le pont WhatsApp',
        help: "Défini automatiquement par l'interrupteur ci-dessous. Ne touchez pas sauf si vous savez que vous en avez besoin."
      },
      WHATSAPP_MODE: {
        label: 'Mode du pont'
      },
      WHATSAPP_ALLOWED_USERS: {
        label: 'Utilisateurs WhatsApp autorisés',
        help: 'Recommandé. Numéros de téléphone ou IDs WhatsApp (un par case).'
      }
    },
    platformIntro: {}
  },
  webhooks: {
    search: 'Rechercher des webhooks...',
    loading: 'Chargement des webhooks...',
    loadFailed: 'Échec du chargement des webhooks',
    subscriptions: (count: number) => `Abonnements (${count})`,
    hint: "Les modifications d'abonnement rechargent à chaud une fois que le récepteur est en cours d'exécution. Les abonnements désactivés rejettent les événements entrants.",
    empty: 'Aucun abonnement webhook pour le moment.',
    disabledTitle: 'Récepteur de webhooks désactivé',
    disabledBody:
      "Les webhooks sont leur propre plateforme gateway. Activez-les ici pour accepter les événements HTTP entrants ; les canaux de conversation ne sont nécessaires que lorsqu'un abonnement livre vers Telegram, Discord, Slack ou un autre canal.",
    enable: 'Activer les webhooks',
    enabling: 'Activation...',
    enabled: (name: string) => `Activé : « ${name} »`,
    disabled: (name: string) => `Désactivé : « ${name} »`,
    enableRow: 'Activer',
    disableRow: 'Désactiver',
    delete: 'Supprimer',
    deleting: 'Suppression...',
    deleted: 'Webhook supprimé',
    deleteTitle: 'Supprimer le webhook',
    deleteDescPrefix: 'Cela supprimera définitivement ',
    deleteDescSuffix: '. Cela ne peut pas être annulé.',
    deleteFailed: (name: string) => `Échec de la suppression de « ${name} »`,
    toggleFailed: (name, enabled) => `Échec : ${enabled ? 'activation' : 'désactivation'} de « ${name} »`,
    newSubscription: 'Nouvel abonnement',
    restarting: 'Redémarrage du gateway...',
    restartNeeded:
      "Les webhooks sont activés, mais le gateway a toujours besoin d'un redémarrage avant que le récepteur puisse se connecter.",
    restartGateway: 'Redémarrer le gateway',
    restartingGateway: 'Redémarrage...',
    restartFailed: (detail: string) => `Échec du redémarrage du gateway${detail}`,
    enabledRestarting: 'Webhooks activés ; redémarrage du gateway...',
    all: '(tous)',
    deliverOnly: 'livraison uniquement',
    createdTitle: 'Abonnement créé',
    createdSecretHint: "Copiez le secret maintenant — il n'est affiché qu'une fois.",
    webhookUrl: 'URL du webhook',
    secretOnce: 'Secret (affiché une fois)',
    done: 'Terminé',
    fieldName: 'Nom',
    fieldNamePlaceholder: 'ex. github-push',
    fieldDescription: 'Description',
    fieldDescriptionPlaceholder: 'Ce que fait ce webhook (facultatif)',
    fieldEvents: 'Événements',
    fieldEventsPlaceholder: 'séparés par des virgules, laissez vide pour tous',
    fieldSkills: 'Skills',
    fieldSkillsPlaceholder: 'noms de skills séparés par des virgules (facultatif)',
    fieldDeliver: 'Livrer vers',
    fieldDeliverOnly: 'Livrer le payload uniquement',
    fieldSignature: 'Signature',
    fieldSignatureHint: 'Le seul schéma de signature accepté par cette route. Les livraisons GitHub, GitLab et Linear exigent leur propre schéma.',
    signatureOptions: {
      generic: 'Générique (horodatée)',
      github: 'GitHub',
      gitlab: 'GitLab',
      linear: 'Linear'
    },
    fieldPrompt: 'Invite',
    fieldPromptPlaceholder: "Instructions pour l'agent quand ce webhook se déclenche (facultatif)",
    nameRequired: 'Nom requis',
    create: 'Créer',
    creating: 'Création...',
    created: 'Créé',
    createFailed: (detail: string) => `Échec de la création : ${detail}`,
    copy: 'Copier',
    deliverOptions: {
      log: 'Journal',
      telegram: 'Telegram',
      discord: 'Discord',
      slack: 'Slack',
      email: 'E-mail',
      github_comment: 'Commentaire GitHub'
    }
  },
  profiles: {
    close: 'Fermer les profils',
    nameHint: 'Lettres minuscules, chiffres, tirets et underscores. Doit commencer par une lettre ou un chiffre.',
    title: 'Profils',
    count: count => `${count} ${count === 1 ? 'profil' : 'profils'}`,
    search: 'Rechercher des profils...',
    loading: 'Chargement des profils...',
    newProfile: 'Nouveau profil',
    importProfile: 'Importer un profil…',
    exportProfile: 'Exporter le profil…',
    imported: 'Profil importé',
    importLeftOut: 'Non copié depuis le config.yaml partagé (à définir vous-même si besoin)',
    exported: 'Profil exporté',
    failedImport: "Échec de l'importation du profil",
    failedExport: "Échec de l'exportation du profil",
    exportNeedsHost: name =>
      `Le navigateur ne peut pas enregistrer une archive de profil. Sur l'hôte Hermes, exécutez : hermes profile export ${name}`,
    allProfiles: 'Tous les profils',
    showAllProfiles: 'Afficher tous les profils',
    notServedHere: 'Non proposé ici',
    switchToProfile: name => `Basculer vers ${name}`,
    switchToConnection: name => `Basculer vers ${name}`,
    switchConnectionFailed: name => `Impossible de se connecter à ${name}`,
    manageProfiles: 'Gérer les profils…',
    connectGateway: 'Connecter un autre gateway Hermes…',
    fleet: {
      allOnGateway: 'Tous les profils de cette gateway',
      gateway: gateway => `Profils sur ${gateway}`,
      gatewayUnreachable: gateway => `${gateway} · inaccessible`,
      onGateway: (name, gateway) => `${name} · ${gateway}`,
      switchTo: (name, gateway) => `Ouvrir ${name} sur ${gateway}`,
      deleteOn: gateway => ` sur ${gateway}`,
      localDevice: 'Cet appareil (backend local — installe Hermes s’il manque, sinon ouvre une nouvelle session)',
      installDeviceTitle: 'Installer Hermes sur cet appareil ?',
      installDeviceDesc:
        'Hermes sera installé localement, puis une nouvelle session s’ouvrira sur cet ordinateur. Rien n’est installé tant que vous ne confirmez pas.',
      installDeviceConfirm: 'Installer localement',
      connectExistingInstead: 'Connecter un existant à la place'
    },
    status: {
      unread: (count: number) => (count === 1 ? '1 session non lue' : `${count} sessions non lues`),
      needsInput: (count: number) =>
        count === 1 ? '1 session attend votre réponse' : `${count} sessions attendent votre réponse`,
      working: (count: number) => (count === 1 ? '1 session en cours' : `${count} sessions en cours`)
    },
    remoteOverride: {
      menuItem: 'Se connecter à un hôte distant…',
      badge: (host: string) => `S'exécute sur ${host}`,
      runHere: 'Exécuter sur cet ordinateur…',
      sandboxed: 'En bac à sable',
      title: (profile: string) => `Connecter ${profile} à un hôte distant`,
      description:
        "Les sessions de ce profil s'exécuteront sur le système Hermes distant indiqué, plutôt que sur cet ordinateur.",
      urlLabel: 'Adresse distante',
      urlPlaceholder: 'https://hermes.exemple.fr',
      urlInvalid: 'Saisissez une adresse complète commençant par http:// ou https://',
      tokenLabel: "Jeton d'accès",
      tokenPlaceholder: 'Collez le jeton de session distant',
      tokenSavedHint: 'Un jeton est déjà enregistré. Laissez ce champ vide pour le conserver.',
      plainTextOptIn:
        "Cet ordinateur ne dispose d'aucun stockage sécurisé pour les clés. Le jeton serait donc enregistré sans chiffrement sur le disque. L'enregistrer quand même.",
      collisionWarning: (label: string) =>
        `Un gateway nommé « ${label} » existe déjà dans les paramètres. Cette connexion de profil est indépendante et ne le modifiera pas.`,
      confirmTitle: 'Connecter ce profil à un hôte distant ?',
      confirmNote: (profile: string, host: string) =>
        `Les nouvelles conversations de ${profile} s'exécuteront sur ${host}. Cet ordinateur distant exécutera les commandes et lira les fichiers qui s'y trouvent, pas ceux de cet appareil. Connectez-vous uniquement à un hôte de confiance.`,
      confirmBack: 'Retour',
      connect: 'Connecter',
      connecting: 'Connexion…',
      disconnect: 'Supprimer la connexion distante',
      savedTitle: 'Profil connecté',
      savedMessage: (profile: string, host: string) => `${profile} s'exécute désormais sur ${host}`,
      removedTitle: 'Connexion distante supprimée',
      removedMessage: (profile: string) => `${profile} s'exécute désormais sur cet ordinateur`,
      removeFailed: 'Impossible de supprimer la connexion distante',
      authFailedTitle: "L'hôte distant a refusé le jeton enregistré",
      authFailedMessage: (profile: string, host: string) =>
        `${host} a refusé le jeton enregistré pour ${profile}. Il a peut-être été modifié sur le système distant.`,
      updateToken: 'Saisir un nouveau jeton…'
    },
    actions: 'Actions',
    color: 'Couleur…',
    colorFor: 'Couleur',
    openInNewWindow: 'Ouvrir dans une nouvelle fenêtre',
    setAsDefault: 'Définir par défaut',
    defaultProfile: 'Profil par défaut',
    defaultSet: name => `${name} est maintenant le profil par défaut`,
    defaultDescription:
      "Utilisé à l'ouverture de Hermes et pour les nouvelles conversations. Les sessions existantes restent dans leur profil.",
    failedSetDefault: 'Impossible de définir le profil par défaut',
    setColor: color => `Définir la couleur ${color}`,
    autoColor: 'Auto',
    noProfiles: 'Aucun profil pour le moment.',
    selectPrompt: 'Sélectionnez un profil pour afficher ses détails.',
    refresh: 'Actualiser les profils',
    refreshing: 'Actualisation des profils',
    default: 'par défaut',
    skills: count => `${count} ${count === 1 ? 'skill' : 'skills'}`,
    env: 'env',
    defaultBadge: 'Par défaut',
    rename: 'Renommer',
    renameMenu: 'Renommer…',
    exportMenu: 'Exporter',
    editSoul: 'Modifier SOUL.md…',
    copySetup: 'Copier la configuration',
    copying: 'Copie en cours…',
    modelLabel: 'Modèle',
    skillsLabel: 'Skills',
    notSet: 'Non défini',
    soulDesc: "L'invite système et les instructions de persona intégrées dans ce profil.",
    soulOptional: 'facultatif',
    soulPlaceholder: mode =>
      `L'invite système / persona pour ce profil.\nLaissez vide pour conserver la valeur par défaut ${mode}.`,
    soulPlaceholderCloned: 'cloné',
    soulPlaceholderEmpty: 'vide',
    unsavedChanges: 'Modifications non enregistrées',
    loadingSoul: 'Chargement de SOUL.md...',
    emptySoul: 'SOUL.md vide — commencez à écrire le persona...',
    saving: 'Enregistrement...',
    saveSoul: 'Enregistrer SOUL.md',
    deleteTitle: 'Supprimer le profil ?',
    deleteDescPrefix: 'Cela supprimera ',
    deleteDescMid: ' et supprimera son ',
    deleteDescSuffix: ' répertoire. Cela ne peut pas être annulé.',
    deleting: 'Suppression...',
    createDesc: 'Les profils sont des environnements Hermes indépendants : configuration, skills et SOUL.md séparés.',
    nameLabel: 'Nom',
    cloneFrom: 'Cloner depuis',
    cloneFromNone: 'Aucun (vide)',
    cloneFromDesc: 'Copie la configuration, les skills et le SOUL.md depuis le profil source sélectionné.',
    cloneFromDefault: 'Cloner depuis le profil par défaut',
    cloneFromDefaultDesc: 'Copier la configuration, les skills et le SOUL.md depuis votre profil par défaut.',
    invalidName: hint => `Nom invalide. ${hint}`,
    nameRequired: 'Le nom est requis.',
    creating: 'Création...',
    createAction: 'Créer le profil',
    renameTitle: 'Renommer le profil',
    renameDescPrefix: "Le renommage met à jour le répertoire du profil et les scripts d'enveloppe dans ",
    renameDescSuffix: '.',
    displayNameTitle: 'Nommer cet agent',
    displayNameDesc:
      "Définit le nom affiché dans toute l'application. L'identifiant interne du profil reste « default ».",
    displayNameLabel: "Nom d'affichage",
    newNameLabel: 'Nouveau nom',
    renaming: 'Renommage...',
    created: 'Profil créé',
    renamed: 'Profil renommé',
    deleted: 'Profil supprimé',
    setupCopied: 'Commande de configuration copiée',
    soulSaved: 'SOUL.md enregistré',
    failedLoad: 'Échec du chargement des profils',
    failedDelete: 'Échec de la suppression du profil',
    failedCopy: 'Échec de la copie de la commande de configuration',
    failedLoadSoul: 'Échec du chargement de SOUL.md',
    unfinishedDelete: 'Suppression inachevée',
    failedSaveSoul: "Échec de l'enregistrement de SOUL.md",
    failedCreate: 'Échec de la création du profil',
    failedRename: 'Échec du renommage du profil'
  },
  modelAssignment: {
    saveFailed: 'Hermes n’a pas enregistré ce changement de modèle.',
    confirmTitle: 'Avertissement sur le choix du modèle',
    confirmDetail: 'Confirmez uniquement si vous acceptez ce compromis.',
    confirmAction: 'Confirmer',
    declined:
      'Changement de modèle annulé — vous avez refusé l’avertissement sur le niveau d’entraînement sur les données.'
  },
  cron: {
    control: frCronControl,
    close: 'Fermer le cron',
    title: 'Tâches planifiées',
    count: count => `${count} ${count === 1 ? 'tâche' : 'tâches'}`,
    search: 'Rechercher des tâches cron...',
    loading: 'Chargement des tâches cron...',
    states: {
      enabled: 'activée',
      scheduled: 'planifiée',
      running: 'en cours',
      paused: 'en pause',
      disabled: 'désactivée',
      error: 'erreur',
      completed: 'terminée'
    },
    lastRunFailed: 'Échec de la dernière exécution :',
    editJob: 'Modifier la tâche',
    runAgain: 'Relancer',
    deliveryLabels: {
      local: 'Ce bureau',
      inbox: 'Boîte de réception',
      telegram: 'Telegram',
      discord: 'Discord',
      slack: 'Slack',
      email: 'E-mail'
    },
    scheduleLabels: {
      daily: 'Quotidien',
      weekdays: 'Jours ouvrés',
      weekly: 'Hebdomadaire',
      monthly: 'Mensuel',
      hourly: 'Toutes les heures',
      'every-15-minutes': 'Toutes les 15 minutes',
      custom: 'Personnalisé'
    },
    scheduleHints: {
      daily: 'Chaque jour à 9h00',
      weekdays: 'Du lundi au vendredi à 9h00',
      weekly: 'Chaque lundi à 9h00',
      monthly: 'Le premier jour de chaque mois à 9h00',
      hourly: "En début d'heure",
      'every-15-minutes': 'Toutes les 15 minutes',
      custom: 'Syntaxe cron ou langage naturel'
    },
    days: {
      '0': 'Dimanche',
      '1': 'Lundi',
      '2': 'Mardi',
      '3': 'Mercredi',
      '4': 'Jeudi',
      '5': 'Vendredi',
      '6': 'Samedi',
      '7': 'Dimanche'
    },
    dayFallback: value => `jour ${value}`,
    everyDayAt: time => `Chaque jour à ${time}`,
    weekdaysAt: time => `Jours ouvrés à ${time}`,
    everyDayOfWeekAt: (day, time) => `Chaque ${day} à ${time}`,
    monthlyOnDayAt: (dayOfMonth, time) => `Mensuellement le jour ${dayOfMonth} à ${time}`,
    topOfHour: "En début d'heure",
    everyHourAt: minute => `Toutes les heures à :${minute}`,
    newCron: 'Nouveau cron',
    emptyDescNew:
      "Planifiez une invite à exécuter selon une expression cron. Hermes l'exécutera et livrera les résultats vers la destination de votre choix.",
    emptyDescSearch: 'Essayez une requête de recherche plus large.',
    emptyTitleNew: 'Aucune tâche planifiée pour le moment',
    emptyTitleSearch: 'Aucune correspondance',
    last: 'Dernière :',
    next: 'Prochaine :',
    overdueSince: 'En retard depuis :',
    noRuns: 'Aucune exécution',
    queuedRun: 'Exécution en file d’attente',
    manage: 'Gérer',
    showRuns: 'Afficher les exécutions',
    hideRuns: 'Masquer les exécutions',
    runHistory: 'Historique des exécutions',
    actionsTitle: 'Actions de la tâche cron',
    resume: 'Reprendre le cron',
    pause: 'Mettre en pause le cron',
    resumeTitle: 'Reprendre',
    pauseTitle: 'Mettre en pause',
    triggerNow: 'Déclencher maintenant',
    edit: 'Modifier le cron',
    deleteTitle: 'Supprimer la tâche cron ?',
    deleteDescPrefix: 'Cela supprimera ',
    deleteDescSuffix: ' définitivement. Elle cessera de se déclencher immédiatement.',
    deleting: 'Suppression...',
    resumed: 'Cron repris',
    paused: 'Cron en pause',
    triggered: 'Cron déclenché',
    deleted: 'Cron supprimé',
    created: 'Cron créé',
    updated: 'Cron mis à jour',
    failedLoad: 'Échec du chargement des tâches cron',
    failedUpdate: 'Échec de la mise à jour de la tâche cron',
    failedTrigger: 'Échec du déclenchement de la tâche cron',
    failedDelete: 'Échec de la suppression de la tâche cron',
    failedSave: "Échec de l'enregistrement de la tâche cron",
    editTitle: 'Modifier la tâche cron',
    createTitle: 'Nouvelle tâche cron',
    editDesc:
      "Mettre à jour le planning, l'invite ou la cible de livraison. Les modifications s'appliquent à la prochaine exécution.",
    createDesc:
      'Planifiez une invite à exécuter automatiquement. Utilisez la syntaxe cron ou une phrase naturelle comme « toutes les 15 minutes ». ',
    nameLabel: 'Nom',
    namePlaceholder: 'Point du matin',
    promptLabel: 'Invite',
    scriptLabel: 'Script',
    scriptBadge: 'script',
    promptPlaceholder: 'Résumez mes fils Slack non lus et envoyez-moi les 5 principaux par email...',
    frequencyLabel: 'Fréquence',
    deliverLabel: 'Livrer vers',
    deliverNeedsHomeChannel: "définissez d'abord un canal d'accueil",
    modelLabel: 'Modèle',
    modelDefault: 'Par défaut (modèle global)',
    customScheduleLabel: 'Planning personnalisé',
    customPlaceholder: '0 9 * * * ou jours ouvrés à 9h',
    customHint: 'Expression cron ou phrases comme « toutes les heures » ou « jours ouvrés à 9h ». ',
    optional: 'Facultatif',
    promptRequired: "L'invite est requise.",
    promptScheduleRequired: "L'invite et le planning sont requis.",
    scheduleRequired: 'Le planning est requis.',
    scriptOnlyEditHint: "Tâche script uniquement (pas d'invite IA). ID de tâche :",
    saveChanges: 'Enregistrer les modifications',
    createAction: 'Créer le cron',
    tabs: {
      jobs: 'Tâches',
      blueprints: 'Plans'
    },
    blueprints: {
      tab: 'Plans',
      startFrom: 'Commencer à partir de',
      custom: 'Personnalisé',
      subtitle: "Automatismes prêts à l'emploi",
      dialogDesc: 'Remplissez les détails et planifiez-les.',
      scheduleIt: 'Planifiez-le',
      scheduling: 'Planification...',
      scheduled: 'Plan planifié',
      loading: 'Chargement des plans...',
      failedLoad: 'Échec du chargement des plans',
      emptyTitle: 'Aucun plan disponible',
      emptyDesc: "Aucun plan d'automatisation n'est disponible sur ce backend."
    }
  },
  artifacts: {
    search: 'Rechercher des artefacts...',
    refresh: 'Actualiser les artefacts',
    refreshing: 'Actualisation des artefacts',
    indexing: 'Indexation des artefacts de session récents',
    tabAll: 'Tout',
    tabImages: 'Images',
    tabFiles: 'Fichiers',
    tabLinks: 'Liens',
    noArtifactsTitle: 'Aucun artefact trouvé',
    noArtifactsDesc:
      'Les images générées et les sorties de fichier apparaîtront ici au fur et à mesure que les sessions les produisent.',
    failedLoad: 'Échec du chargement des artefacts',
    openFailed: "Échec de l'ouverture",
    itemsImage: 'images',
    itemsLink: 'liens',
    itemsFile: 'fichiers',
    itemsGeneric: 'éléments',
    zero: '0',
    rangeOf: (start, end, total) => `${start}-${end} sur ${total}`,
    goToPage: (itemLabel, page) => `Aller à ${itemLabel}, page ${page}`,
    colTitleLink: 'Titre du lien',
    colTitleFile: 'Nom',
    colTitleDefault: 'Titre / nom',
    colLocationLink: 'URL',
    colLocationFile: 'Chemin',
    colLocationDefault: 'Emplacement',
    colSession: 'Session',
    kindImage: 'image',
    kindFile: 'fichier',
    kindLink: 'lien',
    chat: 'Conversation',
    copyUrl: "Copier l'URL",
    copyPath: 'Copier le chemin'
  },
  artifactCard: {
    kind: {
      code: 'Code',
      html: 'Page interactive',
      svg: 'Graphique'
    },
    generating: lines => `Génération… ${lines} lignes`,
    versionBadge: count => `${count} versions`,
    open: 'Ouvrir'
  },
  artifactPreview: {
    versionOf: (current, total) => `v${current} sur ${total}`,
    olderVersion: 'Version précédente',
    newerVersion: 'Version suivante',
    latest: 'Dernière',
    copyContent: 'Copier le contenu',
    download: 'Télécharger',
    openInBrowser: 'Ouvrir dans le navigateur',
    openInBrowserFailed: "Impossible d'ouvrir dans le navigateur",
    missingTitle: 'Artefact indisponible',
    missingBody: 'Cet artefact ne figure plus dans le registre local.'
  },
  sidebar: {
    filter: {
      grouping: 'Regroupement',
      ordering: 'Tri',
      show: 'Afficher',
      filters: 'Filtres',
      status: 'État',
      pullRequest: 'Pull request',
      profile: 'Profil',
      project: 'Projet',
      archived: 'Archivées',
      source: 'Source',
      hideMessagingChats: 'Masquer les discussions de messagerie',
      messagingChatsHidden: 'Discussions de messagerie masquées',
      resetToDefaults: 'Rétablir les valeurs par défaut',
      expandAll: 'Tout déplier',
      collapseAll: 'Tout replier',
      inboxStyle: 'Style boîte de réception',
      updated: 'Mise à jour',
      created: 'Création',
      tokens: 'Jetons',
      manual: 'Manuel',
      preview: 'Aperçu',
      pr: 'PR',
      needsInput: 'Action requise',
      working: 'En cours',
      unread: 'Non lues',
      draft: 'Brouillon',
      idle: 'Inactive',
      open: 'Ouverte',
      merged: 'Fusionnée',
      closed: 'Fermée',
      noPR: 'Aucune PR'
    },
    gatewayGroups: {
      grouping: 'Gateway et profil',
      rename: 'Renommer le groupe',
      aliasLabel: "Nom d'affichage",
      aliasHint: "Seul le nom d'affichage change ; les noms du gateway et du profil restent inchangés.",
      resetName: 'Rétablir le nom',
      moveUp: 'Déplacer vers le haut',
      moveDown: 'Déplacer vers le bas',
      reorder: 'Réordonner le groupe',
      actions: 'Actions du groupe'
    },
    profileRail: 'Barre des profils',
    nav: {
      'new-session': 'Nouvelle session',
      capabilities: 'Capacités',
      messaging: 'Messagerie',
      artifacts: 'Artefacts',
      cron: 'Tâches planifiées',
      inbox: 'Boîte de réception'
    },
    searchAria: 'Rechercher des sessions',
    searchPlaceholder: 'Rechercher des sessions…',
    clearSearch: 'Effacer la recherche',
    noMatch: query => `Aucune session ne correspond à « ${query} ».`,
    results: 'Résultats',
    pinned: 'Épinglées',
    resizePinned: 'Redimensionner les épinglées (double-clic pour réinitialiser)',
    resizeGroupChats: 'Redimensionner les discussions de groupe (double-clic pour réinitialiser)',
    hidePinnedDetails: 'Masquer le profil et le gateway',
    showPinnedDetails: 'Afficher le profil et le gateway',
    sessions: 'Sessions',
    terminal: 'Terminal',
    files: 'Fichiers',
    review: 'Revue',
    logs: 'Journaux',
    cronJobs: 'Tâches cron',
    groupAriaGrouped: 'Afficher les sessions en une seule liste',
    groupAriaUngrouped: 'Grouper les sessions par espace de travail',
    showProjects: 'Afficher les projets',
    showSessions: 'Afficher les sessions',
    groupTitleGrouped: 'Dégrouper les sessions',
    groupTitleUngrouped: 'Grouper par espace de travail',
    allPinned: "Tout est épinglé ici. Désépinglez une conversation pour l'afficher dans les récentes.",
    shiftClickHint: "Shift-clic sur une conversation pour l'épingler",
    noWorkspace: 'Aucun espace de travail',
    projectEmpty: 'Aucune session pour le moment',
    projectLoadFailed: 'Impossible de charger les sessions',
    noSessions: 'Aucune session pour le moment',
    storageCorrupt: {
      title: 'La base de données des sessions est endommagée',
      body: (profiles: string) =>
        `Hermes ne peut pas lire tout l’historique des sessions de ${profiles}. Les conversations absentes de cette liste n’ont pas été supprimées ; le fichier qui les contient est endommagé.`,
      action: 'Quittez Hermes sur ce profil, puis inspectez le fichier sans le modifier, ou restaurez un instantané :',
      guide: 'Guide de récupération'
    },
    noFilterMatches: 'Aucune session ne correspond à ces filtres',
    projects: frProjects,
    newSessionIn: label => `Nouvelle session dans ${label}`,
    showMoreIn: (count, label) => `Afficher ${count} de plus dans ${label}`,
    loading: 'Chargement…',
    loadMore: 'Charger plus',
    loadOlder: 'Charger plus anciens',
    loadCount: step => `Charger ${step} de plus`,
    messageCount: count => `${count} ${count === 1 ? 'message' : 'messages'}`,
    toolCallCount: count => `${count} ${count === 1 ? "appel d'outil" : "appels d'outil"}`,
    row: {
      pin: 'Épingler',
      unpin: 'Désépingler',
      pinFailed: 'Impossible d’épingler la session',
      unpinFailed: 'Impossible de désépingler la session',
      markUnread: 'Marquer comme non lue',
      markRead: 'Marquer comme lue',
      unreadFailed: "Impossible de mettre à jour l'état de lecture",
      copyId: "Copier l'ID",
      export: 'Exporter',
      branchFrom: 'Branche',
      branchTag: branch => `branche ${branch}`,
      rename: 'Renommer',
      archive: 'Archiver',
      unarchive: 'Restaurer',
      newWindow: 'Nouvelle fenêtre',
      openInTerminal: 'Ouvrir dans le terminal',
      hideTabBar: "Masquer la barre d'onglets",
      openInNewTab: 'Ouvrir dans un nouvel onglet',
      openInSplit: 'Ouvrir en split',
      alreadyOpen: 'Déjà ouvert',
      openInNewTabAlreadyOpen: 'Ouvrir dans un nouvel onglet, indisponible, déjà ouvert',
      copyIdFailed: "Impossible de copier l'ID de session",
      sessionActions: 'Actions de session',
      sessionRunning: 'Session en cours',
      needsInput: 'Nécessite votre saisie',
      waitingForAnswer: 'En attente de votre réponse',
      finishedUnread: 'Terminée — non lue',
      backgroundRunning: 'Tâche en arrière-plan en cours',
      draftSession: 'Brouillon — aucun message envoyé',
      statusWorking: 'En cours',
      statusNeedsYou: 'Vous attend',
      statusNeedsInput: 'Saisie requise',
      statusDelegatingSimple: count => `${count} en cours`,
      statusDelegatingAdvanced: count => `${count} ${count === 1 ? 'sous-agent' : 'sous-agents'}`,
      popoverWorkingSimple: count => `Rédaction · ${count} ${count === 1 ? 'tâche' : 'tâches'} en cours`,
      popoverWorkingAdvanced: count => `Rédaction · ${count} ${count === 1 ? 'sous-agent' : 'sous-agents'} en cours`,
      popoverDelegatingSimple: count => `Finalisation · ${count} ${count === 1 ? 'tâche restante' : 'tâches restantes'}`,
      popoverDelegatingAdvanced: count => `${count} ${count === 1 ? 'sous-agent' : 'sous-agents'} en cours`,
      taskStatusRunning: 'En cours',
      taskStatusDone: 'Terminé',
      srDelegatingSimple: count => `réponse prête, ${count} ${count === 1 ? 'tâche encore' : 'tâches encore'} en cours`,
      srDelegatingAdvanced: count => `réponse prête, ${count} ${count === 1 ? 'sous-agent encore' : 'sous-agents encore'} en cours`,
      srAllTasksDoneSimple: 'toutes les tâches terminées',
      srAllTasksDoneAdvanced: 'tous les sous-agents terminés',
      rollupNeedsYou: count => `${count} vous attend`,
      rollupWorking: count => `${count} en cours`,
      rollupRunning: count => `${count} actif`,
      handoffOrigin: platform => `Transférée depuis ${platform}`,
      ownedByProfile: profile => `Profil : ${profile}`,
      renamed: 'Renommée',
      renameFailed: 'Échec du renommage',
      renameTitle: 'Renommer la session',
      renameDesc: 'Laissez vide pour effacer.',
      untitledPlaceholder: 'Session sans titre',
      deleteTitle: 'Supprimer la session ?',
      deleteDesc: title => `« ${title} » sera définitivement supprimée. Cette action est irréversible.`,
      deleting: 'Suppression…',
      deleted: 'Session supprimée',
      untitledChat: id => `Conversation ${id}`,
      messageCount: count => `${count} message${count === 1 ? '' : 's'}`,
      todoProgress: 'Tâches terminées',
      ageNow: 'maintenant',
      ageDay: 'j',
      ageHour: 'h',
      ageMin: 'm'
    },
    dateDivider: {
      today: "Aujourd'hui",
      yesterday: 'Hier',
      thisWeek: 'Plus tôt cette semaine',
      lastWeek: 'La semaine dernière',
      thisMonth: 'Plus tôt ce mois'
    },
    statusDivider: {
      working: 'En cours',
      done: 'Terminées'
    },
    markAllRead: 'Tout marquer comme lu'
  },
  composer: {
    imageAttachmentLimit: limit => `Un message peut contenir jusqu’à ${limit} images. Retirez les images en trop et renvoyez-le.`,
    ...portalComposerCopy.fr,
    message: 'Message',
    switchingProfile: profile => `Passage à ${profile}…`,
    switchingProfileSlow: 'Connexion en cours. Les messages envoyés maintenant attendront et iront à cet agent.',
    switchProfileFailed: profile => `Impossible de passer à ${profile}`,
    willSendTo: profile => `Sera envoyé à ${profile}`,
    placeholderStarting: 'Démarrage de Hermes…',
    placeholderPreparingPlugins: 'Préparation des plugins après mise à jour (minutes)…',
    placeholderReconnecting: 'Reconnexion à Hermes…',
    placeholderFollowUp: 'Envoyer un suivi',
    useSuggestion: 'Utiliser la suggestion',
    browseAllSessions: 'Parcourir toutes les sessions…',
    newSessionPlaceholders: [
      'Sur quoi travaillons-nous ?',
      'Donnez une tâche à Hermes',
      "Qu'avez-vous en tête ?",
      'Décrivez ce dont vous avez besoin',
      "Qu'est-ce qu'on attaque ?",
      "Posez n'importe quelle question",
      'Commencez par un objectif'
    ],
    followUpPlaceholders: [
      'Envoyez un suivi',
      'Ajoutez du contexte',
      'Affinez la demande',
      'Et ensuite ?',
      'Continuez',
      'Poussez plus loin',
      'Ajustez ou continuez'
    ],
    startVoice: 'Démarrer la conversation vocale',
    openDirective: 'Ouvrir',
    queueMessage: "Mettre le message en file d'attente",
    steer: "Diriger l'exécution en cours",
    redirect: "Rediriger l'exécution en cours",
    stop: 'Arrêter',
    send: 'Envoyer',
    speaking: 'Parle',
    transcribing: 'Transcription',
    thinking: 'Réfléchit',
    muted: 'Coupe',
    listening: 'Écoute',
    muteMic: 'Couper le microphone',
    unmuteMic: 'Réactiver le microphone',
    stopListening: "Arrêter l'écoute et envoyer",
    stopShort: 'Arrêter',
    endConversation: 'Terminer la conversation vocale',
    endShort: 'Terminer',
    stopDictation: 'Arrêter la dictée',
    transcribingDictation: 'Transcription de la dictée',
    voiceControls: 'Voix',
    sessionControls: 'Contrôles de session',
    voiceEngine: 'Moteur de conversation vocale',
    voiceEngineChained: 'Reconnaissance vocale + voix Hermes',
    voiceEngineLive: 'GPT-Live (duplex intégral, délègue à Hermes)',
    voiceEngineLiveNeedsKey: 'GPT-Live : connectez-vous à Nous ou ChatGPT, ou ajoutez une clé API OpenAI',
    voiceEngineGeminiLive: 'Gemini Live (duplex intégral, délègue à Hermes)',
    voiceEngineGeminiLiveNeedsKey: 'Gemini Live : ajoutez une clé API Gemini',
    voiceEngineNotInNous: 'GPT-Live utilise votre compte Nous (accès payant), votre connexion ChatGPT ou une clé OpenAI ; les autres voix en direct utilisent votre propre compte xAI, Google ou ElevenLabs. La transcription + la voix Hermes fonctionnent avec Nous.',
    voiceAccessDescription: 'Les voix en direct utilisent votre abonnement, votre propre clé API ou (GPT-Live) votre compte Nous. En Auto, votre abonnement passe en premier, puis votre clé API, puis vos crédits Nous, chacun quand le précédent ne peut pas prendre l’appel.',
    voiceAccessUse: engine => `${engine} utilise`,
    voiceAccessAuto: 'Abonnement d\'abord, puis clé API',
    voiceAccessAutoNous: 'Abonnement d’abord, puis clé API, puis Nous',
    voiceAccessSubscriptionOnly: 'Abonnement uniquement',
    voiceAccessApiKeyOnly: vendor => `Clé API ${vendor} uniquement`,
    voiceAccessNousOnly: 'Crédits Nous uniquement',
    voiceAccessSignedIn: account => `Connexion ${account} : active`,
    voiceAccessNotSignedIn: account => `Connexion ${account} : non connectée`,
    voiceAccessNoSubscription: (engine, vendor) => `${engine} n’a pas d’option de connexion : il fonctionne avec votre clé API ${vendor}.`,
    voiceAccessKeyAdded: vendor => `Clé API ${vendor} : ajoutée`,
    voiceAccessKeyMissing: vendor => `Clé API ${vendor} : non ajoutée`,
    voiceAccessNous: held => (held ? 'Crédits Nous : disponibles (compte Nous payant)' : 'Crédits Nous : indisponibles (compte Nous payant requis)'),
    voiceAccessNousRefresh: 'Crédits Nous : votre connexion Nous sera actualisée au début d’un appel',
    voiceAccessAddKey: 'Ajouter une clé API',
    voiceAccessNextSubscription: account => `Prochain appel : votre forfait ${account}`,
    voiceAccessNextChain: steps => `Prochain appel : ${steps}, chacun quand le précédent ne peut pas prendre l’appel`,
    voiceAccessThen: (before, after) => `${before}, puis ${after}`,
    voiceAccessStepPlan: account => `votre forfait ${account}`,
    voiceAccessStepApiKey: vendor => `votre clé API ${vendor}`,
    voiceAccessStepNous: 'vos crédits Nous',
    voiceAccessNextApiKey: vendor => `Prochain appel : votre clé API ${vendor} (facturée à la minute)`,
    voiceAccessNextNous: 'Prochain appel : vos crédits Nous (facturés à la seconde)',
    voiceAccessNextNone: 'Prochain appel : pas encore disponible.',
    voiceAccessNextPinned: 'Prochain appel : indisponible avec ce choix. Connectez-vous ou choisissez une autre option ci-dessus.',
    voiceAccessVoiceChatGptOnly: 'Cette voix ne fonctionne qu’avec une connexion ChatGPT : les appels utilisent la voix par défaut.',
    voiceAccessVoiceIgnored: 'Cette voix n’est pas disponible avec votre connexion ChatGPT : les appels utilisent la voix par défaut de ChatGPT.',
    voiceEngineChangeFailed: 'Impossible de changer le moteur de conversation vocale',
    voiceEngineChainedShort: 'reconnaissance vocale',
    voiceEngineLiveShort: 'GPT-Live',
    voiceEngineGeminiLiveShort: 'Gemini Live',
    voiceEngineAuto: 'Automatique (meilleure voix en direct avec une clé)',
    voiceEngineAutoPicked: name => `Automatique — ${name}`,
    voiceEngineGrokLive: 'Grok Voice (duplex intégral, délègue à Hermes)',
    voiceEngineGrokLiveNeedsKey: 'Grok Voice : connectez-vous ou ajoutez une clé API xAI',
    voiceEngineElevenLabsLive: 'ElevenLabs Realtime (duplex intégral, délègue à Hermes)',
    voiceEngineElevenLabsLiveNeedsKey: 'ElevenLabs Realtime : ajoutez une clé API ElevenLabs',
    voiceEngineElevenLabsLiveShort: 'ElevenLabs',
    voiceEngineGrokLiveShort: 'Grok Voice',
    voiceEngineSignIn: account => `Se connecter avec ${account}`,
    voiceDictation: 'Dictée vocale',
    speakReplies: 'Lire les réponses à haute voix',
    stopSpeakingReplies: 'Arrêter la lecture des réponses à haute voix',
    wakeWord: phrase => `Mot d'activation « ${phrase} »`,
    wakeWordListening: phrase => `Mot d'activation : « ${phrase} » — écoute en cours`,
    wakeWordOff: phrase => `Mot d'activation : « ${phrase} » — désactivé`,
    wakeWordPausedVoice: phrase => `Mot d'activation : « ${phrase} » — en pause pendant la conversation vocale`,
    lookupLoading: 'Recherche…',
    lookupNoMatches: 'Aucune correspondance.',
    lookupTry: 'Essayez',
    lookupOr: 'ou',
    commonCommands: 'Commandes courantes',
    hotkeys: 'Raccourcis clavier',
    helpFooter: 'ouvre le panneau complet · effacer pour fermer',
    commandDescs: {
      '/help': 'Afficher les commandes slash du bureau',
      '/clear': 'démarrer une nouvelle session',
      '/resume': 'Reprendre une session enregistrée',
      '/details': 'contrôler le niveau de détail de la transcription',
      '/copy': "copier la sélection ou le dernier message de l'assistant",
      '/quit': 'quitter Hermes',
      '/start': 'Accuser réception des pings de démarrage de la plateforme sans répondre',
      '/new': 'Démarrer une nouvelle conversation',
      '/topic': 'Activer ou inspecter les sessions par sujet des MP Telegram',
      '/save': 'Enregistrer la transcription actuelle en JSON',
      '/retry': 'Réessayer le dernier message (le renvoyer à l’agent)',
      '/prompt': 'Rédiger votre prochain prompt dans $EDITOR (markdown), puis l’envoyer',
      '/undo': 'Revenir de N tours utilisateur et relancer (1 par défaut)',
      '/title': 'Renommer la session actuelle',
      '/handoff': 'Transférer cette session vers une plateforme de messagerie',
      '/branch': 'Dériver le dernier message dans une nouvelle conversation',
      '/worktree': 'Afficher, lister, créer ou élaguer des worktrees git isolés',
      '/compress': 'Compresser le contexte de cette conversation',
      '/rollback':
        'Lister ou restaurer les points de contrôle du système de fichiers (les restaurations conservent vos modifications manuelles ; --all les écrase)',
      '/export': 'Exporter un profil (configuration, skills, thème) dans une archive partageable',
      '/import': 'Importer une archive de profil partagée comme nouveau profil',
      '/stop': 'Arrêter le tour actif et les processus en arrière-plan',
      '/pause': "Suspendre globalement tout nouveau travail (arrêt d’urgence) ; '/pause off' reprend",
      '/bg': 'Exécuter un prompt dans une session d’arrière-plan distincte',
      '/btw': 'Poser une question annexe sur cette conversation sans l’interrompre',
      '/agents': 'Afficher les agents actifs et les tâches en cours',
      '/journey': 'Ouvrir le graphe de mémoire — skills et souvenirs au fil du temps',
      '/queue':
        'Mettre un prompt en file pour le prochain tour, ou lister/modifier/supprimer/déplacer/vider les prompts en file',
      '/steer': 'Injecter un message après le prochain appel d’outil sans interrompre',
      '/goal':
        'Définir un objectif permanent sur lequel Hermes travaille au fil des tours jusqu’à ce qu’il soit atteint',
      '/refine': 'Passer en revue cette conversation maintenant et enregistrer les leçons en mémoire/skills',
      '/review': 'Lancer un sous-agent indépendant pour relire le travail qui vient d’être discuté (PR, code, docs)',
      '/loop': 'Relancer un prompt à intervalle régulier dans cette session',
      '/plan': 'Écrire un plan d’implémentation markdown dans .hermes/plans/ sans rien exécuter',
      '/moa': 'Exécuter un prompt avec le préréglage Mixture of Agents par défaut, puis restaurer votre modèle',
      '/status': 'Afficher l’état de la session actuelle',
      '/context':
        'Afficher la vue détaillée de la fenêtre de contexte avec jauge d’utilisation, répartition par catégorie, statistiques de compression et débit',
      '/whoami': 'Afficher votre accès aux commandes slash (admin / utilisateur)',
      '/profile': 'Changer de profil Hermes actif',
      '/personality': 'Définir une personnalité prédéfinie',
      '/timestamps': 'Afficher/masquer les horodatages [HH:MM] sur les messages et /history',
      '/diff': 'Afficher les modifications git dans le répertoire de travail',
      '/yolo': 'Activer/désactiver YOLO — approuver automatiquement les commandes dangereuses',
      '/approvals': 'Afficher ou définir le mode d’approbation persistant des commandes dangereuses',
      '/reasoning': 'Effort ou affichage du raisonnement [<level> [--global]|show|hide|full|clamp]',
      '/skin': 'Changer de thème de bureau ou passer au suivant',
      '/wake': 'Contrôler l’écoute du mot d’activation du bureau [on|off|status]',
      '/tools': 'Gérer les outils : /tools [list|disable|enable] [name...]',
      '/memory': 'Examiner les écritures mémoire en attente / activer ou désactiver la validation',
      '/bundles': 'Lister les lots de skills (alias /<name> pour plusieurs skills)',
      '/pet': 'Afficher/masquer ou adopter une mascotte petdex (/pet, /pet list, /pet boba)',
      '/hatch': 'Générer une nouvelle mascotte (ouvre le générateur)',
      '/learn':
        'Apprendre une skill réutilisable à partir de ce que vous décrivez (dossiers, URL, cette conversation, notes)',
      '/init': 'Générer ou mettre à jour les instructions de projet AGENTS.md à partir d’une analyse du dépôt',
      '/suggestions': 'Examiner les automatisations suggérées',
      '/blueprint': 'Configurer une automatisation à partir d’un modèle',
      '/browser': 'Gérer le navigateur de l’agent [connect|disconnect|status]',
      '/palette': 'Ouvrir la palette de commandes floue (aussi Ctrl+P)',
      '/usage':
        'Afficher l’utilisation des jetons et les limites de débit ; `reset` utilise une réinitialisation de limite Codex en réserve',
      '/platform': 'Suspendre, reprendre ou lister une plateforme de gateway en échec',
      '/version': 'Afficher la version de Hermes Agent',
      '/debug': 'Rapport de débogage (versions, clés de configuration, compteurs d’erreurs ; aucun texte de journal) : affiche d\'abord l\'avis de confidentialité ; /debug upload partage les liens',
      '/model': 'Changer le modèle de cette session'
    },
    hotkeyDescs: {
      'composer.mention': 'référencer des fichiers, dossiers, URLs, git',
      'composer.slash': 'palette de commandes slash',
      'composer.help': 'aide rapide (effacer pour fermer)',
      'composer.sendNewline': 'envoyer · Shift+Entrée pour un retour à la ligne',
      'composer.sendQueued': "envoyer le prochain tour en file d'attente",
      'keybinds.openPanel': 'tous les raccourcis clavier',
      'composer.cancel': "fermer le popover · annuler l'exécution",
      'composer.history': 'parcourir le popover / historique'
    },
    attachUrlTitle: 'Attacher une URL',
    attachUrlDesc: "Hermes récupérera la page et l'inclura comme contexte pour ce tour.",
    urlPlaceholder: 'https://example.com/post',
    urlHintPre: "Incluez l'URL complète, par ex. ",
    attach: 'Attacher',
    queued: count => `${count} en file d'attente`,
    queuedPaused: count => `${count} en file d'attente — en pause`,
    queuedOffline: count => `${count} en file d'attente — en attente de reconnexion`,
    queueUnconfirmedNote: "A peut-être déjà été exécuté. Vérifiez la discussion avant de l'envoyer à nouveau.",
    queueNotSentNote: "N'a pas pu être envoyé. Envoyez-le à nouveau.",
    queuedAutomatic: count => `${count} automatique${count === 1 ? '' : 's'}`,
    queueAutomaticNote: 'Automatique, ne vient pas de vous',
    attachmentOnly: 'Tour avec seulement des pièces jointes',
    emptyTurn: 'Tour vide',
    hiddenQueued: 'Note de configuration',
    attachments: count => `${count} ${count === 1 ? 'pièce jointe' : 'pièces jointes'}`,
    editingInComposer: 'Modification dans le compositeur',
    editingQueuedInComposer: "Modification du tour en file d'attente dans le compositeur",
    restoredDraftNotice: 'Votre message non envoyé a été restauré',
    restoredDraftUndo: 'Annuler',
    queueEdit: 'Modifier',
    queueExpand: 'Déplier',
    queueCollapse: 'Replier',
    queueSendNext: 'Suivant',
    queueSteer: 'Diriger — réorienter maintenant le tour en cours',
    queueSend: 'Envoyer',
    queueDelete: 'Supprimer',
    queueResume: 'Reprendre',
    queueResumeTip: "Mis en pause par Arrêter — reprendre l'envoi des tours en file d'attente",
    queueLostNote: 'Tour perdu pendant le redémarrage',
    workerChecking: 'Vérification de l’exécution précédente',
    workerPaused: 'Discussion en pause. L’exécution précédente est peut-être encore en cours.',
    workerStillPaused: 'Toujours en pause. L’exécution précédente est peut-être encore en cours.',
    workerCheckAgain: 'Vérifier à nouveau',
    workerInspect: 'Voir la progression',
    workerLeavePaused: 'Laisser en pause',
    workerCheckFailed: 'Échec de la vérification. Cette discussion reste en pause.',
    workerNoProgress: 'Aucune progression enregistrée pour le moment.',
    workerReadFailed: 'Impossible de lire la progression enregistrée.',
    restoreImageDraft: "Restaurer le brouillon d'image",
    queueCancelFailed: "Impossible de retirer le tour en file d'attente",
    steerAnsweredTitle: 'La correction a atteint l\'agent',
    steerAnsweredBody: 'La connexion a été coupée, mais Hermes indique que l\'agent a reçu votre correction et a répondu ensuite avant la fin du tour. Elle n\'a pas été renvoyée — vérifiez dans la réponse si elle a eu un effet.',
    steerUnansweredTitle: 'Correction envoyée, sans réponse',
    steerUnansweredBody: 'Votre correction a été envoyée, mais le tour s\'est terminé avant que l\'agent n\'y réponde. Elle n\'a pas été renvoyée — vérifiez si elle a eu un effet avant de la répéter.',
    steerUnknownTitle: 'Correction non confirmée',
    steerUnknownBody: 'La connexion a été coupée avant que Hermes ne confirme votre correction, et sa livraison ne peut pas être vérifiée. Elle n\'a pas été renvoyée — consultez la conversation avant de la répéter.',
    steerRanSeparatelyTitle: 'Envoyé comme message distinct',
    steerRanSeparatelyBody: 'La connexion a été coupée avant que Hermes n\'oriente votre correction dans le tour en cours : la file l\'a donc exécutée comme un tour distinct. Elle a été livrée et n\'est pas renvoyée — sa réponse est dans la conversation.',
    steerRanSeparatelyFailedTitle: 'Envoyé comme message distinct, en échec',
    steerRanSeparatelyFailedBody: 'La connexion a été coupée avant que Hermes n\'oriente votre correction dans le tour en cours : la file l\'a donc exécutée comme un tour distinct, qui s\'est terminé par une erreur. Elle a été livrée et n\'est pas renvoyée — consultez l\'erreur dans la conversation.',
    queueLostDiscard: 'Ignorer',
    queueLostDiscardTip:
      "La passerelle a redémarré en plein tour et ne peut pas le terminer. Ignorez-le pour que les tours en file d'attente derrière lui s'exécutent.",
    queueStuckTitle: "Message en file d'attente non envoyé",
    queueStuckBody:
      "Un tour en file d'attente a continué à échouer lors de l'envoi. Il est toujours en file d'attente — essayez de l'envoyer à nouveau.",
    queueUnsavedTitle: "Message en file d'attente non enregistré",
    queueUnsavedBody:
      "Hermes n'a pas pu enregistrer votre message en file d'attente sur cet appareil. Il sera tout de même envoyé, mais gardez Hermes ouvert jusque-là, sinon le message sera perdu.",
    queueDroppedTitle: "Élément en file d'attente abandonné",
    queueDroppedBody:
      "Cette entrée d'arrière-plan a été abandonnée car sa session n'a pas pu être reprise après plusieurs tentatives. Le reste de la file d'attente est inchangé.",
    previewUnavailable: 'Aperçu indisponible',
    previewLabel: label => `Aperçu ${label}`,
    couldNotPreview: label => `Impossible d'apercevoir ${label}`,
    removeAttachment: label => `Supprimer ${label}`,
    dictating: 'Dictée',
    preparingAudio: "Préparation de l'audio",
    tapToHearReply: 'Touchez pour écouter la réponse',
    speakingResponse: 'Lecture de la réponse',
    readingAloud: 'Lecture à haute voix',
    themeSuggestions: 'Suggestions de thème du bureau',
    noMatchingThemes: 'Aucun thème correspondant.',
    themeTryPre: 'Essayez ',
    themeTryPost: '.',
    attachLabel: 'Attacher',
    files: 'Fichiers…',
    folder: 'Dossier…',
    images: 'Images…',
    pasteImage: 'Coller une image',
    url: 'URL…',
    promptSnippets: "Extraits d'invite…",
    tipPre: 'Conseil : tapez ',
    tipPost: ' pour référencer des fichiers en ligne.',
    snippetsTitle: "Extraits d'invite",
    snippetsDesc: 'Choisissez une invite de démarrage à insérer dans le compositeur.',
    dropFiles: 'Déposez des fichiers pour les attacher',
    dropSession: 'Déposez pour lier cette conversation',
    snippets: {
      codeReview: {
        label: 'Revue de code',
        description:
          'Audit des modifications actuelles à la recherche de régressions, de cas limites oubliés et de tests manquants.',
        text: 'Veuillez examiner cela à la recherche de bugs, de régressions et de tests manquants.'
      },
      implementationPlan: {
        label: "Plan d'implémentation",
        description: 'Élaborez une approche avant de toucher au code pour que la différence reste ciblée.',
        text: "Veuillez élaborer un plan d'implémentation concis avant de modifier le code."
      },
      explainThis: {
        label: 'Expliquez ceci',
        description: 'Parcourez comment le code sélectionné fonctionne et liez les fichiers clés.',
        text: 'Veuillez expliquer comment cela fonctionne et pointez-moi vers les fichiers clés.'
      }
    }
  },
  statusStack: {
    rosterDelayed: seconds => `Mises à jour des sous-agents retardées · ${seconds} s`,
    hideStack: 'Masquer la pile d’état',
    showStack: 'Afficher la pile d’état',
    agents: 'Agents',
    background: count => `${count} arrière-plan`,
    backgroundTask: 'Tâche en arrière-plan',
    subagent: 'Sous-agent',
    goalActive: 'Objectif actif',
    goalBlocked: 'Objectif bloqué',
    goalNeedsYou: 'Objectif en attente de vous',
    goalDone: 'Objectif terminé',
    goalPaused: 'Objectif en pause',
    goalWaiting: 'Objectif en attente',
    subagents: count => `${count} sous-agent${count === 1 ? '' : 's'}`,
    todos: (done, total) => `Tâches ${done}/${total}`,
    previousTodos: (done, total) => `Tâches précédentes ${done}/${total}`,
    running: 'En cours',
    tasksRunning: count => `${count} tâche${count === 1 ? '' : 's'} en cours`,
    stop: 'Arrêter',
    dismiss: 'Rejeter',
    exit: code => `sortie ${code}`,
    control: {
      goalActiveTurns: (turn, maxTurns) => `Tour ${turn}/${maxTurns}`,
      goalDoneTurns: turns => `${turns} tour${turns === 1 ? '' : 's'}`,
      goalTurn: turn => `Tour ${turn}`,
      goalActions: "Actions de l'objectif",
      copyGoal: 'Copier l’objectif',
      editGoal: 'Modifier l’objectif',
      stopGoal: 'Arrêter l’objectif',
      viewDetails: 'Voir les détails',
      addCriterion: 'Ajouter un critère',
      addCriterionDialogTitle: 'Ajouter un critère',
      addCriterionPlaceholder: 'Saisissez le critère...',
      criterionLabel: 'Critère',
      pauseGoal: "Mettre l'objectif en pause",
      resumeGoal: "Reprendre l'objectif",
      continueGoal: turns => `Continuer ${turns} tours de plus`,
      resumeNow: 'Reprendre maintenant',
      clearGoal: "Supprimer l'objectif",
      clearGoalConfirmTitle: "Supprimer l'objectif ?",
      clearGoalConfirmBody: "Voulez-vous vraiment supprimer l'objectif actif ? Cette action est irréversible.",
      copyCriterion: index => `Copier le critère ${index}`,
      removeCriterion: index => `Supprimer le critère ${index}`,
      removeCriterionConfirmTitle: index => `Supprimer le critère ${index} ?`,
      removeCriterionConfirmBody: index => `Voulez-vous vraiment supprimer le critère ${index} ?`,
      clearCriteria: 'Supprimer tous les critères',
      clearCriteriaConfirmTitle: 'Supprimer tous les critères ?',
      clearCriteriaConfirmBody: 'Voulez-vous vraiment supprimer tous les critères de cet objectif ?',
      criteriaHeader: count => `Critères · ${count}`,
      noCriteria: 'Aucun critère',
      goalDetailsTitle: "Détails de l'objectif",
      objectiveLabel: 'Objectif',
      goalChangedReopen: 'Cet objectif a changé depuis que vous avez ouvert cette fenêtre. Annulez et rouvrez-la pour modifier l’objectif actuel.',
      contractOutcome: 'Résultat attendu',
      contractVerification: 'Vérification',
      contractConstraints: 'Contraintes',
      contractBoundaries: 'Limites',
      contractStopWhen: "Condition d'arrêt",
      waitBarrierTitle: "Condition d'attente",
      waitUntil: target => `En attente jusqu'à ${target}`,
      waitSession: target => `En attente de la session ${target}`,
      waitPid: pid => `En attente du processus ${pid}`,
      qualityGatesTitle: 'Contrôles qualité',
      gateCommand: 'Commande',
      gateAttempts: (attempts, max) => `${attempts}/${max} tentatives`,
      gateTimeout: seconds => `Délai maximal : ${seconds} s`,
      gateLastExit: code => (code === null ? 'En attente' : `Code de sortie : ${code}`),
      loopActive: 'Boucle active',
      loopPaused: 'Boucle en pause',
      loopDeferred: 'Boucle différée',
      loopFinished: 'Boucle terminée',
      loopRuns: runs => `${runs} exécution${runs === 1 ? '' : 's'}`,
      loopRunCount: (current, total) => `Exécution ${current}/${total}`,
      loopNext: time => `prochaine : ${time}`,
      loopEverySeconds: seconds => `toutes les ${seconds} s`,
      loopEveryMinutes: minutes => `toutes les ${minutes} min`,
      loopEveryHours: hours => `toutes les ${hours} h`,
      loopSelfPaced: 'rythme autonome',
      loopActions: 'Actions de la boucle',
      pauseLoop: 'Mettre la boucle en pause',
      resumeLoop: 'Reprendre la boucle',
      stopLoop: 'Arrêter la boucle',
      stopLoopConfirmTitle: 'Arrêter la boucle ?',
      stopLoopConfirmBody: 'Voulez-vous vraiment arrêter cette boucle ?',
      dismissLoop: 'Masquer la boucle',
      dismissGoal: 'Masquer l’objectif',
      goalIdleHours: hours => `inactif depuis ${hours} h`,
      goalIdleDays: days => `inactif depuis ${days} j`,
      loopPromptLabel: 'Consigne',
      loopCadenceLabel: 'Fréquence',
      loopUntilLabel: "Condition d'arrêt",
      loopDeferredNotice: 'Un objectif actif contrôle actuellement la session.',
      loopAwaitingResponse: "En attente d'une réponse",
      heartbeatActive: 'Suivi périodique actif',
      heartbeatPaused: 'Suivi périodique en pause',
      heartbeatEveryMinutes: minutes => `toutes les ${minutes} min`,
      heartbeatEveryHours: hours => `toutes les ${hours} h`,
      heartbeatEverySeconds: seconds => `toutes les ${seconds} s`,
      heartbeatNext: time => `prochain : ${time}`,
      dueWaitingForIdle: 'échu — en attente de disponibilité',
      heartbeatActions: 'Actions du suivi périodique',
      pauseHeartbeat: 'Mettre le suivi en pause',
      resumeHeartbeat: 'Reprendre le suivi',
      clearHeartbeat: 'Supprimer le suivi',
      clearHeartbeatConfirmTitle: 'Supprimer le suivi périodique ?',
      clearHeartbeatConfirmBody: 'Voulez-vous vraiment supprimer ce suivi périodique ?',
      heartbeatFiredCount: count => `Déclenché ${count} fois`,
      actionFailed: msg => `Échec de l'action : ${msg}`,
      actionSucceeded: 'Action réussie',
      copySuccess: 'Critère copié dans le presse-papiers',
      copyFailure: 'Impossible de copier le critère dans le presse-papiers',
      continuationFailed: "Impossible de soumettre la poursuite de l'objectif",
      continuationQueued: 'Objectif repris — poursuite en attente de la fin du tour actuel',
      continuationBusy:
        "Objectif repris — session occupée, arrêtez d'abord la réponse en cours (bouton Stop ou Échap) pour poursuivre",
      controlUnavailable: msg => `Commandes de session indisponibles : ${msg}`,
      mustUsePlatform: platform => `C'est une discussion ${platform}. Faites-le dans ${platform}.`,
      cannotControl: 'Cette discussion ne peut pas être contrôlée depuis ici.',
      dismissError: "Masquer l'erreur",
      add: 'Ajouter'
    },
    coding: {
      title: 'Arbre de travail',
      noBranch: 'Aucune branche',
      detached: 'détaché',
      clean: 'Propre',
      changed: count => `${count} ${count === 1 ? 'modifié' : 'modifiés'}`,
      ahead: count => `${count} en avance`,
      behind: count => `${count} en retard`,
      review: 'Revoir',
      close: 'Fermer',
      openChanges: 'Ouvrir les modifications',
      openFile: 'Ouvrir le fichier',
      stage: 'Mettre en zone de préparation',
      unstage: 'Retirer de la zone de préparation',
      stageAll: 'Tout mettre en zone de préparation',
      viewAsTree: 'Voir en arbre',
      viewAsList: 'Voir en liste',
      revert: 'Rétablir',
      revertAll: 'Tout rétablir',
      revertConfirm:
        "Abandonner les modifications de ce fichier et le rétablir à l'état validé ? Cela ne peut pas être annulé.",
      revertFolderConfirm:
        'Tout ce dossier est nouveau. Le supprimer avec tout son contenu ? Cela ne peut pas être annulé.',
      revertAllConfirm:
        "Abandonner toutes les modifications et rétablir les fichiers à l'état validé ? Cela ne peut pas être annulé.",
      revertAllCount: (count: number, newFolders: number) =>
        `Modifications abandonnées : ${count}${newFolders > 0 ? `, dont nouveaux dossiers avec tout leur contenu : ${newFolders}` : ''}.`,
      listTruncated: (shown: number, total: number) =>
        `${shown} modifications affichées sur ${total}. « Tout mettre en zone de préparation », « Tout rétablir » et « Valider » concernent aussi les autres.`,
      staged: 'En zone de préparation',
      noChanges: 'Aucune modification',
      notRepo: 'Pas un dépôt git',
      noDiff: 'Aucune différence à afficher',
      noDiffBecause: {
        failed: 'Impossible de charger les modifications.',
        outside: 'Ce fichier se trouve en dehors du dossier qui peut être affiché ici.',
        refused: 'Ce fichier est protégé et ne peut pas être affiché ici.'
      },
      scopeUncommitted: 'Non validé',
      scopeBranch: 'Branche',
      scopeLastTurn: 'Dernier tour',
      pinnedTo: title => `Épinglé à ${title}`,
      pinnedToOtherChat: 'Épinglé à une autre discussion',
      ...frReviewContext,
      commit: 'Valider',
      commitAndPush: 'Valider et pousser',
      commitPlaceholder: shortcut => `Message (${shortcut} pour valider)`,
      generateCommitMessage: 'Générer un message de validation',
      stopGenerating: 'Arrêter la génération',
      createPr: 'Créer une PR',
      openPr: 'Ouvrir une PR',
      ghMissing: 'Installez la CLI GitHub (gh) et connectez-vous pour ouvrir des PR',
      agentShip: "Demander à Hermes d'ouvrir une PR",
      agentShipUnavailable: "La conversation à l'origine de ces modifications n'est pas affichée.",
      agentShipPrompt:
        'Passez en revue les modifications actuelles, validez-les avec un message de validation conventionnel clair, poussez la branche, puis ouvrez une pull request.',
      newBranch: 'Nouvelle branche',
      branchOffFrom: base => `Nouvelle branche à partir de ${base}`,
      switchTo: branch => `Basculer vers ${branch}`,
      switchFailed: branch => `Impossible de basculer vers ${branch}`,
      branchInFolder: (branch, folder) => `${branch}, extraite dans ${folder}`,
      sessionBranches: count => (count === 1 ? '1 branche' : `${count} branches`),
      sessionBranchesTitle: 'Branches sur lesquelles travaille ce chat',
      mainLane: 'Ce chat',
      worktrees: 'Worktrees'
    }
  },
  updates: {
    discontinuedTitle: "Cette version de Hermes n'est plus prise en charge",
    discontinuedBody:
      "Cette version de Hermes n'est plus prise en charge et risque de ne plus fonctionner — désinstallez-la. Vos données restent sur le disque.",
    channels: { stable: 'Stable', canary: 'Canary' },
    appName: 'Hermes',
    availableBodyRelease: tag => `La version ${tag} est prête à être installée.`,
    releaseAvailable: tag => `La version ${tag} est disponible.`,
    checkingShort: 'Vérification…',
    availableBodyAppInstaller:
      'Une nouvelle version de Hermes est prête. Hermes va se fermer, Windows terminera la mise à jour, puis Hermes rouvrira automatiquement.',
    applyingBodyAppInstaller:
      "Hermes va se fermer et Windows terminera la mise à jour. Hermes rouvrira ensuite automatiquement — vous n'avez rien à faire.",
    applyingCloseAppInstaller:
      'Cette fenêtre va se fermer, Windows terminera la mise à jour et Hermes rouvrira automatiquement.',
    checkUnknownTitleAppInstaller: 'Impossible de vérifier les mises à jour',
    checkUnknownBodyAppInstaller:
      "Windows n'a pas pu rechercher les mises à jour. Elles s'installent également automatiquement au redémarrage de Hermes.",
    versionDetailsTitle: 'Détails de la version',
    versionDetailsBody:
      "Cette installation est gérée hors de l'application. Mettez-la à jour de la même manière que vous l'avez installée.",
    versionDetailsVersion: 'Version',
    versionDetailsClient: 'Cet appareil',
    versionDetailsBackend: 'Backend connecté',
    versionDetailsCommit: 'Commit',
    versionDetailsBuildOrigin: 'Origine de la compilation',
    versionDetailsDistribution: 'Distribution',
    versionDetailsDistributionDesktop: 'Application Desktop',
    versionDetailsDistributionDesktopMsix: 'Application Desktop (MSIX)',
    versionDetailsDistributionDesktopInstaller: 'Application Desktop (installateur)',
    versionDetailsDistributionSourceInstaller: "Code source (script d'installation)",
    versionDetailsDistributionSourceInstallerDesktop: "Code source (script d'installation) + hermes desktop",
    versionDetailsDistributionSource: 'Code source',
    versionDetailsDistributionSourceDesktop: 'Code source + hermes desktop',
    versionDetailsDistributionStore: 'Microsoft Store',
    versionDetailsRuntime: "Environnement d'exécution",
    versionDetailsRuntimeEmbedded: "Environnement d'exécution intégré",
    versionDetailsRuntimeExternal: "Externe (utilise l'environnement d'exécution du système)",
    versionDetailsInstallId: "ID d'installation",
    versionDetailsUncommittedChanges: 'modifications non commitées',
    version: value => `Version ${value}`,
    versionUnavailable: 'Version indisponible',
    bundleOutOfSync: "Version de l'application obsolète",
    bundleOutOfSyncDesc:
      "Le runtime Hermes a été mis à jour, mais l'application Desktop utilise encore une ancienne version. Les nouvelles fonctions de l'interface, comme le mode Bot, resteront absentes jusqu'à sa mise à jour. Lancez la mise à jour ci-dessous pour reconstruire l'application. Si cet avertissement persiste, réinstallez-la avec le dernier installateur Desktop.",
    bundleOutOfSyncAction: "Obtenir l'installateur",
    bundleSwapPending: 'Redémarrez pour terminer la mise à jour',
    bundleSwapPendingDesc:
      "L'application mise à jour est déjà installée — Hermes doit seulement redémarrer pour la charger. Vos conversations et paramètres sont préservés.",
    bundleSwapPendingAction: 'Redémarrer Hermes',
    checkNow: 'Vérifier maintenant',
    seeWhatsNew: 'Voir les nouveautés',
    releaseNotes: 'Notes de version',
    autoUpdate: {
      title: 'Installer les mises à jour automatiquement',
      desc: 'Au premier lancement après votre connexion, Hermes récupère la dernière mise à jour de votre canal et redémarre. Il attend si une passerelle est occupée, et ne fait qu’une tentative par connexion.',
      descBootScoped:
        'Au premier lancement après le démarrage de cet ordinateur, Hermes récupère la dernière mise à jour de votre canal et redémarre. Il attend si une passerelle est occupée, et ne fait qu’une tentative par démarrage. (Ce système n’expose pas de sessions de connexion : « par connexion » devient donc « par démarrage ».)',
      unsupported: 'Les mises à jour automatiques sont disponibles sur macOS et Linux.',
      saveFailed: 'Impossible de modifier les mises à jour automatiques',
      deferredTitle: 'Mise à jour automatique en attente',
      deferredMessage:
        'Une passerelle est en train d’exécuter une tâche. Hermes se mettra à jour dès qu’elle sera terminée.',
      skippedTitle: 'Mise à jour automatique ignorée',
      skippedDirty:
        'Ce dépôt Hermes contient des modifications locales ; il n’a donc pas été mis à jour automatiquement. Mettez-le à jour manuellement quand vous serez prêt.',
      skippedUnreleasedBranch:
        'Ce dépôt Hermes suit une branche qui n’est pas la ligne de publication ; il n’a donc pas été mis à jour automatiquement. Mettez-le à jour manuellement quand vous serez prêt.',
      checkFailed: 'Hermes n’a pas pu rechercher de mises à jour. Nouvel essai à votre prochaine connexion.',
      last: (outcome: string, age: string) => `Dernière mise à jour automatique : ${outcome} · ${age}`,
      outcomes: {
        'handed-off': 'installée',
        updated: 'installée',
        'up-to-date': 'déjà à jour',
        failed: 'échec',
        'skipped-dirty': 'ignorée (modifications locales)',
        'skipped-unsupported': 'non prise en charge pour cette installation',
        'skipped-busy': 'ignorée (une mise à jour était déjà en cours)',
        'skipped-unreleased-branch': 'ignorée (la branche n’est pas la ligne de publication)',
        'check-failed': 'vérification impossible',
        'deferred-timeout': 'ignorée (passerelle restée occupée)'
      }
    },
    onLatest: 'Vous utilisez la dernière version.',
    installing: "Une mise à jour est en cours d'installation.",
    cantReach: "Impossible d'atteindre le serveur de mises à jour.",
    tapCheck: 'Cliquez sur « Vérifier maintenant » pour rechercher des mises à jour.',
    updateReady: count => `Une nouvelle mise à jour est prête (${count} changement${count === 1 ? '' : 's'} inclus).`,
    updateReadyUnknown: 'Une nouvelle mise à jour est prête.',
    lastChecked: age => `Dernière vérification ${age}`,
    justNowSuffix: " · à l'instant",
    never: 'jamais',
    justNow: "à l'instant",
    minAgo: count => `il y a ${count} min`,
    hoursAgo: count => `il y a ${count} h`,
    daysAgo: count => `il y a ${count} j`,
    stages: {
      idle: 'Préparation…',
      prepare: 'Préparation…',
      fetch: 'Téléchargement…',
      pull: 'Presque prêt…',
      pydeps: 'Finalisation…',
      update: 'Mise à jour de Hermes…',
      rebuild: "Reconstruction de l'application de bureau…",
      restart: 'Redémarrage de Hermes…',
      done: 'Mise à jour terminée',
      manual: 'Mise à jour depuis votre terminal',
      guiSkew: "Mettre à jour l'application de bureau",
      error: 'Mise à jour en pause'
    },
    checking: 'Recherche de mises à jour…',
    checkFailedTitle: 'Impossible de vérifier les mises à jour',
    tryAgain: 'Réessayer',
    notAvailableTitle: 'Mise à jour indisponible',
    unsupportedMessage: "Cette version de Hermes ne peut pas se mettre à jour depuis l'application.",
    connectionRetry: 'Vérifiez votre connexion et réessayez.',
    gitUnusable: 'Hermes n’a pas pu exécuter Git sur cet ordinateur et n’a donc pas pu rechercher de mises à jour.',
    connectionSettings: 'Paramètres de connexion',
    openDownloadPage: 'Ouvrir la page de téléchargement',
    latestBody: 'Vous utilisez la dernière version.',
    latestBodyBackend: 'Le backend utilise la dernière version.',
    latestBodyBackendTrack: track => `Le backend utilise la dernière version (${track}).`,
    latestBodyBackendAhead: track => `Le backend est en avance sur la dernière version (${track}).`,
    allSetTitle: 'Tout est prêt',
    availableTitle: 'Nouvelle mise à jour disponible',
    availableBody: 'Une nouvelle version de Hermes est prête à être installée.',
    availableTitleBackend: 'Mise à jour du backend disponible',
    availableBodyBackend: 'Une version plus récente du backend Hermes connecté est prête à être installée.',
    availableBodyNoChangelog:
      "Une version plus récente est prête. Les notes de version ne sont pas disponibles pour ce type d'installation.",
    updateNow: 'Mettre à jour maintenant',
    restartToUpdate: 'Redémarrer pour mettre à jour',
    updateStagedReady: 'Mise à jour prête — redémarrer pour appliquer',
    updatePreparingBackground: 'Préparation de la mise à jour en arrière-plan…',
    maybeLater: 'Peut-être plus tard',
    moreChanges: count =>
      `+ ${count} ${count === 1 ? 'changement supplémentaire inclus' : 'changements supplémentaires inclus'}.`,
    copyFullLog: 'Copier le journal complet des modifications',
    manualTitle: 'Mise à jour depuis votre terminal',
    manualUnavailableTitle: 'Mise à jour impossible ici',
    manualBody:
      "Vous avez installé Hermes depuis la ligne de commande, les mises à jour s'y effectuent donc aussi. Collez ceci dans votre terminal :",
    manualPickedUp: 'Hermes prendra en compte la nouvelle version au prochain lancement.',
    manualBodyBackend:
      'Le backend Hermes est géré en dehors de cette app. Exécutez ceci sur le serveur qui l’héberge :',
    manualPickedUpBackend: 'Le backend chargera la nouvelle version une fois la mise à jour terminée.',
    guiSkewTitle: "Mettre à jour l'application de bureau",
    guiSkewBody:
      "Le backend a été mis à jour, mais ce package d'application de bureau ne l'a pas été. Mettez à jour ou réinstallez l'application de bureau Hermes (votre AppImage / .deb / .rpm) pour qu'elle corresponde.",
    copy: 'Copier',
    copied: 'Copié',
    done: 'Terminé',
    applyingBody:
      'Le programme de mise à jour de Hermes prend le relais dans sa propre fenêtre et rouvre Hermes automatiquement une fois terminé. Ne rouvrez pas Hermes vous-même pendant la mise à jour.',
    applyingBodyBackend:
      'Le backend distant applique la mise à jour et va redémarrer. Hermes se reconnecte automatiquement à son retour.',
    applyingClose: 'Cette fenêtre se fermera pendant la mise à jour, puis Hermes se rouvre seul.',
    errorTitle: 'Mise à jour non terminée',
    errorBody: "Pas de souci — rien n'a été perdu. Vous pouvez réessayer maintenant.",
    blockerTitle: 'Fermer les aperçus locaux pour mettre à jour Hermes ?',
    blockerBody:
      'Hermes doit arrêter ces aperçus locaux avant la mise à jour. Aucun de vos fichiers ne sera modifié ni supprimé.',
    foreignBlockerTitle: 'Fermez les autres processus pour mettre à jour Hermes',
    foreignBlockerBody:
      "Hermes ne peut pas fermer automatiquement ces processus en toute sécurité. Fermez l'application, le terminal ou le service qui possède chacun d'eux, puis relancez la mise à jour.",
    mixedBlockerBody:
      'Hermes peut fermer les aperçus locaux ci-dessous. Les autres processus doivent être fermés manuellement avant de poursuivre la mise à jour.',
    closePreviewsAndUpdate: 'Fermer les aperçus et mettre à jour',
    closePreviewsAndCheckAgain: 'Fermer les aperçus et revérifier',
    localPreview: 'Aperçu local',
    portLabel: port => `Port ${port}`,
    pidLabel: pid => `PID ${pid}`,
    technicalDetails: 'Détails techniques',
    notNow: 'Pas maintenant',
    clientAlsoBehindTitle: "L'application Desktop n'est pas à jour",
    clientAlsoBehindMessage:
      'Le backend est à jour, mais cette application Desktop utilise encore une ancienne version. Mettez-la à jour pour profiter des derniers correctifs.',
    clientAlsoBehindAction: "Mettre à jour l'application Desktop",
    everythingDispatched: 'Mise à jour envoyée',
    everythingSkipped: 'Ignorée',
    everythingRowFailed: 'Échec de la mise à jour',
    everythingFanoutFailedTitle: 'Impossible de mettre à jour les autres instances',
    changeLogNew: 'Nouveautés',
    changeLogFixed: 'Corrigé',
    changeLogFaster: 'Plus rapide',
    changeLogImproved: 'Amélioré',
    changeLogOther: 'Autres améliorations',
    changeLogFallbackLabel: 'Dans cette mise à jour',
    changeLogFallbackItem: 'Améliorations et corrections',
    wait: frUpdateWait,
    applyStatus: {
      preparing: 'Mise à jour du backend…',
      pulling: 'Mise à jour du backend…',
      restarting: 'Redémarrage du backend pour charger la mise à jour…',
      notAvailable: 'Mise à jour indisponible pour ce backend.',
      failed: 'Échec de la mise à jour du backend.',
      noReturn:
        "Le backend ne s'est pas reconnecté. La mise à jour n'est peut-être pas terminée — vérifiez l'hôte du backend."
    }
  },
  install: {
    stageStates: {
      pending: 'En attente',
      running: 'Installation',
      succeeded: 'Terminé',
      skipped: 'Ignoré',
      failed: 'Échoué'
    },
    oneTimeTitle: 'Hermes nécessite une installation unique',
    unsupportedDesc: platform =>
      `L'installation automatisée au premier lancement n'est pas encore disponible sur ${platform}. Ouvrez le Terminal et exécutez la commande ci-dessous, puis relancez cette application. Les lancements suivants ignoreront cette étape.`,
    installCommand: "Commande d'installation",
    copyCommand: 'Copier la commande',
    viewDocs: "Voir la documentation d'installation",
    installTo: 'Sera installé dans',
    retryAfterRun: "Je l'ai exécuté — réessayer",
    chooseCloudAgents: 'Choisissez les agents à connecter. Le premier sélectionné s’ouvrira maintenant.',
    runLocally: 'Exécuter Hermes en local',
    fullDesktopDownload: 'Ouvrir la page de téléchargement de l’application de bureau complète.',
    remoteAccessOff: 'Par défaut, les agents distants n’ont pas accès à cet ordinateur.',
    changeCloudAccount: 'Utiliser un autre compte ou une autre équipe',
    setupChoiceTitle: 'Configurer Hermes Desktop',
    setupChoiceDesc:
      'Connectez cette application à un gateway Hermes que vous exécutez déjà, ou installez Hermes localement sur cet ordinateur.',
    connectExistingTitle: 'Se connecter à un Hermes existant',
    connectExistingShort: 'Connecter un existant',
    connectExistingDesc:
      'Utilisez un backend distant avec un jeton de session ou une connexion par navigateur. Aucune installation locale ne démarrera.',
    installLocalTitle: 'Installer Hermes localement',
    installLocalDesc: 'Téléchargez Hermes, créez son environnement Python et exécutez le backend sur cet ordinateur.',
    localStartUnavailable: "L'installation locale n'a pas pu démarrer. Redémarrez Hermes Desktop et réessayez.",
    remoteSetupTitle: 'Se connecter à un Hermes existant',
    remoteSetupDesc:
      "Entrez l'URL du gateway. Hermes Desktop détectera s'il a besoin d'un jeton ou d'une connexion par navigateur.",
    remoteUrlTitle: 'URL du gateway',
    remoteUrlDesc:
      "Utilisez l'URL de base du gateway Hermes, y compris https:// pour les connexions distantes.",
    remoteUrlPlaceholder: 'https://gateway.example.com/hermes',
    probing: "Détection de l'authentification du gateway...",
    probeError: "Impossible d'atteindre ce gateway Hermes.",
    probeErrorDetails: 'Détails',
    identityProvider: "votre fournisseur d'identité",
    authTitle: 'Authentification',
    authNeedsOauth: provider => `Connectez-vous avec ${provider} avant de tester ce gateway.`,
    authSignedIn: 'Connexion par navigateur terminée.',
    connected: 'Connecté',
    signIn: 'Se connecter',
    signInWith: provider => `Se connecter avec ${provider}`,
    enterUrlFirst: "Entrez d'abord une URL de gateway.",
    signInIncomplete: "La fenêtre de connexion s'est fermée avant la fin de l'authentification.",
    tokenTitle: 'Jeton de session',
    tokenDesc: 'Collez le jeton de session issu du fichier .env du gateway distant.',
    pasteSessionToken: 'Coller le jeton de session',
    incompleteSignInTest: 'Connectez-vous avant de tester ce gateway protégé par OAuth.',
    incompleteTokenTest: 'Entrez un jeton de session avant de tester ce gateway.',
    testConnection: 'Tester la connexion',
    testSucceeded: (baseUrl, version) => `Connecté à ${baseUrl}${version ? ` (${version})` : ''}.`,
    applyRemote: 'Appliquer et se reconnecter',
    backToSetup: 'Retour',
    failedTitle: "Échec de l'installation",
    settingUpTitle: 'Configuration de Hermes Agent',
    finishingTitle: 'Finalisation',
    failedDesc:
      "L'une des étapes d'installation a échoué. Sous Windows, cela peut arriver si une autre instance Hermes CLI ou desktop est en cours d'exécution. Arrêtez toutes les instances Hermes en cours, puis réessayez. Consultez les détails ci-dessous ou le journal du bureau pour la transcription complète.",
    activeDesc:
      "Il s'agit d'une configuration unique. Le programme d'installation de Hermes télécharge les dépendances et configure votre machine. Les lancements suivants ignoreront cette étape.",
    progress: (completed, total) => `${completed} sur ${total} étapes terminées`,
    currentStage: stage => ` -- actuellement : ${stage}`,
    fetchingManifest: "Récupération du manifeste d'installation...",
    error: 'Erreur',
    hideOutput: "Masquer la sortie de l'installateur",
    showOutput: "Afficher la sortie de l'installateur",
    lines: count => `${count} ligne${count === 1 ? '' : 's'}`,
    noOutput: 'Aucune sortie pour le moment.',
    cancelling: 'Annulation...',
    cancelInstall: "Annuler l'installation",
    transcriptSaved: 'Transcription complète enregistrée dans',
    copiedOutput: 'Copié !',
    copyOutput: 'Copier la sortie',
    reloadRetry: 'Recharger et réessayer',
    openLogs: 'Ouvrir les journaux'
  },
  onboarding: frOnboarding,
  pageDescriptions: {
    inbox: 'Les résultats envoyés par vos agents, les plus récents en premier.',
    library: 'Images, fichiers et liens que vos agents ont créés ou enregistrés, réunis au même endroit.',
    agent: 'Ce que cet agent sait faire, ce qu’il connaît et quand il travaille seul.',
    providers:
      'Les services d’IA sur lesquels s’appuie cet agent. Connectez-vous avec un compte ou ajoutez une clé.',
    toolsKeys:
      'Des clés qui permettent à vos agents d’utiliser des outils externes, comme la recherche web ou la voix.',
    mainModel: 'Le modèle avec lequel commencent les nouvelles discussions, et l’intensité de sa réflexion.',
    behavior: 'La façon dont vos agents vous parlent et ce qu’ils affichent dans une discussion.',
    projectsDiscovery:
      'Là où vos agents travaillent sur cet ordinateur, et les dossiers que Hermes examine pour trouver des projets.'
  },
  freeTier: {
    providerRowTitle: 'Nous · offre gratuite',
    providerRowPitch: 'Connectez-vous avec un compte Nous pour débloquer davantage de modèles et outils.',
    readyTitle: 'Hermes est prêt.',
    readyCaption: 'Gratuit · connecteurs inclus',
    begin: 'Commencer',
    signInInstead: 'Se connecter plutôt avec un compte Nous',
    otherProviders: 'Autres fournisseurs',
    stripTitle: "L'inférence Nous gratuite et les connecteurs sont maintenant disponibles.",
    stripBody: 'Ouvrez le sélecteur de modèle pour les essayer ou connectez-vous avec un compte Nous.',
    openModelPicker: 'Ouvrir le sélecteur de modèle',
    dismiss: 'Fermer',
    providerName: 'Nous',
    statusLabel: model => `Nous · ${model}`,
    signIn: 'Se connecter',
    signInHeading: 'Connectez-vous avec un compte Nous pour débloquer davantage de modèles et outils.',
    settingUp: "Configuration de l'inférence gratuite…",
    finishInBrowser: 'Terminez dans votre navigateur',
    doNotShare: 'Ne partagez pas ce code.',
    openPageAgain: 'Rouvrir la page',
    waiting: 'En attente de la connexion…',
    finishingHeading: 'Finalisation de la connexion…',
    finishingBody: 'Autorisation accordée dans le navigateur. Récupération des jetons de votre compte.',
    signedInAsLabel: 'Connecté en tant que',
    signedIn: 'Connecté.',
    completedBody: "Votre compte donne maintenant accès à l'inférence et aux outils.",
    reconnect: 'Reconnecter',
    openConnectors: 'Ouvrir les connecteurs',
    defaultModel: 'Modèle par défaut',
    change: 'Modifier',
    done: 'Terminé',
    notNow: 'Pas maintenant',
    tryAgain: 'Réessayer',
    didNotComplete: "La connexion n'a pas abouti",
    timedOutHeading: 'Délai de connexion dépassé',
    timedOutBody: "Le code n'a pas été utilisé à temps. Vous restez sur l'offre gratuite.",
    errorBody: "La connexion n'a pas abouti ; relancez-la.",
    busyHeading: 'Presque terminé',
    busyBody: wait =>
      `Hermes n'a pas pu terminer votre connexion car le service Nous est occupé. Réessayez dans ${wait}. Votre session reste disponible entre-temps.`,
    unreachableBody:
      "Hermes n'a pas pu joindre le service Nous pour terminer votre connexion. Vérifiez votre connexion Internet et réessayez. Votre session reste disponible.",
    alreadySignedInHeading: 'Déjà connecté.',
    alreadySignedInBody: 'Cette installation Hermes est déjà connectée à un compte Nous.',
    offer: {
      heading: 'Continuez avec Hermes',
      body: 'Vous utilisez le quota gratuit. Si vous continuez à utiliser Hermes, vous allez commencer à atteindre des limites. Connectez-vous avec un compte Nous gratuit pour obtenir un quota plus important.',
      signIn: 'Se connecter',
      notNow: 'Pas maintenant'
    },
    setupFailed: {
      gateClosed:
        'Cette version de Hermes ne peut pas démarrer sans compte Nous. Connectez-vous ou créez-en un gratuitement en une minute.',
      paused:
        "L'utilisation de Hermes sans connexion est momentanément suspendue. Hermes continuera à vérifier. La connexion est gratuite et vous permet de continuer immédiatement.",
      rateLimited: wait =>
        `Beaucoup de personnes démarrent en ce moment ; Hermes réessaiera dans ${wait}. La connexion est gratuite et évite l'attente.`,
      unreachable:
        "Hermes n'a pas pu joindre le service Nous. Vérifiez votre connexion Internet, puis appuyez sur Réessayer. Vous pouvez aussi connecter un autre fournisseur.",
      serverError:
        'Le service Nous a rencontré un problème. Réessayez dans un instant ou connectez un autre fournisseur.',
      powRequired:
        "Le serveur Nous a demandé une preuve de travail qui n'est pas encore gérée par votre Agent. Connectez-vous ou créez un compte Nous gratuit pour continuer.",
      locked:
        'Cette session ne peut pas continuer sans connexion. Connectez-vous ou créez un compte Nous gratuit pour poursuivre.',
      generic:
        "Hermes n'a pas pu configurer l'accès gratuit sans connexion. Connectez-vous gratuitement ou choisissez un autre fournisseur.",
      signInBelow: 'La connexion est gratuite. Choisissez Nous ci-dessous.',
      tryAgain: 'Réessayer',
      retrying: 'Nouvelle tentative…'
    }
  },
  modelPicker: {
    title: 'Changer de modèle',
    current: 'actuel :',
    unknown: '(inconnu)',
    search: 'Filtrer les fournisseurs et modèles...',
    noModels: 'Aucun modèle trouvé.',
    addProvider: 'Ajouter un fournisseur',
    loadFailed: 'Impossible de charger les modèles',
    loadingIntoMemory: 'Chargement en mémoire',
    downloading: 'Téléchargement',
    localDownloadsHeading: 'Local',
    noAuthenticatedProviders: 'Aucun fournisseur authentifié.',
    pro: 'Pro',
    proNeedsSubscription: 'Les modèles Pro nécessitent un abonnement payant Nous.',
    free: 'Gratuit',
    freeTier: 'Gratuit',
    priceTitle: 'Prix entrant / sortant par million de jetons',
    wasPrice: 'était',
    customModel: 'Modèle personnalisé',
    addCustomModelAction: 'Ajouter un modèle personnalisé…',
    customModelPlaceholder: 'Saisissez un ID de modèle, p. ex. openai/gpt-5',
    customModelUse: (model, provider) => `Utiliser « ${model} » comme modèle personnalisé sur ${provider}`,
    today: "Aujourd'hui",
    week: 'Semaine',
    month: 'Mois',
    topTier: 'Grands modèles (mensuel)',
    included: 'Tous les modèles ci-dessous sont inclus',
    pausedRenewal: 'en pause : renouvellement impayé',
    pausedOther: 'en pause',
    includedUsedUp: 'Usage inclus épuisé',
    limitReached: (name: string) => `Limite ${name} atteinte`,
    limitNames: {
      day: 'quotidienne',
      month: 'mensuelle',
      top_tier: 'mensuelle des grands modèles',
      week: 'hebdomadaire'
    },
    limitThenCredits: "les modèles payants utilisent maintenant vos crédits (paiement à l'usage)",
    limitThenCreditsLarge: "les grands modèles utilisent maintenant vos crédits (paiement à l'usage)",
    limitThenWait: "uniquement les modèles gratuits d'ici là",
    limitThenWaitLarge: "grands modèles en pause d'ici là",
    percentUsed: (percent: string) => `${percent} utilisé`,
    resetsIn: (duration: string) => `réinitialisation dans ${duration}`,
    usageFree: 'Gratuit',
    usageBasis: (model: string) => `1× = prix de ${model}`,
    usageMultiplierTip: (multiplier: string, model: string) =>
      `Utilise environ ${multiplier}× plus de l'usage de votre forfait par requête que ${model}.`,
    usageLessTip: (model: string) => `Utilise moins de l'usage de votre forfait par requête que ${model}.`,
    sectionRecommended: 'Recommandés',
    sectionOther: 'Autres modèles'
  },
  modelVisibility: {
    title: 'Modèles',
    search: 'Rechercher des modèles',
    noAuthenticatedProviders: 'Aucun fournisseur authentifié.',
    addProvider: 'Ajouter un fournisseur…',
    addCustomModel: 'Ajouter un modèle personnalisé',
    removeCustomModel: 'Retirer le modèle personnalisé',
    resetToDefaults: 'Rétablir les valeurs par défaut',
    resetConfirm: 'Rétablir la visibilité des modèles par défaut ?',
    resetDescription:
      'Vos choix de modèles affichés et masqués sont effacés et chaque fournisseur retrouve sa liste par défaut. Les modèles personnalisés ajoutés sont conservés et affichés.',
    resetAction: 'Rétablir'
  },
  shell: {
    windowControls: 'Contrôles de fenêtre',
    paneControls: 'Contrôles de panneau',
    appControls: "Contrôles d'application",
    modelMenu: frModelMenu,
    modelOptions: {
      noOptions: 'Aucune option pour ce modèle',
      options: 'Options',
      thinking: 'Réflexion',
      fast: 'Rapide',
      ultrafast: 'Ultrafast',
      useStandardSpeed: 'Utiliser la vitesse standard',
      effort: 'Effort',
      minimal: 'Minimal',
      low: 'Faible',
      medium: 'Moyen',
      high: 'Élevé',
      xhigh: 'Très élevé',
      max: 'Max',
      ultra: 'Ultra',
      persistent: 'Persistant',
      sendsOnRoute: (level: string) => `envoie ${level} sur cette route`,
      updateFailed: "Échec de la mise à jour de l'option du modèle",
      fastFailed: 'Échec de la mise à jour du mode rapide',
      daybreak: 'Daybreak',
      daybreakFailed: 'Échec de la mise à jour de Daybreak',
      extendedContext: (size: string) => `Contexte ${size}`
    },
    gatewayMenu: {
      connectionLabel: 'Connexion',
      inferenceLabel: 'Inférence',
      gateway: 'Gateway',
      connected: 'Connecté',
      connecting: 'Connexion',
      offline: 'Hors ligne',
      inferenceReady: 'Inférence prête',
      inferenceNotReady: 'Inférence non prête',
      checkingInference: "Vérification de l'inférence",
      disconnected: 'Déconnecté',
      reconnectGateway: 'Reconnecter le gateway',
      openSystem: 'Ouvrir le panneau système',
      connection: label => `Connexion : ${label}`,
      recentActivity: 'Activité récente',
      viewAllLogs: 'Voir tous les journaux →',
      messagingPlatforms: 'Plateformes de messagerie',
      machineStatus: (machine, status) => `État de ${machine} : ${status}`,

      address: 'Adresse',
      cloudMachine: 'Machine Hermes Cloud',
      deviceActions: device => `Détails et actions de l’appareil : ${device}`,
      expandAgentsFor: device => `Développer les agents de ${device}`,
      collapseAgentsFor: device => `Réduire les agents de ${device}`,
      openInSettings: 'Ouvrir dans les réglages',
      ordering: 'Ordre',
      troubleshootConnection: 'Résoudre les problèmes de connexion',
      viewActivity: 'Voir l’activité',
      reconnectDevice: 'Reconnecter cet appareil',
      checkAgain: 'Vérifier à nouveau',
      switchToMachine: 'Passer à cette passerelle',
      machineSettings: 'Passerelles',
      restartTitle: 'Redémarrer la passerelle ?',
      restartBody:
        'Les réponses en cours sur cette passerelle s’arrêtent. Elle revient en quelques secondes et se reconnecte seule.'
    },
    approvalMode: {
      perProfile: 'Par profil',
      perProfileDescription: 'Le mode d’approbation est défini par profil. Ouvrez un bot ou un profil pour modifier son mode.',
      title: "Mode d'approbation",
      ariaLabel: mode => `Mode d'approbation : ${mode}`,
      manual: 'Manuel',
      manualDescription: 'Demander avant les actions nécessitant une approbation',
      smart: 'Intelligent',
      smartDescription: 'Évaluer automatiquement les actions et demander quand nécessaire',
      off: 'Désactivé',
      offDescription: "Exécuter sans invites d'approbation",
      unread: 'Inconnu',
      unreadDescription: "Cet agent n'est pas connecté pour le moment : son mode d'approbation ne peut pas encore être lu.",
      managedDescription: 'Défini par votre administrateur ou par le gestionnaire de paquets qui a installé Hermes : impossible de le modifier ici.',
      notSaved: "Le nouveau mode n'a pas pu être enregistré dans les réglages de cet agent.",
      yoloDescription:
        "YOLO est activé pour cette discussion : elle s'exécute sans demande d'approbation. Tapez /yolo dans la discussion pour le désactiver. Le mode ci-dessous concerne les autres discussions de cet agent.",
      unchangedTitle: "Mode d'approbation inchangé",
      unchangedMessage: mode => `Le mode d'approbation reste ${mode} ; la modification demandée n'a pas été appliquée.`,
      updateFailed: mode => `Le mode d'approbation reste ${mode}`
    },
    statusbar: {
      unknown: 'inconnu',
      restart: 'redémarrage',
      update: 'mise à jour',
      updateInProgress: 'Mise à jour en cours',
      commitsBehind: (count, branch) => `${count} commit${count === 1 ? '' : 's'} en retard sur ${branch}`,
      desktopVersion: version => `Hermes Desktop v${version}`,
      backendVersion: version => `Backend v${version}`,
      clientLabel: version => `client v${version}`,
      connectionSsh: host => `SSH : ${host}`,
      connectionRemote: host => `Distant : ${host}`,
      connectionCloud: host => `Cloud : ${host}`,
      connectionCloudTooltip: host => `Hermes Cloud · ${host}`,
      connectionSshTooltip: host => `SSH · ${host}`,
      connectionRemoteTooltip: host => `Distant · ${host}`,
      backendLabel: version => `backend v${version}`,
      commit: sha => `commit ${sha}`,
      branch: branch => `branche ${branch}`,
      closeCommandCenter: 'Fermer le centre de commandes',
      openCommandCenter: 'Ouvrir le centre de commandes',
      showTerminal: 'Afficher le terminal',
      promptCache: frPromptCache,
      hideTerminal: 'Masquer le terminal',
      gateway: 'Gateway',
      gatewayReady: 'prêt',
      gatewayNeedsSetup: 'nécessite une configuration',
      gatewayUnavailable: 'inférence indisponible',
      gatewayChecking: 'vérification',
      gatewayConnecting: 'connexion',
      gatewayOffline: 'hors ligne',
      gatewayRestarting: 'redémarrage…',
      gatewayTitle: 'Gateway',
      customizeTitle: "Afficher dans la barre d'état",
      hideStatusbar: "Masquer la barre d'état",
      resetStatusbar: 'Réinitialiser les valeurs par défaut',
      toggleApprovalMode: 'Approbations',
      toggleBackendVersion: 'Version du backend',
      toggleCacheHitRate: 'Taux de cache',
      toggleCommandCenter: 'Centre de commandes',
      toggleContextUsage: 'Jauge de contexte',
      toggleRunningTimer: 'Minuteur de tour',
      toggleSessionTimer: 'Minuteur de session',
      toggleTerminal: 'Terminal',
      toggleTokensPerSecond: 'Tokens par seconde',
      toggleVersion: 'Version et mises à jour',
      toggleFreeTier: 'Offre gratuite',
      toggleWorkspace: 'Espace de travail',
      moreProjects: 'Autres projets',
      cacheHitRateTitle:
        'Taux de cache des prompts pour cette session — les tokens en cache coûtent moins cher, un taux élevé est donc plus économique',
      tokensPerSecondTitle: 'Tokens de sortie par seconde, moyenne calculée sur les 10 derniers appels au modèle',
      agents: 'Agents',
      closeAgents: 'Fermer les agents',
      openAgents: 'Ouvrir les agents',
      subagents: count => `${count} sous-agent${count === 1 ? '' : 's'}`,
      failed: count => `${count} en échec`,
      running: count => `${count} en cours`,
      cron: 'Cron',
      openCron: 'Ouvrir les tâches cron',
      webhooks: 'Webhooks',
      openWebhooks: 'Ouvrir les webhooks',
      starmap: 'Graphique de mémoire',
      openStarmap: 'Ouvrir le graphique de mémoire',
      turnRunning: 'En cours',
      contextUsage: 'Utilisation du contexte',
      systemResources: {
        title: 'Ressources système',
        loading: 'Ressources…',
        gpuUtilization: 'Utilisation du GPU',
        gpuMemory: 'Mémoire GPU',
        ram: 'RAM',
        unifiedNote: 'Mémoire unifiée — le GPU et le système partagent cet espace.',
        toggle: 'Ressources système'
      },
      contextUsagePanel: {
        allowance: {
          failed: when => `L’usage n’a pas pu être actualisé (prochain essai ${when})`,
          freshChat: 'Tous les chats de ce forfait le partagent. Un nouveau chat libère du contexte, pas du quota.',
          lastRead: ago => `Dernière lecture ${ago}, pas en direct.`,
          resetsIn: when => `réinitialisé dans ${when}`,
          throttled: when => `Les lectures d’usage sont limitées (prochain essai ${when})`,
          title: 'Quota du forfait',
          unavailable: 'Utilisation indisponible pour le moment',
          used: percent => `${percent} utilisé`
        },
        categories: {
          conversation: 'Conversation',
          mcp: 'MCP',
          memory: 'Mémoire',
          rules: 'Règles',
          skills: 'Skills',
          subagent_definitions: 'Définitions de sous-agents',
          system_prompt: 'Invite système',
          tool_definitions: "Définitions d'outils"
        },
        compact: {
          action: 'Compacter la conversation',
          busyHint: "Terminez ou arrêtez d'abord la réponse en cours",
          confirm: 'Compacter',
          hint: 'Résumez le contexte ancien pour libérer de la place. Continuez dans cette même conversation.',
          question: 'Compacter cette conversation en un résumé ?',
          questionNamed: title => `Compacter « ${title} » en un résumé ?`,
          working: 'Compaction…'
        },
        empty: 'Aucune donnée de contexte pour le moment',
        loading: 'Chargement du détail…',
        percentFull: percent => `${percent}% plein`,
        title: 'Utilisation du contexte',
        tokenSummary: (used, max) => `${used} / ${max} jetons`
      },
      focusedSince: 'Focalisé depuis',
      focusedSinceTitle: 'Temps depuis que cette conversation est au premier plan — pas la durée d’un tour',
      yoloOn: 'YOLO activé — approbation automatique des commandes dangereuses. Shift+clic pour basculer globalement.',
      yoloOff: 'YOLO désactivé. Shift+clic pour basculer globalement.',
      modelNone: 'aucun',
      noModel: 'aucun modèle',
      switchModel: 'Changer de modèle',
      openModelPicker: 'Ouvrir le sélecteur de modèles',
      modelPinned:
        "épinglé par vous ; les nouvelles conversations l'utilisent au lieu de la valeur par défaut des paramètres",
      modelTitle: (provider, model) => `Modèle · ${provider} : ${model}`,
      providerModelTitle: (provider, model) => `${provider} · ${model}`
    }
  },
  rightSidebar: {
    terminalDropUnquotable: (shell, paths) =>
      `Impossible de saisir ces noms en toute sécurité dans ${shell} : ${paths}`,
    aria: 'Barre latérale droite',
    panelsAria: 'Panneaux de la barre latérale droite',
    files: 'Système de fichiers',
    terminal: 'Terminal',
    noFolderSelected: 'Aucun dossier sélectionné',
    changeCwdTitle: 'Changer le répertoire de travail',
    remotePickerTitle: 'Choisir un dossier distant',
    remotePickerDescription: 'Parcourez les dossiers sur le backend connecté.',
    remotePickerSelect: 'Sélectionner le dossier',
    remotePickerNewFolder: 'Nouveau dossier',
    remotePickerFolderName: 'Nom du dossier',
    remotePickerCreateFolder: 'Créer le dossier',
    remotePickerInvalidFolderName: 'Saisissez un seul nom de dossier, sans barre oblique.',
    remotePickerCreateFolderFailed: error => `Impossible de créer le dossier (${error}).`,
    folderTip: cwd => cwd,
    openFolder: 'Ouvrir le dossier',
    refreshTree: "Actualiser l'arbre",
    collapseAll: 'Réduire tous les dossiers',
    showIgnored: 'Afficher les fichiers ignorés par Git',
    hideIgnored: 'Masquer les fichiers ignorés par Git',
    previewUnavailable: 'Aperçu indisponible',
    couldNotPreview: path => `Impossible d'apercevoir ${path}`,
    noProjectTitle: 'Aucun projet',
    noProjectBody: 'Ouvrez un projet pour parcourir ses fichiers et revoir les modifications.',
    noProjectOpen: 'Aucun projet ouvert',
    noDiffs: 'Aucune différence',
    unreadableTitle: 'Illisible',
    unreadableBody: error => `Impossible de lire ce dossier (${error}).`,
    emptyTitle: 'Vide',
    emptyBody: 'Ce dossier est vide.',
    treeErrorTitle: "Erreur de l'arbre",
    treeErrorBody: "L'arborescence des fichiers a rencontré une erreur lors du rendu de ce dossier.",
    tryAgain: 'Réessayer',
    loadingTree: "Chargement de l'arborescence des fichiers",
    loadingFiles: 'Chargement des fichiers',
    terminalHide: 'Masquer le terminal',
    terminalsAria: 'Terminaux',
    terminalNew: 'Nouveau terminal',
    terminalCloseOthers: 'Fermer les autres',
    terminalCloseAll: 'Tout fermer',
    terminalNewOn: 'Nouveau terminal sur…',
    terminalGatewayRemoved: 'Passerelle supprimée',
    terminalGatewayRemovedBody:
      'La passerelle sur laquelle ce terminal tournait a été supprimée ; il ne peut pas être rouvert. Fermez cet onglet.',
    terminalGatewayNoShellBody:
      'Cette passerelle n’offre pas d’accès shell ; ce terminal ne peut pas être rouvert. Fermez cet onglet.',
    terminalGatewayTooOldBody: 'Le Hermes de cette gateway est trop ancien pour les terminaux distants. Mettez Hermes à jour là-bas, puis ouvrez un nouveau terminal.',
    terminalGatewayUnsupportedSurfaceBody:
      'Hermes y fonctionne comme tableau de bord sans terminaux. Sur cet ordinateur, exécutez `hermes gateway migrate --backends --apply`, puis ouvrez un nouveau terminal.',
    terminalGatewayNoTerminalBody:
      'Cette adresse n’a ouvert aucun terminal, sans dire pourquoi : elle n’en propose peut-être pas, ou son Hermes est trop ancien. Vérifiez l’adresse et mettez Hermes à jour là-bas.',
    terminalGatewayUnresolvedBody: 'Desktop n’a pas pu charger ses gateways enregistrées ; ce terminal ne peut pas encore s’ouvrir. Il s’ouvrira dès leur chargement.',
    terminalPasteRefused:
      'Votre navigateur a bloqué le collage. Appuyez sur Maj+Inser, ou autorisez le collage dans les réglages du navigateur et réessayez.',
    terminalDisconnectedBody:
      'Terminal déconnecté. Appuyez sur Entrée pour démarrer un nouveau shell ; l’historique est conservé.',
    terminalExitedBody: (code: null | number, signal: null | string) =>
      `Le shell s’est arrêté (${code ? `code de sortie ${code}` : `signal ${signal}`}). Appuyez sur Entrée pour démarrer un nouveau shell ; l’historique est conservé.`,
    addToChat: 'Ajouter à la conversation'
  },
  preview: {
    tab: 'Aperçu',
    pin: "Épingler à l'espace de travail",
    unpin: "Détacher de l'espace de travail",
    closePane: "Fermer le panneau d'aperçu",
    loading: "Chargement de l'aperçu",
    unavailable: 'Aperçu indisponible',
    opening: 'Ouverture...',
    hide: 'Masquer',
    openPreview: "Ouvrir l'aperçu",
    openInBrowser: 'Ouvrir dans le navigateur',
    openInExternal: 'Ouvrir dans une application externe',
    popIn: 'Réintégrer',
    popOut: 'Détacher',
    linkHint: "⌘/Ctrl-clic pour le panneau d'aperçu",
    sourceLineTitle: 'Clic pour sélectionner · shift-clic pour étendre · glisser vers le compositeur',
    source: 'SOURCE',
    renderedPreview: 'APERÇU',
    diff: 'DIFF',
    unknownSize: 'taille inconnue',
    binaryTitle: 'Cela ressemble à un fichier binaire',
    binaryBody: label => `L'aperçu de ${label} peut afficher du texte illisible.`,
    largeTitle: 'Ce fichier est volumineux',
    largeBody: (label, size) => `${label} fait ${size}. Les fichiers volumineux peuvent mettre un instant à charger.`,
    previewAnyway: 'Aperçu quand même',
    truncated: 'Aperçu tronqué à la limite de taille.',
    notUtf8: "Ce fichier n'est pas en UTF-8 : certains caractères ne s'affichent pas, il est donc en lecture seule ici.",
    noInlineTitle: 'Aucun aperçu en ligne',
    noInlineBody: mimeType => `${mimeType || 'Ce type de fichier'} peut tout de même être joint en tant que contexte.`,
    edit: 'Modifier',
    editing: 'Modification',
    unsavedChanges: 'Modifications non enregistrées',
    saveFailed: message => `Impossible d'enregistrer : ${message}`,
    saveScopeChanged: 'Revenez à la connexion et au profil d’origine pour enregistrer ce brouillon.',
    diskChangedTitle: 'Fichier modifié sur le disque',
    diskChangedBody:
      "Ce fichier a changé depuis que vous l'avez ouvert. L'écraser avec votre version, ou abandonner vos modifications et recharger ?",
    diskChangedKeepBoth:
      'Hermes ou un autre programme a modifié ce fichier pendant que vous le modifiiez. Les changements sont à des endroits différents : vous pouvez garder les deux.',
    keepBoth: 'Garder les deux',
    overwrite: 'Écraser',
    discardReload: 'Abandonner et recharger',
    console: {
      deselect: "Désélectionner l'entrée",
      select: "Sélectionner l'entrée",
      copyFailed: 'Impossible de copier la sortie de la console',
      copyEntry: 'Copier cette entrée',
      sendEntry: 'Envoyer cette entrée à la conversation',
      messages: count => `${count} messages de console`,
      resize: "Redimensionner la console d'aperçu",
      title: "Console d'aperçu",
      selected: count => `${count} sélectionné(s)`,
      sendToChat: 'Envoyer à la conversation',
      copySelected: 'Copier la sélection dans le presse-papiers',
      copyAll: 'Tout copier dans le presse-papiers',
      copy: 'Copier',
      clear: 'Effacer',
      empty: 'Aucun message de console pour le moment.',
      promptHeader: "Console d'aperçu :",
      sentTitle: 'Envoyé à la conversation',
      sentMessage: count => `Ajout au compositeur : ${count} message${count === 1 ? '' : 's'} de console`
    },
    web: frPreviewWeb,
    reportExport: frReportExport,
    versionHistory: frVersionHistory
  },
  interfaceMode: {
    title: 'Mode d’interface',
    hint: 'Modifie ce qui est affiché, pas ce que Hermes peut faire.',
    sessionNote:
      'Défini par le mode Simple. Une modification ici dure le temps de cette session ; passez en mode Avancé pour la conserver.',
    simple: {
      label: 'Simple',
      description:
        'Pour discuter avec Hermes. Barre latérale et conversation ; pas de panneaux terminal, fichiers ou diff.'
    },
    advanced: {
      label: 'Avancé',
      description: 'Pour les développeurs. Terminal, fichiers, diffs, barre d’état et dispositions, selon vos réglages.'
    },
    actions: {
      switchToAdvanced: 'Passer au mode Avancé',
      switchToSimple: 'Passer au mode Simple',
      currentlySimple: 'Mode Simple actif',
      currentlyAdvanced: 'Mode Avancé actif'
    }
  },
  zones: {
    showTabStrip: 'Afficher les onglets',
    hideTabStrip: 'Masquer les onglets',
    showStripTab: title => `Afficher ${title}`,
    hideStripTab: title => `Masquer ${title}`,
    zoneMenuLabel: title => `Options de zone pour ${title}`,
    lastTabKeptTitle: 'Le dernier onglet reste affiché',
    resizePanes: 'Redimensionner les panneaux',
    closePane: 'Fermer le panneau et conserver les onglets',
    lastTabKeptBody:
      "Cette zone doit conserver au moins un onglet visible. Affichez d'abord un autre onglet ou repliez toute la barre latérale.",
    toggleStripTab: title => `Afficher ou masquer l'onglet ${title}`,
    minimize: 'Réduire',
    restore: 'Restaurer',
    closeRunningTitle: "Fermer l'onglet en cours ?",
    closeRunningBody:
      "Cette conversation est toujours en cours (ou en attente de votre saisie). Fermer l'onglet la masque — la session conserve sa progression et peut être rouverte depuis la barre latérale.",
    closeRunningConfirm: "Fermer l'onglet",
    reload: 'Recharger',
    closeOthers: 'Fermer les autres',
    closeToRight: 'Fermer à droite',
    closeAll: 'Tout fermer',
    newSessionTab: 'Nouvel onglet de session',
    newTab: 'Nouvel onglet',
    pluginDisabled: pluginId => `Plugin « ${pluginId} » désactivé`,
    pluginDisabledBody: 'Réactivez-le dans Paramètres → Plugins pour faire revenir le panneau.',
    missingPane: paneId => `panneau manquant : ${paneId}`,
    editTitle: 'Mises en page',
    editHint:
      'Choisissez une mise en page ou faites glisser les panneaux entre les zones. Clic droit sur une zone pour la diviser.',
    reset: 'Réinitialiser',
    templates: 'Modèles',
    custom: 'Personnalisé',
    newGridLayout: 'Nouvelle mise en page en grille',
    saveCurrentAs: "Enregistrer l'agencement actuel en tant que modèle",
    nameLayoutPlaceholder: 'Nommez cette mise en page…',
    deletePreset: name => `Supprimer ${name}`,
    zoneEditorTitle: 'Éditeur de zones',
    editorHintPre: 'clic pour diviser · ',
    editorHintPost:
      ' inverse la ligne · glisser sur les zones pour fusionner · glisser les bords partagés pour redimensionner',
    templateColumns: 'Colonnes',
    templateRows: 'Lignes',
    templateGrid: 'Grille',
    templatePriority: 'Priorité',
    zoneTag: index => `zone ${index}`,
    mergeZones: count => `Fusionner ${count} zones`,
    customZoneName: count => `Personnalisé ${count}-zones`,
    layoutNamePlaceholder: fallback => `Nom de la mise en page (${fallback})`,
    saveApply: 'Enregistrer et appliquer',
    notExpressible: "cet agencement s'entrelace (roue) — pas encore exprimable comme des divisions imbriquées",
    zoneCount: count => `${count} zones`,
    tabCount: count => `${count} onglet${count === 1 ? '' : 's'}`,
    tabActions: title => `Actions pour ${title}`
  },
  contextMenu: {
    link: {
      openInApp: 'Ouvrir dans le navigateur intégré',
      openExternal: 'Ouvrir dans le navigateur externe',
      copyUrl: "Copier l'URL",
      copyResolvedUrl: "Copier l'URL résolue"
    },
    image: {
      copyImage: "Copier l'image",
      copyImageAddress: "Copier l'adresse de l'image",
      saveImageAs: "Enregistrer l'image sous…"
    },
    edit: {
      cut: 'Couper',
      paste: 'Coller',
      selectAll: 'Tout sélectionner',
      addToDictionary: 'Ajouter au dictionnaire'
    },
    page: {
      copyPageUrl: "Copier l'URL de la page",
      print: 'Imprimer en PDF…',
      saveAs: 'Enregistrer la page sous…',
      inspectElement: "Inspecter l'élément"
    }
  },
  assistant: {
    thread: {
      loadingSession: 'Chargement de la session',
      showEarlier: 'Afficher les messages précédents',
      showNewer: 'Afficher les messages plus récents',
      loadingResponse: 'Hermes charge une réponse',
      loadingLocalModel: model => `Chargement de ${model} en mémoire`,
      processingPrompt: "Traitement de l'invite",
      waitingForModel: model => `En attente de ${model}`,
      waitingForResponse: 'En attente de réponse',
      waitingForNetwork: host =>
        `En attente du réseau : ${host} est injoignable. Hermes reprendra tout seul dès son retour. Appuyez sur Arrêter pour mettre fin.`,
      waitingSlowModel: model => `En attente de ${model} · plus long que d’habitude`,
      waitingSlowResponse: 'Plus long que d’habitude',
      stillThinking: 'Toujours en réflexion',
      reviewingToolOutput: 'Analyse de la sortie de l’outil',
      continuingWithModel: model => `Reprise avec ${model}`,
      finishingUp: 'Finalisation',
      resumeWhenBackgroundDone: count =>
        count === 1
          ? 'Reprendra une fois la tâche en arrière-plan terminée'
          : `Reprendra une fois que ${count} tâches en arrière-plan seront terminées`,
      thinking: 'Réflexion en cours',
      thought: 'A réfléchi',
      thoughtBriefly: 'A réfléchi brièvement',
      thoughtFor: duration => `A réfléchi pendant ${duration}`,
      worked: 'A travaillé',
      workedFor: duration => `A travaillé pendant ${duration}`,
      turnDuration: duration => `Ce tour a duré ${duration}`,
      reviewGroup: count => `${count} révisions d’auto-amélioration`,
      today: time => `Aujourd'hui, ${time}`,
      yesterday: time => `Hier, ${time}`,
      copy: 'Copier',
      refresh: 'Actualiser',
      moreActions: "Plus d'actions",
      branchNewChat: 'Créer une branche dans une nouvelle conversation',
      react: 'Réagir',
      reply: 'Répondre',
      replyingTo: author => `En réponse à ${author}`,
      replyTargetUser: 'Vous',
      replyTargetAgent: 'Hermes',
      cancelReply: 'Annuler la réponse',
      dismissError: "Ignorer l'erreur",
      responseContinuing: 'Reprise en cours…',
      responseStopped: 'Réponse interrompue',
      ...frErrorCard,
      errorCodes: {
        ...frErrorCodes,
        auth: {
          title: provider => `${provider} a refusé votre clé API`,
          body: () =>
            'La clé enregistrée est invalide ou a été révoquée. Mettez-la à jour, puis renvoyez votre message.'
        },
        auth_permanent: {
          title: provider => `${provider} a refusé votre clé API`,
          body: () =>
            'La clé enregistrée est invalide ou a été révoquée. Mettez-la à jour, puis renvoyez votre message.'
        },
        billing: {
          title: provider => `Crédits ${provider} épuisés`,
          body: provider => `Ajoutez des crédits pour continuer à utiliser les modèles payants sur ${provider}.`
        },
        rate_limit: {
          title: provider => `${provider} est très sollicité`,
          body: provider =>
            `Vous avez atteint la limite de requêtes de ${provider}. Patientez un instant, puis réessayez.`
        },
        upstream_rate_limit: {
          title: (_provider, model) => `${model || 'Ce modèle'} est très sollicité`,
          body: (provider, model) =>
            `${model || 'Ce modèle'} est limité en amont de ${provider}, et non sur votre compte. Réessayez dans un instant.`
        },
        overloaded: {
          title: provider => `${provider} est très sollicité`,
          body: provider => `${provider} est surchargé et n'a pas pu traiter cette demande. Réessayez dans un instant.`
        },
        server_error: {
          title: provider => `${provider} rencontre des problèmes`,
          body: provider => `${provider} a renvoyé une erreur serveur. Réessayez dans un instant.`
        },
        timeout: {
          title: provider => `Impossible de joindre ${provider}`,
          body: provider => `Hermes n'a pas pu joindre ${provider}. Vérifiez votre connexion, puis réessayez.`
        },
        no_reply: {
          title: "La réponse n'est pas arrivée",
          body: "Hermes a terminé ce tour, mais aucune réponse n'est parvenue à cette fenêtre. Réessayez pour la renvoyer."
        },
        stream_drop: {
          title: 'La réponse a été interrompue',
          body: 'La connexion a été coupée avant la fin de la réponse. Réessayez pour la renvoyer.'
        },
        upstream_blocked: {
          title: provider => `${provider} a bloqué cette demande`,
          body: provider =>
            `Un pare-feu placé devant ${provider} l'a refusée avant qu'elle n'atteigne le modèle. Changez de fournisseur ou définissez un User-Agent personnalisé pour celui-ci.`
        },
        ssl_cert_verification: {
          title: provider => `Connexion à ${provider} non vérifiable`,
          body: provider =>
            `Un proxy ou un magasin de certificats obsolète a bloqué la connexion sécurisée à ${provider}. Le guide de configuration explique comment corriger le problème.`
        },
        context_overflow: {
          title: 'Cette conversation est trop longue',
          body: (_provider, model) =>
            `La conversation ne tient plus dans la fenêtre de contexte ${model ? `de ${model}` : 'du modèle'}. Compressez-la pour continuer.`
        },
        payload_too_large: {
          title: 'Ce message est trop volumineux',
          body: provider =>
            `La demande, pièces jointes comprises, dépasse la taille maximale acceptée par ${provider}. Compressez la conversation ou retirez des pièces jointes.`
        },
        model_not_found: {
          title: (_provider, model) => `${model || 'Ce modèle'} n'est pas disponible`,
          body: (provider, model) =>
            `${provider} ne propose pas ${model || 'ce modèle'} pour votre compte. Choisissez un autre modèle.`
        },
        provider_policy_blocked: {
          title: (provider, model) => `${provider} bloque ${model || 'ce modèle'}`,
          body: provider =>
            `Vos paramètres de confidentialité ${provider} excluent tous les points de terminaison de ce modèle. Modifiez-les sur ${provider} ou choisissez un autre modèle.`
        },
        content_policy_blocked: {
          title: provider => `${provider} a refusé ce message`,
          body: provider => `Le filtre de sécurité de ${provider} l'a refusé. Modifiez le message, puis renvoyez-le.`
        },
        format_error: {
          title: provider => `${provider} a rejeté cette demande`,
          body: provider =>
            `${provider} n'a pas pu accepter la structure de cette conversation. Changez de fournisseur, ou démarrez une nouvelle conversation si le problème persiste.`
        },
        truncated: {
          title: 'La réponse a été écourtée',
          body: (_provider, model) =>
            `${model || 'Le modèle'} s'est arrêté avant d'avoir fini sa réponse. Continuez pour reprendre là où il s'est arrêté.`
        },
        invalid_response: {
          title: 'Impossible de lire la réponse',
          body: provider => `${provider} a renvoyé une réponse vide ou corrompue. Réessayez dans un instant.`
        },
        empty_response: {
          title: "Impossible d'obtenir une réponse",
          body: provider => `${provider} n'a rien renvoyé pour ce message. Réessayez dans un instant.`
        },
        loop_error: {
          title: "Cette étape n'a pas abouti",
          body: 'Un problème est survenu lors du traitement de la réponse. Réessayez ; si cela se reproduit, envoyez les diagnostics depuis les détails.'
        },
        agent_init_failed: {
          title: 'Impossible de démarrer cette conversation',
          body: provider =>
            `Hermes n'a pas pu se connecter à ${provider} pour cette conversation. Réessayez ; si l'échec persiste, vérifiez le fournisseur dans Paramètres.`
        },
        SESSION_NOT_OWNED: {
          title: 'Conversation ouverte ailleurs',
          body: "Cette conversation est ouverte dans une autre fenêtre Hermes ou un terminal. Démarrez-en une nouvelle ici, ou fermez-la d'abord là-bas."
        },
        disk_full: {
          title: 'Votre disque est plein',
          body: "Hermes n'a pas pu enregistrer cette conversation. Libérez de l'espace, puis réessayez."
        },
        free_tier_disabled: {
          title: 'Connectez-vous pour continuer',
          body: 'Connectez-vous avec un compte Nous gratuit pour continuer.'
        },
        free_tier_rate_limited: {
          title: 'Quota gratuit épuisé',
          body: 'Connectez-vous ou inscrivez-vous sur Nous Portal pour continuer, ou connectez un autre fournisseur.'
        },
        free_tier_at_capacity: {
          title: 'Offre gratuite très sollicitée',
          body: 'Connectez-vous gratuitement pour éviter la file, ou réessayez un peu plus tard.'
        },
        free_tier_model_not_free: {
          title: 'Ce modèle nécessite une connexion',
          body: 'Hermes utilise le modèle gratuit pour le moment. Connectez-vous avec un compte Nous gratuit pour accéder à plus de modèles.'
        },
        free_tier_route: {
          title: 'Modèle gratuit injoignable',
          body: 'Connectez-vous avec un compte Nous gratuit ou vérifiez le paramètre NOUS_INFERENCE_BASE_URL.'
        },
        free_tier_outage: {
          title: 'Modèle gratuit en difficulté',
          body: 'Renvoyez votre message dans une minute.'
        },
        free_tier_refused: {
          title: 'Connectez-vous pour continuer',
          body: 'La connexion avec un compte Nous est gratuite.'
        },
        usage_window: {
          title: 'Usage inclus épuisé',
          body: 'L’usage inclus de votre forfait est épuisé jusqu’à la réinitialisation. Ajoutez des crédits dans /billing topup pour continuer.'
        }
      },
      errorAuthKinds: {
        api_key: {
          title: provider => `${provider} a refusé votre clé API`,
          body: () =>
            'La clé enregistrée est invalide ou a été révoquée. Mettez-la à jour, puis renvoyez votre message.'
        },
        oauth: {
          title: provider => `Reconnectez-vous à ${provider}`
        }
      },
      errorDetails: "Voir les détails de l'erreur",
      errorHideDetails: "Masquer les détails de l'erreur",
      errorDetailsCopy: 'Copier les détails',
      errorCopyRaw: "Copier l'erreur",
      errorContinue: 'Continuer',
      errorOpenProviderSettings: provider => `Ouvrir les réglages de ${provider}`,
      errorOpenSetupGuide: 'Ouvrir le guide de configuration',
      errorSetupGuideLink: 'Guide de configuration',
      errorOpenModelSettings: 'Ouvrir les réglages du modèle',
      errorStartNewChatLink: 'Démarrer une nouvelle conversation',
      errorChooseModelLink: 'Choisir un autre modèle',
      errorRetryAtResetShort: time => `Réessayer à ${time}`,
      errorRateLimitResetBody: (provider, time) =>
        `Vous avez atteint la limite de requêtes de ${provider}. Elle se réinitialise à ${time}.`,
      errorRateLimitQuotaTitle: provider => `Limite d'utilisation de ${provider} atteinte`,
      errorRateLimitQuotaResetBody: provider =>
        `Votre limite d'utilisation de ${provider} a été réinitialisée. Réessayez pour l'envoyer à nouveau.`,
      errorResolvedNote: title => `${title} · Résolu, une réponse suivante est arrivée.`,
      errorGenericProvider: "Le service d'IA",
      errorToastTitle: "Hermes n'a pas pu terminer la réponse",
      errorRetry: 'Réessayer',
      errorSwitchToModel: (model, note) => (note ? `Passer à ${model} (${note})` : `Passer à ${model}`),
      errorSwitchModelFailed: 'Impossible de changer de modèle',
      errorUseCredits: 'Activer Continuer avec les crédits',
      errorUseCreditsFailed: 'Impossible d’activer Continuer avec les crédits',
      errorAddCredits: 'Ajouter des crédits',
      errorOpenBillingSettings: 'Ouvrir les réglages de facturation',
      errorRetryScheduled: (time: string, wait: string) => `Nouvel essai à ${time} — dans ${wait}`,
      errorRetryScheduledCancel: 'Annuler',
      errorStartNewSession: 'Démarrer une nouvelle session',
      errorSwitchProvider: 'Changer de fournisseur',
      errorProviderMissing: {
        title: 'Aucun fournisseur d’IA n’est encore connecté',
        body: 'Connectez-en un, puis renvoyez votre message.',
        action: 'Connecter un fournisseur'
      },
      errorConnectProvider: 'Utiliser un autre fournisseur',
      errorChooseModel: 'Choisir un modèle',
      errorCompressConversation: 'Compresser la conversation',
      errorCompressFailed: 'Impossible de compresser la conversation',
      errorOpenHermesFolder: 'Ouvrir le dossier Hermes',
      errorOpenHermesFolderFailed: "Impossible d'ouvrir le dossier Hermes",
      errorUpdateApiKey: 'Mettre à jour la clé API',
      errorSignInAgain: provider => `Se reconnecter à ${provider}`,
      errorSignInFreeTier: 'Se connecter ou s’inscrire sur Nous Portal',
      errorOauthExpired: provider =>
        `Votre connexion à ${provider} a expiré ou a été révoquée. Reconnectez-vous pour continuer la conversation.`,
      errorOpenLogs: 'Ouvrir les journaux',
      errorOpenLogsFailed: "Impossible d'ouvrir le dossier des journaux",
      errorOpenDesktopLogs: 'Ouvrir les journaux du Desktop',
      errorSendDiagnostics: 'Envoyer les diagnostics',
      filesChanged: count => (count === 1 ? '1 fichier modifié' : `${count} fichiers modifiés`),
      reviewChanges: 'Examiner',
      readAloudFailed: 'Échec de la lecture à voix haute',
      saidAloud: 'Dit à voix haute',
      youSaid: 'Vous avez dit :',
      preparingAudio: "Préparation de l'audio…",
      stopReading: 'Arrêter la lecture',
      readAloud: 'Lire à voix haute',
      copyFullResponse: 'Copier la réponse complète',
      readAloudFullResponseHint: 'Maj+clic : lire la réponse complète',
      contentRefusedNotice: 'Ce message a été refusé par le filtre de sécurité du modèle — essayez une autre requête.',
      failedTurnRetry: {
        before: "Votre requête n'a pas été traitée. ",
        action: 'Renvoyez-la',
        after: " si vous voulez toujours que je l'exécute."
      },
      editMessage: 'Modifier le message',
      expandMessage: 'Développer le message',
      pinPrompts: 'Épingler les messages',
      unpinPrompts: 'Désépingler les messages',
      scrollToBottom: 'Défiler vers le bas',
      stop: 'Arrêter',
      restorePrevious: 'Restaurer le point de contrôle précédent',
      restoreCheckpoint: 'Restaurer le point de contrôle',
      restoreFromHere: 'Restaurer le point de contrôle — relancer à partir de cette invite',
      restoreTitle: 'Restaurer ce point de contrôle ?',
      restoreBody:
        "Tout ce qui suit cette invite est retiré de la conversation, puis l'invite est relancée à partir d'ici.",
      restoreConfirm: 'Restaurer et relancer',
      restoreNext: 'Restaurer le point de contrôle suivant',
      goForward: 'Avancer',
      sendEdited: 'Envoyer le message modifié',
      attachingFile: 'Ajout en cours…'
    },
    approval: frApproval,
    clarify: frClarify,
    themePicker: frThemePicker,
    catalogInstall: {
      preparing: 'Préparation de l’installation…',
      install: 'Installer',
      advanced: 'Avancé',
      skip: 'Ignorer',
      installing: 'Installation…',
      installed: 'Installé',
      notInstalled: 'Non installé',
      failed: 'Échec',
      showNames: 'afficher les noms',
      hideNames: 'masquer les noms',
      skill: (name: string) => `skill ${name}`,
      kind: {
        plugin: 'plugin',
        skill: 'skill'
      },
      tier: { official: 'officiel', verified: 'vérifié', community: 'communauté' },
      targetProfile: (profile: string) => `S’installe dans votre profil ${profile}`,
      sendFailed: 'Impossible d’envoyer votre réponse. Réessayez.',
      commitLabel: 'Commit',
      subdirLabel: 'Dossier',
      securityHeading: 'Sécurité',
      scan: {
        passed: 'Analyse réussie',
        warnings: 'L’analyse a relevé des avertissements',
        failed: 'Échec de l’analyse'
      },
      requirementsLabel: 'Nécessite',
      credentialsHeading: 'Identifiants'
    },
    mcpSetup: {
      signInGatewayOld: 'Hermes sur l’autre machine est trop ancien pour terminer cette connexion depuis ici. Mettez-le à jour, puis réessayez.',
      signInNoAddress: 'La machine qui exécute Hermes n’a pas d’adresse web publique : la page de connexion ne peut pas revenir vers ce navigateur. Définissez-y webapp.public_url, ou connectez-vous depuis Hermes Desktop.',
      signInDeclined: 'La connexion a été refusée dans le navigateur.',
      signInTimedOut: 'La connexion n’a pas été terminée à temps.',
      installTitle: 'Ajouter des serveurs MCP',
      enableTitle: 'Activer des serveurs MCP',
      authorizeTitle: 'Autoriser des serveurs MCP',
      installAction: 'Installer',
      enableAction: 'Activer',
      authorizeAction: 'Autoriser',
      installed: server => `${server} installé`,
      enabled: server => `${server} activé`,
      authorized: server => `${server} autorisé`,
      failed: server => `Échec de la configuration de ${server}`,
      toolCount: count => (count === 1 ? '1 outil' : `${count} outils`),
      launchCommand: target => `Exécute : ${target}`,
      launchRemote: target => `Se connecte à : ${target}`,
      updateTitle: 'Mettre à jour des serveurs MCP',
      updated: server => `${server} mis à jour`,
      disableTitle: 'Désactiver des serveurs MCP',
      removeTitle: 'Supprimer des serveurs MCP',
      updateAction: 'Mettre à jour',
      disableAction: 'Désactiver',
      removeAction: 'Supprimer',
      disabled: server => `${server} désactivé`,
      removed: server => `${server} supprimé`,
      launchPrevious: target => `Précédent : ${target}`,
      launchEnv: keys => `Environnement : ${keys}`,
      launchCwd: dir => `Dossier de travail : ${dir}`,
      envRequired: "Renseignez d'abord les identifiants requis",
      sendFailed: "Impossible d'envoyer la réponse de configuration MCP",
      reloadFailed:
        'Serveur enregistré, mais le rechargement des outils MCP a échoué — ils seront chargés à la prochaine session',
      gatewayDisconnected: "La Gateway Hermes n'est pas connectée"
    },
    tool: {
      copyCode: 'Copier le code',
      renderingImage: "Rendu de l'image en cours",
      copyOutput: 'Copier la sortie',
      copyCommand: 'Copier la commande',
      copyContent: 'Copier le contenu',
      copyUrl: "Copier l'URL",
      copyResults: 'Copier les résultats',
      copyQuery: 'Copier la requête',
      copyFile: 'Copier le fichier',
      copyPath: 'Copier le chemin',
      failedCalls: count => `${count} appel${count === 1 ? '' : 's'} d'outil en échec`,
      notRecordedCalls: (count: number) => `${count} autre${count === 1 ? '' : 's'} appel${count === 1 ? '' : 's'} d'outil non enregistré${count === 1 ? '' : 's'}`,
      drafting: {
        browser: 'Préparation de l’action du navigateur…',
        command: 'Rédaction de la commande…',
        delegate: 'Préparation de la tâche…',
        edit: 'Préparation de la modification…',
        lookup: 'Préparation de la consultation des fichiers…',
        other: 'Préparation de l’appel d’outil…',
        page: 'Préparation de l’ouverture de la page…',
        search: 'Préparation de la recherche…'
      },
      skillActivity: {
        loading: 'Chargement du skill',
        loaded: 'Skill chargé',
        loadFailed: 'Échec du chargement du skill',
        readingResource: 'Lecture de la ressource du skill',
        readResource: 'Ressource du skill lue',
        resourceFailed: 'Échec de la lecture de la ressource du skill',
        listing: 'Liste des skills',
        listed: 'Skills listés',
        listFailed: 'Échec de la liste des skills',
        unavailable: 'Résultat du skill indisponible'
      },
      outputAlt: "Sortie de l'outil",
      rawResponse: 'Réponse brute',
      copyActivity: "Copier l'activité",
      recoveredOne: 'Récupéré après 1 étape échouée',
      recoveredMany: count => `Récupéré après ${count} étapes échouées`,
      failedOne: '1 étape a échoué',
      failedMany: count => `${count} étapes ont échoué`,
      statusRunning: 'En cours',
      delegateDone: (done, total) => `${done} sur ${total} terminées`,
      delegateRunning: count => `${count} en cours`,
      delegateWaiting: count => `${count} en attente`,
      delegateCancelled: count => `${count} annulés`,
      statusError: 'Erreur',
      statusRecovered: 'Récupéré',
      statusDone: 'Terminé',
      resultUnavailable: 'Résultat indisponible',
      resultInterrupted: 'Interrompu',
      connectorOutcome: {
        unknown: 'Résultat inconnu',
        unknownDetail: 'Aucune réponse n’est revenue : l’action a peut-être déjà eu lieu dans l’app. Si elle y modifie quelque chose, vérifiez avant de réessayer.'
      },
      memoryWriteNoted: 'Écriture en mémoire enregistrée',
      previewSummary: size => `Aperçu (${size} au total)`,
      previewSummaryUnknown: 'Aperçu affiché',
      showAllOutput: 'Tout afficher',
      loadingFullOutput: 'Chargement…',
      loadFullOutputFailed: 'Impossible de charger la sortie complète',
      retryLoadFullOutput: 'Réessayer',
      inputLabel: 'Entrée',
      outputLabel: 'Sortie',
      noOutput: 'Aucune sortie.',
      copyInput: 'Copier l’entrée',
      inputTruncated: (shown, total) =>
        `… (${shown} sur ${total} caractères affichés — utilisez Copier l’entrée pour la valeur complète)`,
      usingIntegration: service => `Utilisation de ${service}`,
      usedIntegration: service => `${service} utilisé`,
      usedIntegrationsTwo: (first, second) => `${first} et ${second} utilisés`,
      usedIntegrationsMore: (first, second, extra) => `${first}, ${second} et ${extra} de plus utilisés`,
      nativeTitles: {
        delegate_task: { done: 'Tâche déléguée', pending: 'Délégation d’une tâche' },
        desktop_project: { done: 'Espace de travail mis à jour', pending: 'Mise à jour de l’espace de travail' },
        kanban_attach: { done: 'Fichier joint à une tâche', pending: 'Ajout d’un fichier à une tâche' },
        kanban_attach_url: { done: 'Lien joint à une tâche', pending: 'Ajout d’un lien à une tâche' },
        kanban_attachments: { done: 'Pièces jointes vérifiées', pending: 'Vérification des pièces jointes' },
        kanban_block: { done: 'Tâche bloquée', pending: 'Blocage d’une tâche' },
        kanban_comment: { done: 'Tâche commentée', pending: 'Commentaire sur une tâche' },
        kanban_complete: { done: 'Tâche terminée', pending: 'Finalisation d’une tâche' },
        kanban_create: { done: 'Tâche créée', pending: 'Création d’une tâche' },
        kanban_heartbeat: { done: 'Avancement mis à jour', pending: 'Mise à jour de l’avancement' },
        kanban_link: { done: 'Tâches liées', pending: 'Liaison de tâches' },
        kanban_list: { done: 'Tâches vérifiées', pending: 'Vérification des tâches' },
        kanban_request_changes: { done: 'Modifications demandées', pending: 'Demande de modifications' },
        kanban_request_review: { done: 'Revue demandée', pending: 'Demande de revue' },
        kanban_schedule: { done: 'Tâche planifiée', pending: 'Planification d’une tâche' },
        kanban_show: { done: 'Tâche ouverte', pending: 'Ouverture d’une tâche' },
        kanban_unblock: { done: 'Tâche débloquée', pending: 'Déblocage d’une tâche' },
        manage_connections: { done: 'Connexions vérifiées', pending: 'Vérification des connexions' },
        session_search: { done: 'Anciennes discussions parcourues', pending: 'Recherche dans les discussions' },
        skill_manage: { done: 'Compétence mise à jour', pending: 'Mise à jour d’une compétence' },
        skill_view: { done: 'Compétence chargée', pending: 'Chargement d’une compétence' },
        skills_list: { done: 'Compétences vérifiées', pending: 'Vérification des compétences' },
        text_to_speech: { done: 'Audio vocal généré', pending: 'Génération de l’audio vocal' }
      },
      actions: {
        read: 'Lu',
        reading: 'Lecture en cours',
        opened: 'Ouvert',
        opening: 'Ouverture en cours',
        failedToOpen: "Échec de l'ouverture",
        searched: 'Recherche effectuée',
        searching: 'Recherche en cours',
        ran: 'Exécuté',
        running: 'Exécution en cours',
        ranCode: 'Code exécuté',
        runningCode: 'Script en cours',
        blocked: 'Bloqué'
      },
      prefixes: {
        browser: 'Navigateur',
        web: 'Web'
      },
      titleTemplates: {
        actionCommand: (action, command) => `${action} ${command}`,
        actionQuoted: (action, value) => `${action} “${value}”`,
        actionTarget: (action, target) => `${action} ${target}`,
        prefixedDone: (prefix, action) => `${prefix} ${action}`,
        runningPrefixedTool: (prefix, action) => `${prefix.toLowerCase()} ${action.toLowerCase()} en cours`,
        runningTool: action => `${action.toLowerCase()} en cours`
      },
      cronRow: {
        savedNotScheduled: 'Enregistrement effectué, mais planification impossible',
        running: 'Planification d’une tâche',
        leftOut: name => `« ${name} » écartée`,
        leftOutUnnamed: 'Tâche écartée',
        proposed: name => `« ${name} » proposée`,
        proposedUnnamed: 'Tâche proposée',
        done: {
          create: name => `« ${name} » planifiée`,
          update: name => `« ${name} » modifiée`,
          remove: name => `« ${name} » supprimée`,
          pause: name => `« ${name} » en pause`,
          resume: name => `« ${name} » reprise`
        },
        unnamed: {
          create: 'Tâche planifiée',
          update: 'Tâche modifiée',
          remove: 'Tâche supprimée',
          pause: 'Tâche mise en pause',
          resume: 'Tâche reprise'
        }
      },
      titles: {
        browser_click: {
          done: 'Élément de la page cliqué',
          pending: "Clic sur l'élément de la page en cours",
          pendingAction: 'Clic en cours'
        },
        browser_fill: {
          done: 'Champ de formulaire rempli',
          pending: 'Remplissage du champ de formulaire en cours',
          pendingAction: 'Remplissage en cours'
        },
        browser_navigate: {
          done: 'Page ouverte',
          pending: 'Ouverture de la page en cours',
          pendingAction: 'Ouverture en cours'
        },
        browser_snapshot: {
          done: 'Instantané de la page capturé',
          pending: "Capture de l'instantané de la page en cours",
          pendingAction: 'Capture en cours'
        },
        browser_take_screenshot: {
          done: "Capture d'écran effectuée",
          pending: "Capture d'écran en cours",
          pendingAction: 'Capture en cours'
        },
        browser_type: {
          done: 'Saisie effectuée sur la page',
          pending: 'Saisie sur la page en cours',
          pendingAction: 'Saisie en cours'
        },
        clarify: {
          done: 'Question posée',
          pending: 'Question en cours',
          pendingAction: 'Question'
        },
        cronjob: {
          done: 'Tâche cron',
          pending: 'Planification de la tâche cron en cours',
          pendingAction: 'Planification en cours'
        },
        edit_file: {
          done: 'Fichier modifié',
          pending: 'Modification du fichier en cours',
          pendingAction: 'Modification en cours'
        },
        execute_code: {
          done: 'Code exécuté',
          pending: 'Script en cours',
          pendingAction: 'Script en cours'
        },
        image_generate: {
          done: 'Image générée',
          failed: "Impossible de générer l'image",
          pending: "Génération de l'image en cours",
          pendingAction: 'Génération en cours'
        },
        list_files: {
          done: 'Fichiers listés',
          pending: 'Liste des fichiers en cours',
          pendingAction: 'Liste en cours'
        },
        memory: {
          done: 'Enregistré dans la mémoire',
          pending: 'Enregistrement dans la mémoire en cours',
          pendingAction: 'Enregistrement en cours'
        },
        patch: {
          done: 'Fichier corrigé',
          pending: 'Correction du fichier en cours',
          pendingAction: 'Correction en cours'
        },
        read_file: {
          done: 'Fichier lu',
          pending: 'Lecture du fichier en cours',
          pendingAction: 'Lecture en cours'
        },
        search_files: {
          done: 'Fichiers recherchés',
          pending: 'Recherche dans les fichiers en cours',
          pendingAction: 'Recherche en cours'
        },
        session_search_recall: {
          done: 'Historique de session recherché',
          pending: "Recherche dans l'historique de session en cours",
          pendingAction: 'Recherche en cours'
        },
        terminal: {
          done: 'Commande exécutée',
          pending: 'Exécution de la commande en cours',
          pendingAction: 'Exécution en cours'
        },
        todo: {
          done: 'Tâches mises à jour',
          pending: 'Mise à jour des tâches en cours',
          pendingAction: 'Mise à jour en cours'
        },
        vision_analyze: {
          done: 'Image analysée',
          pending: "Analyse de l'image en cours",
          pendingAction: 'Analyse en cours'
        },
        web_extract: {
          done: 'Page web lue',
          pending: 'Lecture de la page web en cours',
          pendingAction: 'Lecture en cours'
        },
        web_search: {
          done: 'Recherche web effectuée',
          pending: 'Recherche web en cours',
          pendingAction: 'Recherche en cours'
        },
        write_file: {
          done: 'Fichier modifié',
          pending: 'Modification du fichier en cours',
          pendingAction: 'Modification en cours'
        }
      }
    }
  },
  prompts: {
    gatewayDisconnected: "La Gateway Hermes n'est pas connectée",
    reconnect: 'Se reconnecter',
    sudoSendFailed: "Impossible d'envoyer le mot de passe sudo",
    sudoRequestClosed: "La commande n'attend plus le mot de passe. Relancez-la.",
    secretSendFailed: "Impossible d'envoyer le secret",
    sudoTitle: 'Mot de passe administrateur',
    sudoDesc:
      'Vérifiez la commande avant de saisir votre mot de passe sudo. Hermes le garde en mémoire et le transmet à sudo, pas au modèle, pour cette commande et toute commande sudo ultérieure de cette session. La sortie de la commande est toujours transmise au modèle.',
    sudoCommandUnavailable:
      "Cet agent n'a pas fourni la commande. Annulez si vous ne pouvez pas la vérifier dans la conversation.",
    sudoInstallDesc:
      'Hermes a besoin de votre mot de passe sudo pour installer les paquets de Bot Screen (TigerVNC + Xfce) sur l’hôte du gateway. Il n’est envoyé qu’à cet hôte.',
    sudoPlaceholder: 'mot de passe sudo',
    secretTitle: 'Secret requis',
    secretDesc: "Hermes a besoin d'un identifiant pour continuer.",
    secretPlaceholder: 'valeur du secret',
    vaultUnlockSendFailed: "Impossible d'envoyer le mot de passe principal",
    vaultUnlockTitle: name => `Déverrouiller ${name}`,
    vaultUnlockDesc: name =>
      `L'agent souhaite se connecter à un site avec un identifiant enregistré dans ${name}. Saisissez votre mot de passe principal pour le déverrouiller pendant cette session : il est envoyé directement à ${name} sur cet ordinateur, sans être enregistré ni montré à l'agent.`,
    vaultUnlockPlaceholder: 'Mot de passe principal',
    vaultUnlockKeepLocked: 'Laisser verrouillé',
    vaultUnlockConfirm: 'Déverrouiller',
    vaultSaveSendFailed: "Impossible d'enregistrer l'identifiant",
    vaultSaveTitle: site => `Enregistrer votre identifiant ${site} ?`,
    vaultSaveDesc: origin =>
      `Hermes a atteint une page de connexion sur ${origin} et ne possède aucun identifiant pour celle-ci. Saisissez-le une fois ici : il sera chiffré sur cet ordinateur et rempli dans la page sans que le modèle voie le mot de passe.`,
    vaultSaveIdentifierLabel: "Adresse e-mail ou nom d'utilisateur",
    vaultSaveIdentifierPlaceholder: 'vous@exemple.fr',
    vaultSavePasswordPlaceholder: 'Mot de passe',
    vaultSaveFootnote: 'Gérez les identifiants enregistrés dans Paramètres → Mots de passe et identifiants.',
    vaultSaveDecline: 'Ne pas enregistrer',
    vaultSaveConfirm: 'Enregistrer et se connecter',
    vaultCodeSendFailed: "Impossible d'envoyer le code",
    vaultCodeTitle: site => `Code de vérification pour ${site}`,
    vaultCodeDesc: site =>
      `${site} demande un code à usage unique reçu par SMS, e-mail ou application d'authentification. Saisissez-le ici : Hermes le remplira dans la page sans que le modèle le voie.`,
    vaultCodeLabel: 'Code',
    vaultCodeFootnote:
      "Astuce : enregistrez la clé d'authentification avec cet identifiant dans Paramètres → Mots de passe et identifiants ; Hermes saisira alors les codes pour vous.",
    vaultCodeSkip: 'Ignorer',
    vaultCodeConfirm: 'Saisir le code'
  },
  desktop: {
    audioReadFailed: "Impossible de lire l'audio enregistré",
    sessionOpenFailed: 'Impossible d’ouvrir cette session',
    sessionUnavailable: 'Session indisponible',
    sessionOwnerConflictTitle: "Impossible d'ouvrir cette discussion",
    sessionOwnerConflictBody:
      "Une autre discussion avec le même identifiant est déjà ouverte. Fermez-la d'abord ou ouvrez cette discussion dans une nouvelle fenêtre.",
    createSessionFailed: 'Impossible de créer une nouvelle session',
    promptFailed: "Échec de l'invite",
    providerCredentialRequired: "Ajoutez un identifiant de fournisseur avant d'envoyer votre premier message.",
    emptySlashCommand: 'commande slash vide',
    slashCommandIgnoredTitle: 'Pièces jointes non envoyées',
    slashCommandIgnoredBody: 'Cette commande n’a pas envoyé vos pièces jointes. Elles restent dans le brouillon.',
    desktopCommands: 'Commandes Desktop',
    skillCommandsAvailable: count => `${count} commandes de skill disponibles.`,
    warningLine: message => `avertissement : ${message}`,
    yoloArmed: 'YOLO activé pour cette conversation',
    yoloOff: 'YOLO désactivé',
    yoloSystem: active => `YOLO ${active ? 'on' : 'off'} pour cette session`,
    yoloTitle: 'YOLO',
    yoloToggleFailed: 'Impossible de basculer YOLO',
    profileStatus: current =>
      `Profil : ${current}. Utilisez /profile <name> ou le sélecteur « Nouvelle session » pour démarrer une conversation dans un autre profil.`,
    unknownProfile: 'Profil inconnu',
    noProfileNamed: (target, available) => `Aucun profil nommé « ${target} ». Disponibles : ${available}`,
    newChatsProfile: name => `Les nouvelles conversations utiliseront le profil ${name}.`,
    setProfileFailed: 'Échec de la définition du profil',
    sttDisabled: 'La reconnaissance vocale est désactivée dans les paramètres.',
    sttCheckFailed: 'Impossible de vérifier si la reconnaissance vocale est activée pour cet agent. Réessayez.',
    stopFailed: "Échec de l'arrêt",
    stopRetry: 'Réessayer',
    stopHoldNotStored: "Arrêté, mais la pause de la file n'a pas pu être enregistrée : un redémarrage de Hermes exécuterait les messages en attente.",
    regenerateFailed: 'Échec de la régénération',
    editFailed: 'Échec de la modification',
    editTurnUnavailable:
      "Ce tour ne figure plus dans l'historique du serveur (il a peut-être été supprimé lors de la compaction).",
    rewindTargetUnknown:
      'Hermes n’a pas trouvé ce message dans la discussion enregistrée, donc rien n’a été modifié. Réessayez dans un instant.',
    resumeFailed: 'Échec de la reprise',
    readOnlyTranscriptTitle: 'Ouverte en lecture seule',
    readOnlyTranscriptBody:
      "Aucun backend connecté ne revendique encore cette ancienne conversation ; elle est donc ouverte comme transcription en lecture seule. Son historique est intact, mais l'envoi reste désactivé jusqu'à ce qu'un backend la prenne en charge.",
    readOnlyTranscriptSendBlocked:
      "Cette conversation est ouverte comme transcription en lecture seule — l'envoi est désactivé.",
    machineUnreachable: machine => (machine ? `${machine} est injoignable` : 'Machine injoignable'),
    chatUpdatesPaused: 'Actualisation et envoi en pause',
    chatReconnecting: 'Reconnexion de cette conversation…',
    sessionReconnectFailed: 'Impossible de reconnecter cette session',
    resumeStrandedTitle: 'Impossible de charger cette session',
    resumeStrandedBody:
      "La connexion à cette session a échoué et les nouvelles tentatives automatiques ont été abandonnées. Vérifiez que la Gateway est en cours d'exécution, puis réessayez.",
    poolSlotTimeoutBody:
      "Tous les emplacements de backend local sont occupés. Augmentez le nombre de backends de bots maintenus actifs dans Paramètres → Avancé, ou réessayez après l'éviction d'un backend inactif.",
    poolSlotTimeoutOpenSettings: 'Ouvrir les paramètres avancés',
    resumeRetry: 'Réessayer',
    nothingToBranch: 'Aucune branche possible',
    branchNeedsChat: 'Démarrez ou reprenez une conversation avant de créer une branche.',
    sessionBusy: 'Session occupée',
    branchStopCurrent: 'Arrêtez le tour actuel avant de créer une branche pour cette conversation.',
    branchNoText: 'Ce message ne contient pas de texte à partir duquel créer une branche.',
    branchHistoryMissing: 'Ce tour ne figure plus dans l\'historique enregistré de la discussion : il n\'y a rien à partir de quoi créer une branche.',
    branchHistoryTooLarge: 'Cette discussion est trop volumineuse pour être chargée entièrement : impossible de créer une branche depuis un tour de l\'historique ancien. Créez plutôt une branche depuis un tour plus récent.',
    branchHistoryUnreadable: 'L\'historique enregistré de la discussion n\'a pas pu être lu, la branche n\'a donc pas été créée. Réessayez.',
    branchTitle: n => `Brouillon : branche nº${n}`,
    branchFailed: 'Échec de la création de la branche',
    deleteFailed: 'Échec de la suppression',
    archived: 'Archivé',
    archiveFailed: "Échec de l'archivage",
    restored: 'Restauré',
    unarchiveFailed: 'Échec de la restauration',
    cwdChangeFailed: 'Échec du changement de répertoire de travail',
    cwdStagedTitle: "Répertoire de travail en attente d'application",
    cwdStagedMessage: 'Redémarrez le backend desktop pour appliquer les modifications de cwd à cette session active.',
    modelSwitchConfirmBody: 'Ce changement de modèle nécessite une confirmation.',
    modelSwitchConfirmLabel: 'Changer quand même',
    modelSwitchConfirmTitle: model => `Passer à ${model} ?`,
    modelSwitchConfirmTitleFallback: 'Changer de modèle ?',
    modelSwitchFailed: 'Échec du changement de modèle',
    modelSwitchKeepLabel: 'Conserver le modèle actuel',
    modelSwitchStaleNotice: "La sélection a changé — le changement de modèle n'a pas été appliqué.",
    hydrationSyncing: (profile: string) => `Synchronisation de ${profile}…`,
    sessionExported: 'Session exportée',
    sessionExportFailed: "Impossible d'exporter la session",
    imageSaved: 'Image enregistrée',
    downloadStarted: 'Téléchargement démarré',
    restartToUseSaveImage: "Redémarrez Hermes Desktop pour utiliser Enregistrer l'image.",
    restartToSaveImages: 'Redémarrez Hermes Desktop pour enregistrer les images',
    imageDownloadFailed: "Échec du téléchargement de l'image",
    openImage: "Ouvrir l'image",
    downloadImage: "Télécharger l'image",
    savingImage: "Enregistrement de l'image en cours",
    previousImage: 'Image précédente',
    nextImage: 'Image suivante',
    imagePreviewFailed: "Échec de l'aperçu de l'image",
    imageAttach: 'Image jointe',
    imageWriteFailed: "Échec de l'écriture de l'image sur le disque.",
    imageAttachFailed: "Échec de l'ajout de l'image",
    attachFailed: "Échec de l'ajout",
    pastedContent: 'Contenu collé',
    pasteAttachFailed: 'Impossible de joindre le texte collé',
    attachImages: 'Joindre des images',
    clipboard: 'Presse-papiers',
    noClipboardImage: 'Aucune image trouvée dans le presse-papiers',
    clipboardFileElsewhere:
      'Le fichier copié n’est pas enregistré sur cet ordinateur (il vient peut-être du Bureau à distance) et ne peut donc pas être collé ici. Collez-le d’abord dans un dossier de cet ordinateur, puis joignez-le depuis ce dossier.',
    clipboardPasteFailed: 'Échec du collage depuis le presse-papiers',
    dropFiles: 'Déposer des fichiers',
    dropFilesMore: (count: number) => `et ${count} de plus`,
    handoff: {
      pickPlatform: 'Choisissez une destination',
      success: platform => `Transféré vers ${platform}. Reprenez ici à tout moment.`,
      systemNote: platform => `↻ Transféré vers ${platform} — reprenez ici à tout moment.`,
      failed: error => `Échec du transfert : ${error}`,
      timedOut: "Délai d'expiration en attendant la Gateway. `hermes gateway` est-il en cours d'exécution ?",
      waitingForLogin: platform => `En attente de la connexion de ${platform}. Le transfert démarre juste après.`,
      startMessaging: 'Démarrer la messagerie'
    }
  },
  tips: {
    close: 'Ne plus afficher cette astuce',
    items: {
      'new-session': {
        title: 'Repartir de zéro',
        text: 'Une nouvelle conversation dispose de son propre contexte, terminal et dossier de travail.'
      },
      skills: {
        title: 'Apprenez-lui une seule fois',
        text: "Les compétences sont des dossiers d'instructions que Hermes charge lorsque le travail le nécessite."
      },
      messaging: {
        title: 'Hermes loin de votre bureau',
        text: 'Connectez Telegram, Discord, Slack et plus encore : même agent, même mémoire.'
      },
      artifacts: {
        title: 'Tout ce que Hermes a créé',
        text: 'Images, fichiers et liens de chaque session, indexés au même endroit.'
      },
      cron: {
        title: "Du travail qui s'exécute tout seul",
        text: 'Planifiez une invite toutes les heures, chaque nuit ou avec une expression cron.'
      },
      'command-palette': {
        title: 'Une seule zone pour tout faire',
        text: 'Sessions, paramètres, compétences et commandes sont accessibles depuis la palette.'
      },
      profiles: {
        title: 'Les profils sont séparés',
        text: 'Chacun possède son propre Hermes, avec ses clés, sa mémoire et ses sessions.'
      },
      'composer-mentions': {
        title: 'Joindre et commander',
        text: 'Saisissez @ pour joindre un fichier à la conversation, ou / pour exécuter une commande.'
      },
      'local-runtime-update': {
        title: 'Une mise à jour du moteur local est disponible',
        text: 'Mettez à jour le moteur qui exécute vos modèles locaux. Les requêtes locales actives peuvent être interrompues.',
        action: 'Mettre à jour maintenant'
      },
      'right-pane': {
        title: 'Le volet de travail',
        text: "Les fichiers, le terminal, la revue et le navigateur intégré partagent le côté droit de l'application."
      }
    }
  },
  errors: {
    genericFailure: "Une erreur s'est produite",
    boundaryTitle: "Un problème est survenu dans l'interface",
    boundaryDesc: 'La vue a rencontré une erreur inattendue. Vos conversations et vos paramètres sont en sécurité.',
    boundaryDetails: 'Détails',
    sendDiagnostics: 'Envoyer les diagnostics',
    reloadWindow: 'Recharger la fenêtre',
    openLogs: 'Ouvrir les journaux'
  },
  ui: {
    search: {
      clear: 'Effacer la recherche'
    },
    logs: {
      bottom: 'Aller à la fin',
      search: 'Rechercher dans les journaux…',
      top: 'Aller au début'
    },
    pagination: {
      label: 'pagination',
      previous: 'Préc.',
      previousAria: 'Aller à la page précédente',
      next: 'Suiv.',
      nextAria: 'Aller à la page suivante'
    },
    sidebar: {
      title: 'Barre latérale',
      description: 'Affiche la barre latérale mobile.',
      toggle: open => `${open ? 'Afficher' : 'Masquer'} la barre latérale`
    }
  }
} satisfies TranslationOverrides

export const fr = defineLocale(frOverrides)
