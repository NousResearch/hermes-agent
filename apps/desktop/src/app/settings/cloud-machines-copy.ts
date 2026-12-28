import { type BundledLocale, useI18n } from '@/i18n'
import { redesignCopy } from '@/i18n/redesign-copy'

/** Copy for the Hermes Cloud machines surfaces (the Machines page's Hermes Cloud section, the add
 *  editor's Cloud tab, auto-saved rows). "Machine" is the Hermes Cloud product's
 *  own noun in both shells, so this lives beside the page copy rather than in the base catalog,
 *  where classic keeps "gateway" for a Hermes backend. */
export interface CloudMachinesCopy {
  title: string
  desc: string
  editorSignedIn: string
  accountProvider: string
  accountMenu: (team: string) => string
  refresh: string
  refreshFailed: string
  providerSignOutHint: string
  loading: string
  loadFailed: string
  noGateway: string
  /** `/api/cloud/machines` is missing: the attached Hermes predates Cloud machines (no Retry). */
  tooOld: string
  retry: string
  noMachines: string
  listStale: (error: string) => string
  status: { running: string; sleeping: string; starting: string; stopped: string; error: string }
  health: { degraded: string; unhealthy: string }
  saved: string
  missing: string
  start: string
  startFailed: string
  disconnect: string
  disconnected: string
  disconnectFailed: string
  disconnectConfirmTitle: string
  disconnectConfirmDesc: (label: string, active: boolean) => string
  disconnectHandSavedDesc: (label: string, active: boolean) => string
  reconnect: string
  reconnectFailed: string
  /** Use machine woke it, but it was still starting when the switch's time ran out. */
  /** The install login predates the Cloud scope (`errorCode: cloud_scope_required`). */
  signInAgain: string
  scopeRequiredHint: string
  /** The button that starts the Nous sign-in (onboarding's Nous provider flow). */
  signInNous: string
  /** A user's open of a sleeping machine is waiting on its cold start. */
  waking: (label: string) => string
  rowTeam: (team: string) => string
  /** Remove dialog body for an auto-saved row when the gateway supports persistent disconnect. */
  removeAutoDesc: (label: string, team: string) => string
  /** Remove dialog body for an auto-saved row on an older runtime that re-adds removed rows on refresh. */
  removeAutoLegacyDesc: (label: string, team: string) => string
  /** The unified Hermes Cloud view under the Connection mode cards. */
  page: {
    savedTitle: string
    savedDesc: string
    useMachine: string
    active: string
    thisDevice: string
    thisDeviceDesc: string
    signInDesc: string
  }
  /** A refused Start, by the code POST /api/cloud/agents/:id/start answers: the portal's own refusal
   *  (passed through by status) or the gateway's (sign-in, account, reachability). */
  errors: {
    account_deletion_pending: string
    agent_manage_forbidden: string
    agent_not_found: string
    busy: string
    forbidden: string
    insufficient_balance: (minBalanceUsd: null | number) => string
    insufficient_scope: string
    internal_error: string
    invalid_agent_id: string
    migration_in_progress: string
    not_connectable: string
    not_startable: string
    org_access_denied: string
    org_not_found: string
    org_selection_required: string
    owner_left_team: string
    portal_error: string
    portal_signin_required: string
    portal_unreachable: string
    rate_limited: string
    temporarily_unavailable: string
    unknown: string
    unknown_account: string
  }
}

const usd = (locale: string, amount: number) =>
  new Intl.NumberFormat(locale, { currency: 'USD', style: 'currency' }).format(amount)

const en: CloudMachinesCopy = {
  title: 'Hermes Cloud',
  desc: 'Machines your Nous account runs on Hermes Cloud. Each one is saved here, with its agents, as soon as it is ready.',
  editorSignedIn: 'Your Hermes Cloud machines are saved automatically and listed under Hermes Cloud on this page.',
  accountProvider: "This Hermes's own Nous sign-in",
  accountMenu: team => `Account options: ${team}`,
  refresh: 'Refresh',
  refreshFailed: 'Couldn’t refresh Hermes Cloud machines',
  providerSignOutHint: 'This is the account Hermes uses for models. Sign it out from Model settings.',
  loading: 'Loading Hermes Cloud machines',
  loadFailed: 'Couldn’t read your Hermes Cloud accounts.',
  tooOld: 'This Hermes is too old to list your Cloud machines. Update it to see them here.',
  noGateway: 'Hermes Cloud needs this computer’s Hermes running, and it did not answer.',
  retry: 'Try again',
  noMachines: 'No machines in this team yet.',
  listStale: error => `Couldn’t refresh (${error}). Showing the last list.`,
  status: { running: 'Running', sleeping: 'Sleeping', starting: 'Starting', stopped: 'Stopped', error: 'Error' },
  health: { degraded: 'Degraded', unhealthy: 'Unhealthy' },
  saved: 'Saved',
  missing: 'No longer in this team',
  start: 'Start',
  startFailed: 'Couldn’t start the machine',
  disconnect: 'Disconnect',
  disconnected: 'Disconnected',
  disconnectFailed: 'Couldn’t disconnect the machine',
  disconnectConfirmTitle: 'Disconnect machine',
  disconnectConfirmDesc: (label, active) =>
    active
      ? `“${label}” will be disconnected from this app and this window will switch back to This device. Hermes won’t add it back automatically, and you can reconnect it here anytime. Your Nous account stays signed in.`
      : `“${label}” will be disconnected from this app. Hermes won’t add it back automatically, and you can reconnect it here anytime. Your Nous account stays signed in.`,
  disconnectHandSavedDesc: (label, active) =>
    active
      ? `“${label}” will be removed from this app and this window will switch back to This device. Your Nous account stays signed in.`
      : `“${label}” will be removed from this app. Your Nous account stays signed in.`,
  reconnect: 'Reconnect',
  reconnectFailed: 'Couldn’t reconnect the machine',
  signInAgain: 'Sign in again',
  scopeRequiredHint:
    'This sign-in predates Hermes Cloud access. Sign in to Nous again (Providers settings, or `hermes auth add nous`) to open machines from this account.',
  signInNous: 'Sign in to Nous',
  waking: label => `Waking ${label}… this can take up to a minute.`,
  rowTeam: team => `Hermes Cloud · ${team}`,
  removeAutoDesc: (label, team) =>
    `“${label}” will be disconnected from this app and Hermes won’t add it back automatically when listing ${team}’s machines. You can reconnect it from Hermes Cloud anytime.`,
  removeAutoLegacyDesc: (label, team) =>
    `“${label}” is removed from this app, but Hermes adds it back the next time it lists ${team}’s machines.`,
  page: {
    savedTitle: 'Saved Cloud machines',
    savedDesc: 'Machines you saved by hand. Use one without changing your default.',
    useMachine: 'Use machine',
    active: 'Active in this window',
    thisDevice: 'This device',
    thisDeviceDesc: 'The machine you are using right now. It is not saved as a connection.',
    signInDesc:
      'Sign Hermes in to Nous (Providers settings, or `hermes auth add nous`) and every machine on that account appears here.'
  },
  errors: {
    account_deletion_pending:
      'Your Nous account is scheduled for deletion. Restore it on Nous Portal to start machines.',
    agent_manage_forbidden: 'You can see this machine but can’t start it. Ask its owner or a team admin.',
    agent_not_found: 'This machine is no longer in this team. Refresh the list.',
    busy: 'This machine is busy with another change. Try again in a few seconds.',
    forbidden: 'Your account can’t manage Hermes Cloud machines in this team. Ask a team admin for access.',
    insufficient_balance: min =>
      min === null
        ? 'Your balance is too low to start a machine. Add credits on Nous Portal, then try again.'
        : `Starting a machine needs a balance of at least ${usd('en', min)}. Add credits on Nous Portal, then try again.`,
    insufficient_scope:
      'This sign-in can’t start machines. Sign in to Nous again (Providers settings, or `hermes auth add nous`), then try again.',
    internal_error: 'Hermes Cloud hit an error. Try again.',
    invalid_agent_id: 'Hermes Cloud doesn’t know this machine. Refresh the list.',
    migration_in_progress: 'This machine is being moved. Try again in a few minutes.',
    not_connectable: 'This machine isn’t ready to connect yet. Refresh the list once it finishes starting.',
    not_startable: 'This machine can’t be started in its current state. Refresh the list to see where it is.',
    org_access_denied: 'You no longer have access to this team. Sign in to Nous again with an account in it.',
    org_not_found: 'This team no longer exists on Hermes Cloud.',
    org_selection_required: 'This sign-in isn’t pinned to one team. Sign in to Nous again and choose a team.',
    owner_left_team: 'This machine’s owner left the team, so it can’t be started. Ask a team admin.',
    portal_error: 'Nous Portal hit an error starting this machine. Try again.',
    portal_signin_required:
      'Your Nous sign-in has expired. Sign in again (Providers settings, or `hermes auth add nous`).',
    portal_unreachable: 'Couldn’t reach Nous Portal. Check your connection, then try again.',
    rate_limited: 'Too many requests to Hermes Cloud. Wait a moment, then try again.',
    temporarily_unavailable: 'Hermes Cloud is temporarily unavailable. Try again in a moment.',
    unknown: 'Something went wrong. Try again.',
    unknown_account: 'This machine belongs to a Nous account Hermes is no longer signed in to. Refresh the list.'
  }
}

const de: CloudMachinesCopy = {
  title: 'Hermes Cloud',
  desc: 'Maschinen, die dein Nous-Konto in Hermes Cloud betreibt. Jede wird hier mit ihren Agenten gespeichert, sobald sie bereit ist.',
  editorSignedIn:
    'Deine Hermes-Cloud-Maschinen werden automatisch gespeichert und auf dieser Seite unter Hermes Cloud aufgeführt.',
  accountProvider: 'Die eigene Nous-Anmeldung dieses Hermes',
  accountMenu: team => `Kontooptionen: ${team}`,
  refresh: 'Aktualisieren',
  refreshFailed: 'Hermes-Cloud-Maschinen konnten nicht aktualisiert werden',
  providerSignOutHint: 'Dieses Konto nutzt Hermes für Modelle. Melde es in den Modelleinstellungen ab.',
  loading: 'Hermes-Cloud-Maschinen werden geladen',
  loadFailed: 'Deine Hermes-Cloud-Konten konnten nicht gelesen werden.',
  tooOld: 'Dieses Hermes ist zu alt, um deine Cloud-Maschinen aufzulisten. Aktualisiere es, um sie hier zu sehen.',
  noGateway: 'Hermes Cloud braucht das laufende Hermes dieses Computers, und es hat nicht geantwortet.',
  retry: 'Erneut versuchen',
  noMachines: 'Noch keine Maschinen in diesem Team.',
  listStale: error => `Aktualisierung fehlgeschlagen (${error}). Die letzte Liste wird angezeigt.`,
  status: { running: 'Läuft', sleeping: 'Ruht', starting: 'Startet', stopped: 'Gestoppt', error: 'Fehler' },
  health: { degraded: 'Eingeschränkt', unhealthy: 'Gestört' },
  saved: 'Gespeichert',
  missing: 'Nicht mehr in diesem Team',
  start: 'Starten',
  startFailed: 'Die Maschine konnte nicht gestartet werden',
  disconnect: 'Trennen',
  disconnected: 'Getrennt',
  disconnectFailed: 'Die Maschine konnte nicht getrennt werden',
  disconnectConfirmTitle: 'Maschine trennen',
  disconnectConfirmDesc: (label, active) =>
    active
      ? `„${label}“ wird von dieser App getrennt und dieses Fenster wechselt zurück zu Dieses Gerät. Hermes fügt sie nicht automatisch wieder hinzu, und du kannst sie hier jederzeit wieder verbinden. Dein Nous-Konto bleibt angemeldet.`
      : `„${label}“ wird von dieser App getrennt. Hermes fügt sie nicht automatisch wieder hinzu, und du kannst sie hier jederzeit wieder verbinden. Dein Nous-Konto bleibt angemeldet.`,
  disconnectHandSavedDesc: (label, active) =>
    active
      ? `„${label}“ wird aus dieser App entfernt und dieses Fenster wechselt zurück zu Dieses Gerät. Dein Nous-Konto bleibt angemeldet.`
      : `„${label}“ wird aus dieser App entfernt. Dein Nous-Konto bleibt angemeldet.`,
  reconnect: 'Wieder verbinden',
  reconnectFailed: 'Die Maschine konnte nicht wieder verbunden werden',
  signInAgain: 'Erneut anmelden',
  scopeRequiredHint:
    'Diese Anmeldung ist älter als der Hermes-Cloud-Zugriff. Melde dich erneut bei Nous an (Anbieter-Einstellungen oder `hermes auth add nous`), um Maschinen mit diesem Konto zu öffnen.',
  signInNous: 'Bei Nous anmelden',
  waking: label => `${label} wird aufgeweckt… das kann bis zu einer Minute dauern.`,
  rowTeam: team => `Hermes Cloud · ${team}`,
  removeAutoDesc: (label, team) =>
    `„${label}“ wird von dieser App getrennt und Hermes fügt sie beim Abrufen der Maschinen von ${team} nicht automatisch wieder hinzu. Du kannst sie jederzeit unter Hermes Cloud wieder verbinden.`,
  removeAutoLegacyDesc: (label, team) =>
    `„${label}“ wird aus dieser App entfernt, aber Hermes fügt es wieder hinzu, wenn es das nächste Mal die Maschinen von ${team} abruft.`,
  page: {
    savedTitle: 'Gespeicherte Cloud-Maschinen',
    savedDesc: 'Maschinen, die du selbst gespeichert hast. Nutze eine, ohne deinen Standard zu ändern.',
    useMachine: 'Maschine nutzen',
    active: 'In diesem Fenster aktiv',
    thisDevice: 'Dieses Gerät',
    thisDeviceDesc: 'Die Maschine, die du gerade nutzt. Sie wird nicht als Verbindung gespeichert.',
    signInDesc:
      'Melde Hermes bei Nous an (Anbieter-Einstellungen oder `hermes auth add nous`), dann erscheint hier jede Maschine dieses Kontos.'
  },
  errors: {
    account_deletion_pending:
      'Dein Nous-Konto ist zur Löschung vorgemerkt. Stelle es im Nous Portal wieder her, um Maschinen zu starten.',
    agent_manage_forbidden:
      'Du siehst diese Maschine, darfst sie aber nicht starten. Frag ihren Besitzer oder einen Team-Admin.',
    agent_not_found: 'Diese Maschine ist nicht mehr in diesem Team. Aktualisiere die Liste.',
    busy: 'Diese Maschine wird gerade anderweitig geändert. Versuche es in ein paar Sekunden erneut.',
    forbidden:
      'Dein Konto darf in diesem Team keine Hermes-Cloud-Maschinen verwalten. Bitte einen Team-Admin um Zugriff.',
    insufficient_balance: min =>
      min === null
        ? 'Dein Guthaben reicht nicht, um eine Maschine zu starten. Lade im Nous Portal Guthaben auf und versuche es erneut.'
        : `Zum Starten einer Maschine ist ein Guthaben von mindestens ${usd('de', min)} nötig. Lade im Nous Portal Guthaben auf und versuche es erneut.`,
    insufficient_scope:
      'Diese Anmeldung darf keine Maschinen starten. Melde dich erneut bei Nous an (Anbieter-Einstellungen oder `hermes auth add nous`) und versuche es dann noch einmal.',
    internal_error: 'In Hermes Cloud ist ein Fehler aufgetreten. Versuche es erneut.',
    invalid_agent_id: 'Hermes Cloud kennt diese Maschine nicht. Aktualisiere die Liste.',
    migration_in_progress: 'Diese Maschine wird gerade umgezogen. Versuche es in ein paar Minuten erneut.',
    not_connectable:
      'Diese Maschine ist noch nicht bereit für eine Verbindung. Aktualisiere die Liste, sobald sie gestartet ist.',
    not_startable:
      'Diese Maschine lässt sich in ihrem aktuellen Zustand nicht starten. Aktualisiere die Liste, um ihren Zustand zu sehen.',
    org_access_denied:
      'Du hast keinen Zugriff mehr auf dieses Team. Melde dich erneut bei Nous mit einem Konto dieses Teams an.',
    org_not_found: 'Dieses Team existiert in Hermes Cloud nicht mehr.',
    org_selection_required:
      'Diese Anmeldung ist an kein einzelnes Team gebunden. Melde dich erneut bei Nous an und wähle ein Team.',
    owner_left_team:
      'Der Besitzer dieser Maschine hat das Team verlassen, daher lässt sie sich nicht starten. Frag einen Team-Admin.',
    portal_error: 'Im Nous Portal ist beim Starten dieser Maschine ein Fehler aufgetreten. Versuche es erneut.',
    portal_signin_required:
      'Deine Nous-Anmeldung ist abgelaufen. Melde dich erneut an (Anbieter-Einstellungen oder `hermes auth add nous`).',
    portal_unreachable: 'Das Nous Portal ist nicht erreichbar. Prüfe deine Verbindung und versuche es erneut.',
    rate_limited: 'Zu viele Anfragen an Hermes Cloud. Warte kurz und versuche es dann erneut.',
    temporarily_unavailable: 'Hermes Cloud ist vorübergehend nicht erreichbar. Versuche es gleich noch einmal.',
    unknown: 'Etwas ist schiefgelaufen. Versuche es erneut.',
    unknown_account:
      'Diese Maschine gehört zu einem Nous-Konto, bei dem Hermes nicht mehr angemeldet ist. Aktualisiere die Liste.'
  }
}

const es: CloudMachinesCopy = {
  title: 'Hermes Cloud',
  desc: 'Las máquinas que tu cuenta de Nous ejecuta en Hermes Cloud. Cada una se guarda aquí, con sus agentes, en cuanto está lista.',
  editorSignedIn: 'Tus máquinas de Hermes Cloud se guardan automáticamente y aparecen en Hermes Cloud en esta página.',
  accountProvider: 'El inicio de sesión de Nous de este Hermes',
  accountMenu: team => `Opciones de la cuenta: ${team}`,
  refresh: 'Actualizar',
  refreshFailed: 'No se pudieron actualizar las máquinas de Hermes Cloud',
  providerSignOutHint: 'Hermes usa esta cuenta para los modelos. Cierra su sesión desde los ajustes de Modelo.',
  loading: 'Cargando máquinas de Hermes Cloud',
  loadFailed: 'No se pudieron leer tus cuentas de Hermes Cloud.',
  tooOld: 'Este Hermes es demasiado antiguo para mostrar tus máquinas de Cloud. Actualízalo para verlas aquí.',
  noGateway: 'Hermes Cloud necesita el Hermes de este equipo en marcha, y no respondió.',
  retry: 'Reintentar',
  noMachines: 'Todavía no hay máquinas en este equipo.',
  listStale: error => `No se pudo actualizar (${error}). Se muestra la última lista.`,
  status: { running: 'En marcha', sleeping: 'En reposo', starting: 'Iniciando', stopped: 'Detenida', error: 'Error' },
  health: { degraded: 'Degradada', unhealthy: 'Con fallos' },
  saved: 'Guardada',
  missing: 'Ya no está en este equipo',
  start: 'Iniciar',
  startFailed: 'No se pudo iniciar la máquina',
  disconnect: 'Desconectar',
  disconnected: 'Desconectada',
  disconnectFailed: 'No se pudo desconectar la máquina',
  disconnectConfirmTitle: 'Desconectar máquina',
  disconnectConfirmDesc: (label, active) =>
    active
      ? `“${label}” se desconectará de esta app y esta ventana volverá a Este dispositivo. Hermes no la volverá a añadir automáticamente, y podrás reconectarla aquí en cualquier momento. Tu cuenta de Nous seguirá conectada.`
      : `“${label}” se desconectará de esta app. Hermes no la volverá a añadir automáticamente, y podrás reconectarla aquí en cualquier momento. Tu cuenta de Nous seguirá conectada.`,
  disconnectHandSavedDesc: (label, active) =>
    active
      ? `“${label}” se quitará de esta app y esta ventana volverá a Este dispositivo. Tu cuenta de Nous seguirá conectada.`
      : `“${label}” se quitará de esta app. Tu cuenta de Nous seguirá conectada.`,
  reconnect: 'Reconectar',
  reconnectFailed: 'No se pudo reconectar la máquina',
  signInAgain: 'Volver a iniciar sesión',
  scopeRequiredHint:
    'Este inicio de sesión es anterior al acceso a Hermes Cloud. Vuelve a iniciar sesión en Nous (ajustes de Proveedores o `hermes auth add nous`) para abrir máquinas con esta cuenta.',
  signInNous: 'Iniciar sesión en Nous',
  waking: label => `Despertando ${label}… puede tardar hasta un minuto.`,
  rowTeam: team => `Hermes Cloud · ${team}`,
  removeAutoDesc: (label, team) =>
    `“${label}” se desconectará de esta app y Hermes no la volverá a añadir automáticamente al listar las máquinas de ${team}. Puedes reconectarla desde Hermes Cloud en cualquier momento.`,
  removeAutoLegacyDesc: (label, team) =>
    `“${label}” se quita de esta app, pero Hermes la vuelve a añadir la próxima vez que liste las máquinas de ${team}.`,
  page: {
    savedTitle: 'Máquinas Cloud guardadas',
    savedDesc: 'Máquinas que guardaste a mano. Usa una sin cambiar la predeterminada.',
    useMachine: 'Usar máquina',
    active: 'Activa en esta ventana',
    thisDevice: 'Este dispositivo',
    thisDeviceDesc: 'La máquina que estás usando ahora. No se guarda como conexión.',
    signInDesc:
      'Inicia sesión de Hermes en Nous (ajustes de Proveedores o `hermes auth add nous`) y aquí aparecerán todas las máquinas de esa cuenta.'
  },
  errors: {
    account_deletion_pending:
      'Tu cuenta de Nous está programada para eliminarse. Restáurala en Nous Portal para iniciar máquinas.',
    agent_manage_forbidden:
      'Puedes ver esta máquina, pero no iniciarla. Pídeselo a su propietario o a un administrador del equipo.',
    agent_not_found: 'Esta máquina ya no está en este equipo. Actualiza la lista.',
    busy: 'Esta máquina está ocupada con otro cambio. Inténtalo de nuevo en unos segundos.',
    forbidden:
      'Tu cuenta no puede gestionar máquinas de Hermes Cloud en este equipo. Pide acceso a un administrador del equipo.',
    insufficient_balance: min =>
      min === null
        ? 'Tu saldo es demasiado bajo para iniciar una máquina. Añade créditos en Nous Portal y vuelve a intentarlo.'
        : `Iniciar una máquina requiere un saldo de al menos ${usd('es', min)}. Añade créditos en Nous Portal y vuelve a intentarlo.`,
    insufficient_scope:
      'Este inicio de sesión no puede iniciar máquinas. Vuelve a iniciar sesión en Nous (ajustes de Proveedores o `hermes auth add nous`) y vuelve a intentarlo.',
    internal_error: 'Hermes Cloud tuvo un error. Inténtalo de nuevo.',
    invalid_agent_id: 'Hermes Cloud no conoce esta máquina. Actualiza la lista.',
    migration_in_progress: 'Esta máquina se está trasladando. Inténtalo de nuevo en unos minutos.',
    not_connectable:
      'Esta máquina aún no está lista para conectarse. Actualiza la lista cuando termine de iniciarse.',
    not_startable: 'Esta máquina no se puede iniciar en su estado actual. Actualiza la lista para ver su estado.',
    org_access_denied:
      'Ya no tienes acceso a este equipo. Vuelve a iniciar sesión en Nous con una cuenta que pertenezca a él.',
    org_not_found: 'Este equipo ya no existe en Hermes Cloud.',
    org_selection_required:
      'Este inicio de sesión no está vinculado a un solo equipo. Vuelve a iniciar sesión en Nous y elige un equipo.',
    owner_left_team:
      'El propietario de esta máquina dejó el equipo, así que no se puede iniciar. Pregunta a un administrador del equipo.',
    portal_error: 'Nous Portal tuvo un error al iniciar esta máquina. Inténtalo de nuevo.',
    portal_signin_required:
      'Tu sesión de Nous caducó. Vuelve a iniciar sesión (ajustes de Proveedores o `hermes auth add nous`).',
    portal_unreachable: 'No se pudo conectar con Nous Portal. Revisa tu conexión y vuelve a intentarlo.',
    rate_limited: 'Demasiadas solicitudes a Hermes Cloud. Espera un momento y vuelve a intentarlo.',
    temporarily_unavailable: 'Hermes Cloud no está disponible temporalmente. Inténtalo en un momento.',
    unknown: 'Algo salió mal. Inténtalo de nuevo.',
    unknown_account:
      'Esta máquina pertenece a una cuenta de Nous en la que Hermes ya no tiene sesión iniciada. Actualiza la lista.'
  }
}

const fr: CloudMachinesCopy = {
  title: 'Hermes Cloud',
  desc: 'Les machines que votre compte Nous fait tourner sur Hermes Cloud. Chacune est enregistrée ici, avec ses agents, dès qu’elle est prête.',
  editorSignedIn:
    'Vos machines Hermes Cloud sont enregistrées automatiquement et listées sous Hermes Cloud sur cette page.',
  accountProvider: 'La connexion Nous propre à ce Hermes',
  accountMenu: team => `Options du compte : ${team}`,
  refresh: 'Actualiser',
  refreshFailed: 'Impossible d’actualiser les machines Hermes Cloud',
  providerSignOutHint: 'Hermes utilise ce compte pour les modèles. Déconnectez-le depuis les réglages du modèle.',
  loading: 'Chargement des machines Hermes Cloud',
  loadFailed: 'Impossible de lire vos comptes Hermes Cloud.',
  tooOld: 'Ce Hermes est trop ancien pour lister vos machines Cloud. Mettez-le à jour pour les voir ici.',
  noGateway: 'Hermes Cloud a besoin du Hermes de cet ordinateur en marche, et il n’a pas répondu.',
  retry: 'Réessayer',
  noMachines: 'Aucune machine dans cette équipe pour l’instant.',
  listStale: error => `Actualisation impossible (${error}). La dernière liste est affichée.`,
  status: { running: 'En marche', sleeping: 'En veille', starting: 'Démarrage', stopped: 'Arrêtée', error: 'Erreur' },
  health: { degraded: 'Dégradée', unhealthy: 'Défaillante' },
  saved: 'Enregistrée',
  missing: 'Ne fait plus partie de cette équipe',
  start: 'Démarrer',
  startFailed: 'Impossible de démarrer la machine',
  disconnect: 'Déconnecter',
  disconnected: 'Déconnectée',
  disconnectFailed: 'Impossible de déconnecter la machine',
  disconnectConfirmTitle: 'Déconnecter la machine',
  disconnectConfirmDesc: (label, active) =>
    active
      ? `« ${label} » sera déconnectée de cette app et cette fenêtre reviendra sur Cet appareil. Hermes ne la rajoutera pas automatiquement et vous pourrez la reconnecter ici à tout moment. Votre compte Nous reste connecté.`
      : `« ${label} » sera déconnectée de cette app. Hermes ne la rajoutera pas automatiquement et vous pourrez la reconnecter ici à tout moment. Votre compte Nous reste connecté.`,
  disconnectHandSavedDesc: (label, active) =>
    active
      ? `« ${label} » sera retirée de cette app et cette fenêtre reviendra sur Cet appareil. Votre compte Nous reste connecté.`
      : `« ${label} » sera retirée de cette app. Votre compte Nous reste connecté.`,
  reconnect: 'Reconnecter',
  reconnectFailed: 'Impossible de reconnecter la machine',
  signInAgain: 'Se reconnecter',
  scopeRequiredHint:
    'Cette connexion est antérieure à l’accès Hermes Cloud. Reconnectez-vous à Nous (réglages Fournisseurs, ou `hermes auth add nous`) pour ouvrir des machines avec ce compte.',
  signInNous: 'Se connecter à Nous',
  waking: label => `Réveil de ${label}… cela peut prendre jusqu’à une minute.`,
  rowTeam: team => `Hermes Cloud · ${team}`,
  removeAutoDesc: (label, team) =>
    `« ${label} » sera déconnectée de cette app et Hermes ne la rajoutera pas automatiquement en listant les machines de ${team}. Vous pourrez la reconnecter depuis Hermes Cloud à tout moment.`,
  removeAutoLegacyDesc: (label, team) =>
    `« ${label} » est retirée de cette app, mais Hermes la rajoute la prochaine fois qu’il liste les machines de ${team}.`,
  page: {
    savedTitle: 'Machines Cloud enregistrées',
    savedDesc:
      'Les machines que vous avez enregistrées vous-même. Utilisez-en une sans changer votre choix par défaut.',
    useMachine: 'Utiliser la machine',
    active: 'Active dans cette fenêtre',
    thisDevice: 'Cet appareil',
    thisDeviceDesc: 'La machine que vous utilisez en ce moment. Elle n’est pas enregistrée comme connexion.',
    signInDesc:
      'Connectez Hermes à Nous (réglages Fournisseurs, ou `hermes auth add nous`) : chaque machine de ce compte apparaît ici.'
  },
  errors: {
    account_deletion_pending:
      'Votre compte Nous doit être supprimé. Restaurez-le sur Nous Portal pour démarrer des machines.',
    agent_manage_forbidden:
      'Vous voyez cette machine mais ne pouvez pas la démarrer. Demandez à son propriétaire ou à un admin de l’équipe.',
    agent_not_found: 'Cette machine ne fait plus partie de cette équipe. Actualisez la liste.',
    busy: 'Cette machine est occupée par une autre modification. Réessayez dans quelques secondes.',
    forbidden:
      'Votre compte ne peut pas gérer les machines Hermes Cloud de cette équipe. Demandez l’accès à un admin de l’équipe.',
    insufficient_balance: min =>
      min === null
        ? 'Votre solde est trop faible pour démarrer une machine. Ajoutez des crédits sur Nous Portal, puis réessayez.'
        : `Démarrer une machine nécessite un solde d’au moins ${usd('fr', min)}. Ajoutez des crédits sur Nous Portal, puis réessayez.`,
    insufficient_scope:
      'Cette connexion ne peut pas démarrer de machines. Reconnectez-vous à Nous (paramètres Fournisseurs, ou `hermes auth add nous`), puis réessayez.',
    internal_error: 'Hermes Cloud a rencontré une erreur. Réessayez.',
    invalid_agent_id: 'Hermes Cloud ne connaît pas cette machine. Actualisez la liste.',
    migration_in_progress: 'Cette machine est en cours de déplacement. Réessayez dans quelques minutes.',
    not_connectable:
      'Cette machine n’est pas encore prête à se connecter. Actualisez la liste une fois qu’elle aura fini de démarrer.',
    not_startable:
      'Cette machine ne peut pas être démarrée dans son état actuel. Actualisez la liste pour voir où elle en est.',
    org_access_denied:
      'Vous n’avez plus accès à cette équipe. Reconnectez-vous à Nous avec un compte qui en fait partie.',
    org_not_found: 'Cette équipe n’existe plus sur Hermes Cloud.',
    org_selection_required:
      'Cette connexion n’est liée à aucune équipe précise. Reconnectez-vous à Nous et choisissez une équipe.',
    owner_left_team:
      'Le propriétaire de cette machine a quitté l’équipe : elle ne peut pas être démarrée. Demandez à un admin de l’équipe.',
    portal_error: 'Nous Portal a rencontré une erreur en démarrant cette machine. Réessayez.',
    portal_signin_required:
      'Votre connexion à Nous a expiré. Reconnectez-vous (paramètres Fournisseurs, ou `hermes auth add nous`).',
    portal_unreachable: 'Impossible de joindre Nous Portal. Vérifiez votre connexion, puis réessayez.',
    rate_limited: 'Trop de requêtes vers Hermes Cloud. Patientez un instant, puis réessayez.',
    temporarily_unavailable: 'Hermes Cloud est momentanément indisponible. Réessayez dans un instant.',
    unknown: 'Un problème est survenu. Réessayez.',
    unknown_account: 'Cette machine appartient à un compte Nous auquel Hermes n’est plus connecté. Actualisez la liste.'
  }
}

const ja: CloudMachinesCopy = {
  title: 'Hermes Cloud',
  desc: 'Nous アカウントが Hermes Cloud で動かしているマシンです。準備ができたマシンはエージェントごとここに自動で保存されます。',
  editorSignedIn: 'Hermes Cloud のマシンは自動で保存され、このページの Hermes Cloud に表示されます。',
  accountProvider: 'この Hermes 自身の Nous サインイン',
  accountMenu: team => `アカウントのオプション: ${team}`,
  refresh: '更新',
  refreshFailed: 'Hermes Cloud のマシンを更新できませんでした',
  providerSignOutHint: 'Hermes はこのアカウントをモデルに使っています。サインアウトはモデル設定から行ってください。',
  loading: 'Hermes Cloud のマシンを読み込み中',
  loadFailed: 'Hermes Cloud のアカウントを読み込めませんでした。',
  tooOld: 'この Hermes は古いため、Cloud マシンを一覧表示できません。更新すると、ここに表示されます。',
  noGateway: 'Hermes Cloud にはこのコンピューターで実行中の Hermes が必要ですが、応答しませんでした。',
  retry: '再試行',
  noMachines: 'このチームにはまだマシンがありません。',
  listStale: error => `更新できませんでした（${error}）。前回の一覧を表示しています。`,
  status: { running: '実行中', sleeping: 'スリープ中', starting: '起動中', stopped: '停止', error: 'エラー' },
  health: { degraded: '低下', unhealthy: '異常' },
  saved: '保存済み',
  missing: 'このチームにはもうありません',
  start: '起動',
  startFailed: 'マシンを起動できませんでした',
  disconnect: '切断',
  disconnected: '切断済み',
  disconnectFailed: 'マシンを切断できませんでした',
  disconnectConfirmTitle: 'マシンを切断',
  disconnectConfirmDesc: (label, active) =>
    active
      ? `「${label}」をこのアプリから切断し、このウィンドウはこのデバイスに戻ります。Hermes が自動で再追加することはなく、いつでもここから再接続できます。Nous アカウントはサインインしたままです。`
      : `「${label}」をこのアプリから切断します。Hermes が自動で再追加することはなく、いつでもここから再接続できます。Nous アカウントはサインインしたままです。`,
  disconnectHandSavedDesc: (label, active) =>
    active
      ? `「${label}」をこのアプリから削除し、このウィンドウはこのデバイスに戻ります。Nous アカウントはサインインしたままです。`
      : `「${label}」をこのアプリから削除します。Nous アカウントはサインインしたままです。`,
  reconnect: '再接続',
  reconnectFailed: 'マシンに再接続できませんでした',
  signInAgain: 'もう一度サインイン',
  scopeRequiredHint:
    'このサインインは Hermes Cloud へのアクセスより前のものです。このアカウントでマシンを開くには、Nous にもう一度サインインしてください（プロバイダー設定、または `hermes auth add nous`）。',
  signInNous: 'Nous にサインイン',
  waking: label => `${label} を起動しています… 最大 1 分かかることがあります。`,
  rowTeam: team => `Hermes Cloud · ${team}`,
  removeAutoDesc: (label, team) =>
    `「${label}」はこのアプリから切断され、${team} のマシンを一覧しても Hermes が自動で再追加しなくなります。Hermes Cloud からいつでも再接続できます。`,
  removeAutoLegacyDesc: (label, team) =>
    `「${label}」はこのアプリから削除されますが、次に ${team} のマシンを一覧するときに Hermes が再び追加します。`,
  page: {
    savedTitle: '保存済みの Cloud マシン',
    savedDesc: '手動で保存したマシンです。既定を変えずに使えます。',
    useMachine: 'マシンを使う',
    active: 'このウィンドウで使用中',
    thisDevice: 'このデバイス',
    thisDeviceDesc: 'いま使っているマシンです。接続としては保存されません。',
    signInDesc:
      'Hermes を Nous にサインインすると（プロバイダー設定、または `hermes auth add nous`）、そのアカウントのすべてのマシンがここに表示されます。'
  },
  errors: {
    account_deletion_pending:
      'Nous アカウントは削除が予定されています。マシンを起動するには Nous Portal でアカウントを復元してください。',
    agent_manage_forbidden:
      'このマシンは表示できますが、起動する権限がありません。所有者またはチーム管理者に依頼してください。',
    agent_not_found: 'このマシンはもうこのチームにありません。一覧を更新してください。',
    busy: 'このマシンは別の変更を処理中です。数秒後にもう一度お試しください。',
    forbidden:
      'このアカウントにはこのチームの Hermes Cloud マシンを管理する権限がありません。チーム管理者にアクセスを依頼してください。',
    insufficient_balance: min =>
      min === null
        ? '残高が不足しているためマシンを起動できません。Nous Portal でクレジットを追加してから、もう一度お試しください。'
        : `マシンを起動するには ${usd('ja', min)} 以上の残高が必要です。Nous Portal でクレジットを追加してから、もう一度お試しください。`,
    insufficient_scope:
      'このサインインではマシンを起動できません。Nous にもう一度サインイン（プロバイダー設定、または `hermes auth add nous`）してから、もう一度お試しください。',
    internal_error: 'Hermes Cloud でエラーが発生しました。もう一度お試しください。',
    invalid_agent_id: 'Hermes Cloud はこのマシンを認識していません。一覧を更新してください。',
    migration_in_progress: 'このマシンは移動中です。数分後にもう一度お試しください。',
    not_connectable: 'このマシンはまだ接続できる状態ではありません。起動が完了したら一覧を更新してください。',
    not_startable: 'このマシンは現在の状態では起動できません。一覧を更新して状態を確認してください。',
    org_access_denied:
      'このチームへのアクセス権がなくなりました。チームに所属するアカウントで Nous にもう一度サインインしてください。',
    org_not_found: 'このチームは Hermes Cloud にもう存在しません。',
    org_selection_required:
      'このサインインは 1 つのチームに固定されていません。Nous にもう一度サインインしてチームを選んでください。',
    owner_left_team: 'このマシンの所有者がチームを離れたため、起動できません。チーム管理者に相談してください。',
    portal_error: 'マシンの起動中に Nous Portal でエラーが発生しました。もう一度お試しください。',
    portal_signin_required:
      'Nous のサインインの有効期限が切れました。もう一度サインインしてください（プロバイダー設定、または `hermes auth add nous`）。',
    portal_unreachable: 'Nous Portal に接続できませんでした。接続を確認してから、もう一度お試しください。',
    rate_limited: 'Hermes Cloud へのリクエストが多すぎます。少し待ってから、もう一度お試しください。',
    temporarily_unavailable: 'Hermes Cloud は一時的に利用できません。少し待ってからお試しください。',
    unknown: '問題が発生しました。もう一度お試しください。',
    unknown_account: 'このマシンは、Hermes がサインインしていない Nous アカウントのものです。一覧を更新してください。'
  }
}

const zh: CloudMachinesCopy = {
  title: 'Hermes Cloud',
  desc: '你的 Nous 账户在 Hermes Cloud 上运行的机器。每台机器准备就绪后，会连同其智能体自动保存在这里。',
  editorSignedIn: '你的 Hermes Cloud 机器会自动保存，并列在本页的 Hermes Cloud 下。',
  accountProvider: '此 Hermes 自己的 Nous 登录',
  accountMenu: team => `账户选项：${team}`,
  refresh: '刷新',
  refreshFailed: '无法刷新 Hermes Cloud 机器',
  providerSignOutHint: 'Hermes 用这个账户调用模型。请在模型设置中退出登录。',
  loading: '正在加载 Hermes Cloud 机器',
  loadFailed: '无法读取你的 Hermes Cloud 账户。',
  tooOld: '此 Hermes 版本过旧，无法列出你的 Cloud 机器。更新后即可在这里看到它们。',
  noGateway: 'Hermes Cloud 需要这台电脑上正在运行的 Hermes，但它没有响应。',
  retry: '重试',
  noMachines: '这个团队还没有机器。',
  listStale: error => `无法刷新（${error}）。正在显示上次的列表。`,
  status: { running: '运行中', sleeping: '休眠中', starting: '启动中', stopped: '已停止', error: '错误' },
  health: { degraded: '性能下降', unhealthy: '异常' },
  saved: '已保存',
  missing: '已不在此团队中',
  start: '启动',
  startFailed: '无法启动机器',
  disconnect: '断开连接',
  disconnected: '已断开',
  disconnectFailed: '无法断开机器连接',
  disconnectConfirmTitle: '断开机器连接',
  disconnectConfirmDesc: (label, active) =>
    active
      ? `“${label}”将从此应用断开连接，此窗口将切换回此设备。Hermes 不会自动重新添加它，你可以随时在此重新连接。你的 Nous 账户仍保持登录状态。`
      : `“${label}”将从此应用断开连接。Hermes 不会自动重新添加它，你可以随时在此重新连接。你的 Nous 账户仍保持登录状态。`,
  disconnectHandSavedDesc: (label, active) =>
    active
      ? `“${label}”将从此应用中移除，此窗口将切换回此设备。你的 Nous 账户仍保持登录状态。`
      : `“${label}”将从此应用中移除。你的 Nous 账户仍保持登录状态。`,
  reconnect: '重新连接',
  reconnectFailed: '无法重新连接机器',
  signInAgain: '重新登录',
  scopeRequiredHint:
    '此登录早于 Hermes Cloud 访问权限。请重新登录 Nous（在提供商设置中，或运行 `hermes auth add nous`），以便用此账户打开机器。',
  signInNous: '登录 Nous',
  waking: label => `正在唤醒 ${label}… 最多可能需要一分钟。`,
  rowTeam: team => `Hermes Cloud · ${team}`,
  removeAutoDesc: (label, team) =>
    `“${label}”将从此应用断开连接，Hermes 在列出 ${team} 的机器时不会自动重新添加它。你可以随时在 Hermes Cloud 中重新连接。`,
  removeAutoLegacyDesc: (label, team) => `“${label}”会从此应用中移除，但 Hermes 下次列出 ${team} 的机器时会再次添加它。`,
  page: {
    savedTitle: '已保存的 Cloud 机器',
    savedDesc: '你手动保存的机器。使用其中一台不会更改默认设置。',
    useMachine: '使用机器',
    active: '在此窗口中使用',
    thisDevice: '此设备',
    thisDeviceDesc: '你当前正在使用的机器。它不会保存为连接。',
    signInDesc:
      '让 Hermes 登录 Nous（在提供商设置中，或运行 `hermes auth add nous`），该账户的所有机器都会显示在这里。'
  },
  errors: {
    account_deletion_pending: '你的 Nous 账户已安排删除。请在 Nous Portal 恢复账户后再启动机器。',
    agent_manage_forbidden: '你能看到这台机器，但无权启动它。请联系它的所有者或团队管理员。',
    agent_not_found: '这台机器已不在此团队中。请刷新列表。',
    busy: '这台机器正在进行另一项更改。请几秒后重试。',
    forbidden: '你的账户无权管理此团队的 Hermes Cloud 机器。请向团队管理员申请权限。',
    insufficient_balance: min =>
      min === null
        ? '你的余额不足，无法启动机器。请在 Nous Portal 充值后重试。'
        : `启动机器需要至少 ${usd('zh', min)} 的余额。请在 Nous Portal 充值后重试。`,
    insufficient_scope: '此登录无法启动机器。请重新登录 Nous（“提供商”设置，或 `hermes auth add nous`）后重试。',
    internal_error: 'Hermes Cloud 出错了。请重试。',
    invalid_agent_id: 'Hermes Cloud 无法识别这台机器。请刷新列表。',
    migration_in_progress: '这台机器正在迁移。请几分钟后重试。',
    not_connectable: '这台机器尚未准备好连接。待其启动完成后再刷新列表。',
    not_startable: '这台机器在当前状态下无法启动。请刷新列表查看其状态。',
    org_access_denied: '你已无权访问此团队。请用属于该团队的账户重新登录 Nous。',
    org_not_found: '此团队在 Hermes Cloud 上已不存在。',
    org_selection_required: '此登录未绑定到单个团队。请重新登录 Nous 并选择一个团队。',
    owner_left_team: '这台机器的所有者已离开团队，因此无法启动。请联系团队管理员。',
    portal_error: 'Nous Portal 启动这台机器时出错。请重试。',
    portal_signin_required: '你的 Nous 登录已过期。请重新登录（“提供商”设置，或 `hermes auth add nous`）。',
    portal_unreachable: '无法连接 Nous Portal。请检查网络连接后重试。',
    rate_limited: '对 Hermes Cloud 的请求过多。请稍候再试。',
    temporarily_unavailable: 'Hermes Cloud 暂时不可用。请稍后再试。',
    unknown: '出了点问题。请重试。',
    unknown_account: '这台机器属于 Hermes 已不再登录的 Nous 账户。请刷新列表。'
  }
}

const zhHant: CloudMachinesCopy = {
  title: 'Hermes Cloud',
  desc: '你的 Nous 帳戶在 Hermes Cloud 上執行的機器。每台機器準備就緒後，會連同其代理自動儲存在這裡。',
  editorSignedIn: '你的 Hermes Cloud 機器會自動儲存，並列在本頁的 Hermes Cloud 下。',
  accountProvider: '此 Hermes 自己的 Nous 登入',
  accountMenu: team => `帳戶選項：${team}`,
  refresh: '重新整理',
  refreshFailed: '無法重新整理 Hermes Cloud 機器',
  providerSignOutHint: 'Hermes 使用這個帳戶呼叫模型。請在模型設定中登出。',
  loading: '正在載入 Hermes Cloud 機器',
  loadFailed: '無法讀取你的 Hermes Cloud 帳戶。',
  tooOld: '此 Hermes 版本過舊，無法列出你的 Cloud 機器。更新後即可在這裡看到它們。',
  noGateway: 'Hermes Cloud 需要這台電腦上正在執行的 Hermes，但它沒有回應。',
  retry: '重試',
  noMachines: '這個團隊還沒有機器。',
  listStale: error => `無法重新整理（${error}）。正在顯示上次的清單。`,
  status: { running: '執行中', sleeping: '休眠中', starting: '啟動中', stopped: '已停止', error: '錯誤' },
  health: { degraded: '效能下降', unhealthy: '異常' },
  saved: '已儲存',
  missing: '已不在此團隊中',
  start: '啟動',
  startFailed: '無法啟動機器',
  disconnect: '中斷連線',
  disconnected: '已中斷連線',
  disconnectFailed: '無法中斷機器連線',
  disconnectConfirmTitle: '中斷機器連線',
  disconnectConfirmDesc: (label, active) =>
    active
      ? `「${label}」將從此應用程式中斷連線，此視窗將切換回此裝置。Hermes 不會自動重新加入它，你可以隨時在此重新連線。你的 Nous 帳戶仍會保持登入狀態。`
      : `「${label}」將從此應用程式中斷連線。Hermes 不會自動重新加入它，你可以隨時在此重新連線。你的 Nous 帳戶仍會保持登入狀態。`,
  disconnectHandSavedDesc: (label, active) =>
    active
      ? `「${label}」將從此應用程式中移除，此視窗將切換回此裝置。你的 Nous 帳戶仍會保持登入狀態。`
      : `「${label}」將從此應用程式中移除。你的 Nous 帳戶仍會保持登入狀態。`,
  reconnect: '重新連線',
  reconnectFailed: '無法重新連線機器',
  signInAgain: '重新登入',
  scopeRequiredHint:
    '此登入早於 Hermes Cloud 存取權限。請重新登入 Nous（在提供者設定中，或執行 `hermes auth add nous`），以便用此帳戶開啟機器。',
  signInNous: '登入 Nous',
  waking: label => `正在喚醒 ${label}… 最多可能需要一分鐘。`,
  rowTeam: team => `Hermes Cloud · ${team}`,
  removeAutoDesc: (label, team) =>
    `「${label}」將從此應用程式中斷連線，Hermes 在列出 ${team} 的機器時不會自動重新加入它。你可以隨時在 Hermes Cloud 中重新連線。`,
  removeAutoLegacyDesc: (label, team) => `「${label}」會從此應用程式中移除，但 Hermes 下次列出 ${team} 的機器時會再次加入。`,
  page: {
    savedTitle: '已儲存的 Cloud 機器',
    savedDesc: '你手動儲存的機器。使用其中一台不會變更預設設定。',
    useMachine: '使用機器',
    active: '在此視窗中使用',
    thisDevice: '此裝置',
    thisDeviceDesc: '你目前正在使用的機器。它不會儲存為連線。',
    signInDesc:
      '讓 Hermes 登入 Nous（在提供者設定中，或執行 `hermes auth add nous`），該帳戶的所有機器都會顯示在這裡。'
  },
  errors: {
    account_deletion_pending: '你的 Nous 帳戶已排定刪除。請在 Nous Portal 還原帳戶後再啟動機器。',
    agent_manage_forbidden: '你看得到這台機器，但無權啟動它。請聯絡它的擁有者或團隊管理員。',
    agent_not_found: '這台機器已不在此團隊中。請重新整理清單。',
    busy: '這台機器正在進行另一項變更。請幾秒後重試。',
    forbidden: '你的帳戶無權管理此團隊的 Hermes Cloud 機器。請向團隊管理員申請權限。',
    insufficient_balance: min =>
      min === null
        ? '你的餘額不足，無法啟動機器。請在 Nous Portal 儲值後重試。'
        : `啟動機器需要至少 ${usd('zh-hant', min)} 的餘額。請在 Nous Portal 儲值後重試。`,
    insufficient_scope: '此登入無法啟動機器。請重新登入 Nous（「供應商」設定，或 `hermes auth add nous`）後重試。',
    internal_error: 'Hermes Cloud 發生錯誤。請重試。',
    invalid_agent_id: 'Hermes Cloud 無法辨識這台機器。請重新整理清單。',
    migration_in_progress: '這台機器正在搬移。請幾分鐘後重試。',
    not_connectable: '這台機器尚未準備好連線。待其啟動完成後再重新整理清單。',
    not_startable: '這台機器在目前狀態下無法啟動。請重新整理清單查看其狀態。',
    org_access_denied: '你已無權存取此團隊。請用屬於該團隊的帳戶重新登入 Nous。',
    org_not_found: '此團隊在 Hermes Cloud 上已不存在。',
    org_selection_required: '此登入未綁定到單一團隊。請重新登入 Nous 並選擇一個團隊。',
    owner_left_team: '這台機器的擁有者已離開團隊，因此無法啟動。請聯絡團隊管理員。',
    portal_error: 'Nous Portal 啟動這台機器時發生錯誤。請重試。',
    portal_signin_required: '你的 Nous 登入已過期。請重新登入（「供應商」設定，或 `hermes auth add nous`）。',
    portal_unreachable: '無法連線到 Nous Portal。請檢查網路連線後重試。',
    rate_limited: '對 Hermes Cloud 的請求過多。請稍候再試。',
    temporarily_unavailable: 'Hermes Cloud 暫時無法使用。請稍後再試。',
    unknown: '發生了問題。請重試。',
    unknown_account: '這台機器屬於 Hermes 已不再登入的 Nous 帳戶。請重新整理清單。'
  }
}

const ru: CloudMachinesCopy = {
  title: 'Hermes Cloud',
  desc: 'Машины, которые ваш аккаунт Nous запускает в Hermes Cloud. Каждая сохраняется здесь вместе со своими агентами, как только будет готова.',
  editorSignedIn:
    'Ваши машины Hermes Cloud сохраняются автоматически и показаны в разделе Hermes Cloud на этой странице.',
  accountProvider: 'Собственный вход Nous этого Hermes',
  accountMenu: team => `Параметры аккаунта: ${team}`,
  refresh: 'Обновить',
  refreshFailed: 'Не удалось обновить машины Hermes Cloud',
  providerSignOutHint: 'Hermes использует этот аккаунт для моделей. Выйти из него можно в настройках модели.',
  loading: 'Загрузка машин Hermes Cloud',
  loadFailed: 'Не удалось прочитать ваши аккаунты Hermes Cloud.',
  tooOld: 'Эта версия Hermes слишком старая, чтобы показать ваши машины Cloud. Обновите её, чтобы увидеть их здесь.',
  noGateway: 'Для Hermes Cloud нужен запущенный Hermes на этом компьютере, но он не ответил.',
  retry: 'Повторить',
  noMachines: 'В этой команде пока нет машин.',
  listStale: error => `Не удалось обновить (${error}). Показан последний список.`,
  status: { running: 'Работает', sleeping: 'Спит', starting: 'Запускается', stopped: 'Остановлена', error: 'Ошибка' },
  health: { degraded: 'Сбои', unhealthy: 'Неисправна' },
  saved: 'Сохранена',
  missing: 'Больше не в этой команде',
  start: 'Запустить',
  startFailed: 'Не удалось запустить машину',
  disconnect: 'Отключить',
  disconnected: 'Отключена',
  disconnectFailed: 'Не удалось отключить машину',
  disconnectConfirmTitle: 'Отключить машину',
  disconnectConfirmDesc: (label, active) =>
    active
      ? `«${label}» будет отключена от приложения, а это окно переключится обратно на Это устройство. Hermes не добавит её снова автоматически, и вы сможете подключить её обратно в любой момент. Ваш аккаунт Nous останется в системе.`
      : `«${label}» будет отключена от приложения. Hermes не добавит её снова автоматически, и вы сможете подключить её обратно в любой момент. Ваш аккаунт Nous останется в системе.`,
  disconnectHandSavedDesc: (label, active) =>
    active
      ? `«${label}» будет удалена из приложения, а это окно переключится обратно на Это устройство. Ваш аккаунт Nous останется в системе.`
      : `«${label}» будет удалена из приложения. Ваш аккаунт Nous останется в системе.`,
  reconnect: 'Подключить снова',
  reconnectFailed: 'Не удалось подключить машину снова',
  signInAgain: 'Войти снова',
  scopeRequiredHint:
    'Этот вход сделан до появления доступа к Hermes Cloud. Войдите в Nous снова (настройки провайдеров или `hermes auth add nous`), чтобы открывать машины с этого аккаунта.',
  signInNous: 'Войти в Nous',
  waking: label => `Пробуждаем ${label}… это может занять до минуты.`,
  rowTeam: team => `Hermes Cloud · ${team}`,
  removeAutoDesc: (label, team) =>
    `«${label}» будет отключена от приложения, и Hermes не добавит её автоматически при обновлении списка машин ${team}. Вы сможете подключить её снова в разделе Hermes Cloud в любой момент.`,
  removeAutoLegacyDesc: (label, team) =>
    `«${label}» будет удалена из приложения, но Hermes снова добавит её, когда в следующий раз получит список машин ${team}.`,
  page: {
    savedTitle: 'Сохранённые машины Cloud',
    savedDesc: 'Машины, которые вы сохранили вручную. Используйте любую, не меняя основную.',
    useMachine: 'Использовать машину',
    active: 'Активна в этом окне',
    thisDevice: 'Это устройство',
    thisDeviceDesc: 'Машина, которой вы пользуетесь сейчас. Она не сохраняется как подключение.',
    signInDesc:
      'Войдите в Nous в Hermes (настройки провайдеров или `hermes auth add nous`), и здесь появятся все машины этого аккаунта.'
  },
  errors: {
    account_deletion_pending:
      'Ваш аккаунт Nous запланирован к удалению. Восстановите его в Nous Portal, чтобы запускать машины.',
    agent_manage_forbidden:
      'Вы видите эту машину, но не можете её запустить. Обратитесь к её владельцу или администратору команды.',
    agent_not_found: 'Этой машины больше нет в команде. Обновите список.',
    busy: 'Машина занята другим изменением. Попробуйте снова через несколько секунд.',
    forbidden:
      'Ваш аккаунт не может управлять машинами Hermes Cloud в этой команде. Попросите доступ у администратора команды.',
    insufficient_balance: min =>
      min === null
        ? 'Недостаточно средств для запуска машины. Пополните баланс в Nous Portal и попробуйте снова.'
        : `Для запуска машины нужен баланс не меньше ${usd('ru', min)}. Пополните баланс в Nous Portal и попробуйте снова.`,
    insufficient_scope:
      'Этот вход не позволяет запускать машины. Войдите в Nous заново (настройки «Провайдеры» или `hermes auth add nous`) и попробуйте снова.',
    internal_error: 'В Hermes Cloud произошла ошибка. Попробуйте снова.',
    invalid_agent_id: 'Hermes Cloud не знает эту машину. Обновите список.',
    migration_in_progress: 'Машина переносится. Попробуйте снова через несколько минут.',
    not_connectable: 'Эта машина ещё не готова к подключению. Обновите список, когда она завершит запуск.',
    not_startable: 'Машину нельзя запустить в её текущем состоянии. Обновите список, чтобы увидеть её состояние.',
    org_access_denied: 'У вас больше нет доступа к этой команде. Войдите в Nous заново с аккаунтом из неё.',
    org_not_found: 'Этой команды больше нет в Hermes Cloud.',
    org_selection_required: 'Этот вход не привязан к одной команде. Войдите в Nous заново и выберите команду.',
    owner_left_team:
      'Владелец машины покинул команду, поэтому её нельзя запустить. Обратитесь к администратору команды.',
    portal_error: 'Nous Portal выдал ошибку при запуске машины. Попробуйте снова.',
    portal_signin_required:
      'Срок входа в Nous истёк. Войдите заново (настройки «Провайдеры» или `hermes auth add nous`).',
    portal_unreachable: 'Не удалось связаться с Nous Portal. Проверьте подключение и попробуйте снова.',
    rate_limited: 'Слишком много запросов к Hermes Cloud. Подождите немного и попробуйте снова.',
    temporarily_unavailable: 'Hermes Cloud временно недоступен. Попробуйте через минуту.',
    unknown: 'Что-то пошло не так. Попробуйте снова.',
    unknown_account: 'Машина принадлежит аккаунту Nous, в котором Hermes больше не авторизован. Обновите список.'
  }
}

const ar: CloudMachinesCopy = {
  title: 'Hermes Cloud',
  desc: 'الأجهزة التي يشغّلها حساب Nous الخاص بك على Hermes Cloud. يُحفظ كل جهاز هنا مع وكلائه بمجرد أن يصبح جاهزًا.',
  editorSignedIn: 'تُحفظ أجهزة Hermes Cloud تلقائيًا وتظهر تحت Hermes Cloud في هذه الصفحة.',
  accountProvider: 'تسجيل دخول Nous الخاص بـ Hermes هذا',
  accountMenu: team => `خيارات الحساب: ${team}`,
  refresh: 'تحديث',
  refreshFailed: 'تعذّر تحديث أجهزة Hermes Cloud',
  providerSignOutHint: 'يستخدم Hermes هذا الحساب للنماذج. سجّل الخروج منه من إعدادات النموذج.',
  loading: 'جارٍ تحميل أجهزة Hermes Cloud',
  loadFailed: 'تعذّرت قراءة حسابات Hermes Cloud الخاصة بك.',
  tooOld: 'إصدار Hermes هذا أقدم من أن يعرض أجهزة Cloud الخاصة بك. حدّثه لتراها هنا.',
  noGateway: 'يحتاج Hermes Cloud إلى تشغيل Hermes على هذا الكمبيوتر، ولم يستجب.',
  retry: 'إعادة المحاولة',
  noMachines: 'لا توجد أجهزة في هذا الفريق بعد.',
  listStale: error => `تعذّر التحديث (${error}). تُعرض آخر قائمة.`,
  status: { running: 'قيد التشغيل', sleeping: 'في وضع السكون', starting: 'قيد البدء', stopped: 'متوقف', error: 'خطأ' },
  health: { degraded: 'أداء منخفض', unhealthy: 'غير سليم' },
  saved: 'محفوظ',
  missing: 'لم يعد في هذا الفريق',
  start: 'تشغيل',
  startFailed: 'تعذّر تشغيل الجهاز',
  disconnect: 'قطع الاتصال',
  disconnected: 'غير متصل',
  disconnectFailed: 'تعذّر قطع الاتصال بالجهاز',
  disconnectConfirmTitle: 'قطع الاتصال بالجهاز',
  disconnectConfirmDesc: (label, active) =>
    active
      ? `سيُقطع اتصال «${label}» بهذا التطبيق وستعود هذه النافذة إلى هذا الجهاز. لن يعيد Hermes إضافته تلقائيًا، ويمكنك إعادة الاتصال به هنا في أي وقت. سيبقى حساب Nous الخاص بك مسجّل الدخول.`
      : `سيُقطع اتصال «${label}» بهذا التطبيق. لن يعيد Hermes إضافته تلقائيًا، ويمكنك إعادة الاتصال به هنا في أي وقت. سيبقى حساب Nous الخاص بك مسجّل الدخول.`,
  disconnectHandSavedDesc: (label, active) =>
    active
      ? `سيُزال «${label}» من هذا التطبيق وستعود هذه النافذة إلى هذا الجهاز. سيبقى حساب Nous الخاص بك مسجّل الدخول.`
      : `سيُزال «${label}» من هذا التطبيق. سيبقى حساب Nous الخاص بك مسجّل الدخول.`,
  reconnect: 'إعادة الاتصال',
  reconnectFailed: 'تعذّرت إعادة الاتصال بالجهاز',
  signInAgain: 'تسجيل الدخول مجددًا',
  scopeRequiredHint:
    'تسجيل الدخول هذا أقدم من صلاحية الوصول إلى Hermes Cloud. سجّل الدخول إلى Nous مجددًا (من إعدادات المزوّدين، أو `hermes auth add nous`) لفتح الأجهزة من هذا الحساب.',
  signInNous: 'تسجيل الدخول إلى Nous',
  waking: label => `جارٍ إيقاظ ${label}… قد يستغرق ذلك حتى دقيقة.`,
  rowTeam: team => `Hermes Cloud · ${team}`,
  removeAutoDesc: (label, team) =>
    `سيُقطع اتصال «${label}» بهذا التطبيق ولن يعيد Hermes إضافته تلقائيًا عند سرد أجهزة ${team}. يمكنك إعادة الاتصال به من Hermes Cloud في أي وقت.`,
  removeAutoLegacyDesc: (label, team) =>
    `سيُزال «${label}» من هذا التطبيق، لكن Hermes يعيد إضافته في المرة التالية التي يسرد فيها أجهزة ${team}.`,
  page: {
    savedTitle: 'أجهزة Cloud المحفوظة',
    savedDesc: 'الأجهزة التي حفظتها بنفسك. استخدم أيًّا منها دون تغيير الافتراضي.',
    useMachine: 'استخدام الجهاز',
    active: 'نشط في هذه النافذة',
    thisDevice: 'هذا الجهاز',
    thisDeviceDesc: 'الجهاز الذي تستخدمه الآن. لا يُحفظ كاتصال.',
    signInDesc:
      'سجّل دخول Hermes إلى Nous (من إعدادات المزوّدين، أو `hermes auth add nous`) وستظهر هنا كل أجهزة ذلك الحساب.'
  },
  errors: {
    account_deletion_pending: 'حساب Nous الخاص بك مجدول للحذف. استعده من Nous Portal لتشغيل الأجهزة.',
    agent_manage_forbidden: 'يمكنك رؤية هذا الجهاز لكن لا يمكنك تشغيله. اطلب ذلك من مالكه أو من مسؤول الفريق.',
    agent_not_found: 'لم يعد هذا الجهاز ضمن هذا الفريق. حدّث القائمة.',
    busy: 'هذا الجهاز مشغول بتغيير آخر. حاول مجددًا بعد بضع ثوانٍ.',
    forbidden: 'لا يمكن لحسابك إدارة أجهزة Hermes Cloud في هذا الفريق. اطلب الوصول من مسؤول الفريق.',
    insufficient_balance: min =>
      min === null
        ? 'رصيدك غير كافٍ لتشغيل جهاز. أضف رصيدًا من Nous Portal ثم حاول مجددًا.'
        : `يتطلب تشغيل جهاز رصيدًا لا يقل عن ${usd('ar', min)}. أضف رصيدًا من Nous Portal ثم حاول مجددًا.`,
    insufficient_scope:
      'لا يمكن لتسجيل الدخول هذا تشغيل الأجهزة. سجّل الدخول إلى Nous مجددًا (إعدادات المزوّدين، أو `hermes auth add nous`) ثم حاول مجددًا.',
    internal_error: 'حدث خطأ في Hermes Cloud. حاول مجددًا.',
    invalid_agent_id: 'لا يعرف Hermes Cloud هذا الجهاز. حدّث القائمة.',
    migration_in_progress: 'يجري نقل هذا الجهاز. حاول مجددًا بعد بضع دقائق.',
    not_connectable: 'هذا الجهاز ليس جاهزًا للاتصال بعد. حدّث القائمة بعد انتهاء تشغيله.',
    not_startable: 'لا يمكن تشغيل هذا الجهاز في حالته الحالية. حدّث القائمة لمعرفة حالته.',
    org_access_denied: 'لم يعد لديك وصول إلى هذا الفريق. سجّل الدخول إلى Nous مجددًا بحساب ينتمي إليه.',
    org_not_found: 'لم يعد هذا الفريق موجودًا في Hermes Cloud.',
    org_selection_required: 'تسجيل الدخول هذا غير مرتبط بفريق واحد. سجّل الدخول إلى Nous مجددًا واختر فريقًا.',
    owner_left_team: 'غادر مالك هذا الجهاز الفريق، لذا لا يمكن تشغيله. اسأل مسؤول الفريق.',
    portal_error: 'حدث خطأ في Nous Portal أثناء تشغيل هذا الجهاز. حاول مجددًا.',
    portal_signin_required:
      'انتهت صلاحية تسجيل دخولك إلى Nous. سجّل الدخول مجددًا (إعدادات المزوّدين، أو `hermes auth add nous`).',
    portal_unreachable: 'تعذّر الوصول إلى Nous Portal. تحقق من اتصالك ثم حاول مجددًا.',
    rate_limited: 'طلبات كثيرة جدًا إلى Hermes Cloud. انتظر قليلًا ثم حاول مجددًا.',
    temporarily_unavailable: 'Hermes Cloud غير متاح مؤقتًا. حاول بعد قليل.',
    unknown: 'حدث خطأ ما. حاول مجددًا.',
    unknown_account: 'ينتمي هذا الجهاز إلى حساب Nous لم يعد Hermes مسجّل الدخول إليه. حدّث القائمة.'
  }
}

const ptBR: CloudMachinesCopy = {
  title: 'Hermes Cloud',
  desc: 'Máquinas que a sua conta Nous executa no Hermes Cloud. Cada uma é salva aqui, com os seus agentes, assim que fica pronta.',
  editorSignedIn:
    'As suas máquinas do Hermes Cloud são salvas automaticamente e listadas em Hermes Cloud nesta página.',
  accountProvider: 'O próprio login Nous deste Hermes',
  accountMenu: team => `Opções da conta: ${team}`,
  refresh: 'Atualizar',
  refreshFailed: 'Não foi possível atualizar as máquinas do Hermes Cloud',
  providerSignOutHint: 'Esta é a conta que o Hermes usa para modelos. Encerre a sessão dela nas configurações de Modelo.',
  loading: 'Carregando as máquinas do Hermes Cloud',
  loadFailed: 'Não foi possível ler as suas contas do Hermes Cloud.',
  tooOld: 'Este Hermes é antigo demais para listar as suas máquinas do Cloud. Atualize-o para vê-las aqui.',
  noGateway: 'O Hermes Cloud precisa do Hermes deste computador em execução, e ele não respondeu.',
  retry: 'Tentar novamente',
  noMachines: 'Ainda não há máquinas nesta equipe.',
  listStale: error => `Não foi possível atualizar (${error}). Mostrando a última lista.`,
  status: { running: 'Em execução', sleeping: 'Em repouso', starting: 'Iniciando', stopped: 'Parada', error: 'Erro' },
  health: { degraded: 'Degradada', unhealthy: 'Com falhas' },
  saved: 'Salva',
  missing: 'Não está mais nesta equipe',
  start: 'Iniciar',
  startFailed: 'Não foi possível iniciar a máquina',
  disconnect: 'Desconectar',
  disconnected: 'Desconectada',
  disconnectFailed: 'Não foi possível desconectar a máquina',
  disconnectConfirmTitle: 'Desconectar máquina',
  disconnectConfirmDesc: (label, active) =>
    active
      ? `“${label}” será desconectada deste app e esta janela voltará para Este dispositivo. O Hermes não a adicionará de volta automaticamente, e você poderá reconectá-la aqui a qualquer momento. A sua conta Nous permanece conectada.`
      : `“${label}” será desconectada deste app. O Hermes não a adicionará de volta automaticamente, e você poderá reconectá-la aqui a qualquer momento. A sua conta Nous permanece conectada.`,
  disconnectHandSavedDesc: (label, active) =>
    active
      ? `“${label}” será removida deste app e esta janela voltará para Este dispositivo. A sua conta Nous permanece conectada.`
      : `“${label}” será removida deste app. A sua conta Nous permanece conectada.`,
  reconnect: 'Reconectar',
  reconnectFailed: 'Não foi possível reconectar a máquina',
  signInAgain: 'Entrar novamente',
  scopeRequiredHint:
    'Este login é anterior ao acesso ao Hermes Cloud. Entre no Nous novamente (configurações de Provedores, ou `hermes auth add nous`) para abrir máquinas desta conta.',
  signInNous: 'Entrar no Nous',
  waking: label => `Despertando ${label}… isso pode levar até um minuto.`,
  rowTeam: team => `Hermes Cloud · ${team}`,
  removeAutoDesc: (label, team) =>
    `“${label}” será desconectada deste app e o Hermes não a adicionará de volta automaticamente ao listar as máquinas de ${team}. Você pode reconectá-la no Hermes Cloud a qualquer momento.`,
  removeAutoLegacyDesc: (label, team) =>
    `“${label}” é removida deste app, mas o Hermes a adiciona de volta na próxima vez que listar as máquinas de ${team}.`,
  page: {
    savedTitle: 'Máquinas do Cloud salvas',
    savedDesc: 'Máquinas que você salvou manualmente. Use uma sem alterar a sua padrão.',
    useMachine: 'Usar máquina',
    active: 'Ativa nesta janela',
    thisDevice: 'Este dispositivo',
    thisDeviceDesc: 'A máquina que você está usando agora. Ela não é salva como uma conexão.',
    signInDesc:
      'Faça o Hermes entrar no Nous (configurações de Provedores, ou `hermes auth add nous`) e toda máquina dessa conta aparece aqui.'
  },
  errors: {
    account_deletion_pending:
      'A sua conta Nous está programada para exclusão. Restaure-a no Nous Portal para iniciar máquinas.',
    agent_manage_forbidden:
      'Você pode ver esta máquina, mas não pode iniciá-la. Peça ao proprietário dela ou a um administrador da equipe.',
    agent_not_found: 'Esta máquina não está mais nesta equipe. Atualize a lista.',
    busy: 'Esta máquina está ocupada com outra alteração. Tente novamente em alguns segundos.',
    forbidden:
      'A sua conta não pode gerenciar as máquinas do Hermes Cloud nesta equipe. Peça acesso a um administrador da equipe.',
    insufficient_balance: min =>
      min === null
        ? 'O seu saldo é baixo demais para iniciar uma máquina. Adicione créditos no Nous Portal e tente novamente.'
        : `Iniciar uma máquina exige um saldo de pelo menos ${usd('pt', min)}. Adicione créditos no Nous Portal e tente novamente.`,
    insufficient_scope:
      'Este login não pode iniciar máquinas. Entre no Nous novamente (configurações de Provedores, ou `hermes auth add nous`) e tente novamente.',
    internal_error: 'O Hermes Cloud encontrou um erro. Tente novamente.',
    invalid_agent_id: 'O Hermes Cloud não conhece esta máquina. Atualize a lista.',
    migration_in_progress: 'Esta máquina está sendo movida. Tente novamente em alguns minutos.',
    not_connectable:
      'Esta máquina ainda não está pronta para conectar. Atualize a lista quando ela terminar de iniciar.',
    not_startable:
      'Esta máquina não pode ser iniciada no estado atual. Atualize a lista para ver como ela está.',
    org_access_denied:
      'Você não tem mais acesso a esta equipe. Entre no Nous novamente com uma conta que participe dela.',
    org_not_found: 'Esta equipe não existe mais no Hermes Cloud.',
    org_selection_required:
      'Este login não está vinculado a uma única equipe. Entre no Nous novamente e escolha uma equipe.',
    owner_left_team:
      'O proprietário desta máquina saiu da equipe, então ela não pode ser iniciada. Fale com um administrador da equipe.',
    portal_error: 'O Nous Portal encontrou um erro ao iniciar esta máquina. Tente novamente.',
    portal_signin_required:
      'O seu login no Nous expirou. Entre novamente (configurações de Provedores, ou `hermes auth add nous`).',
    portal_unreachable: 'Não foi possível acessar o Nous Portal. Verifique a sua conexão e tente novamente.',
    rate_limited: 'Muitas solicitações ao Hermes Cloud. Aguarde um instante e tente novamente.',
    temporarily_unavailable: 'O Hermes Cloud está temporariamente indisponível. Tente novamente em instantes.',
    unknown: 'Algo deu errado. Tente novamente.',
    unknown_account:
      'Esta máquina pertence a uma conta do Nous na qual o Hermes não está mais conectado. Atualize a lista.'
  }
}

const COPY: Record<BundledLocale, CloudMachinesCopy> = { en, de, es, fr, ja, zh, 'zh-hant': zhHant, ru, ar, 'pt-br': ptBR }

export const cloudMachinesCopy = redesignCopy('cloudMachines', COPY)

export function useCloudMachinesCopy(): CloudMachinesCopy {
  return cloudMachinesCopy(useI18n().locale)
}
