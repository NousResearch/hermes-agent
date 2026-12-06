import { type BundledLocale, isBundledLocale, useI18n } from '@/i18n'

/** Copy for the Hermes Cloud machines surfaces (the Machines page's Hermes Cloud section, the add
 *  editor's Cloud tab, the create dialog, auto-saved rows). "Machine" is the Hermes Cloud product's
 *  own noun in both shells, so this lives beside the page copy rather than in the base catalog,
 *  where classic keeps "gateway" for a Hermes backend. */
export interface CloudMachinesCopy {
  title: string
  desc: string
  signIn: string
  signInHint: string
  signInFailed: string
  editorSignedIn: string
  accountProvider: string
  accountDesktop: string
  accountMenu: (team: string) => string
  refresh: string
  refreshFailed: string
  signOut: string
  signOutTitle: string
  signOutDesc: (team: string) => string
  signOutFailed: string
  providerSignOutHint: string
  loading: string
  loadFailed: string
  noGateway: string
  retry: string
  noMachines: string
  listStale: (error: string) => string
  status: { running: string; sleeping: string; starting: string; stopped: string; error: string }
  health: { degraded: string; unhealthy: string }
  saved: string
  missing: string
  start: string
  startFailed: string
  connect: string
  connectHint: string
  /** The install login predates the Cloud scope (`errorCode: cloud_scope_required`). */
  signInAgain: string
  scopeRequiredHint: string
  createMachine: string
  createNeedsPermission: string
  addAccount: string
  rowTeam: (team: string) => string
  removeAutoDesc: (label: string, team: string) => string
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
  /** The Nous device-code sign-in that adds an account. */
  device: {
    title: string
    desc: string
    starting: string
    waiting: string
    openPage: string
    copyCode: string
    codeCopied: string
    doneTitle: string
    doneDesc: (team: string) => string
    deniedTitle: string
    deniedDesc: string
    expiredTitle: string
    expiredDesc: string
    errorTitle: string
    errorDesc: string
    /** The gateway refused another sign-in (`too_many_sign_ins`): this person has three open. */
    tooManyDesc: string
    tryAgain: string
    cancel: string
    done: string
  }
  create: {
    title: string
    desc: (team: string) => string
    defaultName: (n: number) => string
    name: string
    size: string
    model: string
    specs: (vcpu: number, ramGb: number, diskGb: number) => string
    price: (running: string, stopped: string) => string
    included: string
    needsCredits: string
    noCapacity: string
    submit: string
    submitting: string
    cancel: string
    close: string
    optionsFailed: string
    balanceTitle: string
    balanceDesc: (min: null | string) => string
    addCredits: string
    capacityTitle: string
    capacityDesc: string
    waitlistDesc: string
    blocked: string
    provisioningTitle: (name: string) => string
    provisioningDesc: string
    slowTitle: string
    slowDesc: string
    keepWaiting: string
    readyTitle: string
    readyDesc: string
    done: string
    failedTitle: string
    machineFailed: string
    errors: {
      agent_limit_reached: string
      capacity_unavailable: string
      create_in_progress: string
      create_refused: string
      insufficient_balance: (min: null | string) => string
      insufficient_scope: string
      internal_error: string
      invalid_request: string
      rollout_capacity: string
      temporarily_unavailable: string
      unknown: string
    }
  }
}

const en: CloudMachinesCopy = {
  title: 'Hermes Cloud',
  desc: 'Machines your Nous account runs on Hermes Cloud. Each one is saved here, with its agents, as soon as it is ready.',
  signIn: 'Sign in to Hermes Cloud',
  signInHint: 'Signing in adds every machine in your Hermes Cloud team automatically.',
  signInFailed: 'Hermes Cloud sign-in failed',
  editorSignedIn: 'Your Hermes Cloud machines are saved automatically and listed under Hermes Cloud on this page.',
  accountProvider: "This Hermes's own Nous sign-in",
  accountDesktop: 'Added account',
  accountMenu: team => `Account options: ${team}`,
  refresh: 'Refresh',
  refreshFailed: 'Couldn’t refresh Hermes Cloud machines',
  signOut: 'Sign out',
  signOutTitle: 'Sign out of this account?',
  signOutDesc: team =>
    `The machines Hermes saved for ${team} are removed from this app. The machines keep running, and connections you saved by hand stay.`,
  signOutFailed: 'Couldn’t sign out',
  providerSignOutHint: 'This is the account Hermes uses for models. Sign it out from Model settings.',
  loading: 'Loading Hermes Cloud machines',
  loadFailed: 'Couldn’t read your Hermes Cloud accounts.',
  noGateway: 'Hermes Cloud needs a running Hermes: neither this computer’s nor the active connection’s answered.',
  retry: 'Try again',
  noMachines: 'No machines in this team yet.',
  listStale: error => `Couldn’t refresh (${error}). Showing the last list.`,
  status: { running: 'Running', sleeping: 'Sleeping', starting: 'Starting', stopped: 'Stopped', error: 'Error' },
  health: { degraded: 'Degraded', unhealthy: 'Unhealthy' },
  saved: 'Saved',
  missing: 'No longer in this team',
  start: 'Start',
  startFailed: 'Couldn’t start the machine',
  connect: 'Connect',
  connectHint: 'Sign in once more in your browser to connect this team’s machines.',
  signInAgain: 'Sign in again',
  scopeRequiredHint: 'Sign in again to open and create machines from this account.',
  createMachine: 'Create machine',
  createNeedsPermission: 'Creating machines needs one more browser sign-in. Choose Connect on this account.',
  addAccount: 'Add another account',
  rowTeam: team => `Hermes Cloud · ${team}`,
  removeAutoDesc: (label, team) =>
    `“${label}” is removed from this app, but Hermes adds it back the next time it lists ${team}’s machines. To keep it away, sign out of that account under Hermes Cloud.`,
  page: {
    savedTitle: 'Saved Cloud machines',
    savedDesc: 'Machines you saved by hand. Use one without changing your default.',
    useMachine: 'Use machine',
    active: 'Active in this window',
    thisDevice: 'This device',
    thisDeviceDesc: 'The machine you are using right now. It is not saved as a connection.',
    signInDesc: 'Sign in to Hermes Cloud to discover the machines on your account.'
  },
  device: {
    title: 'Sign in to Hermes Cloud',
    desc: 'Open the sign-in page in any browser and check that it shows this code.',
    starting: 'Getting a code…',
    waiting: 'Waiting for you to approve…',
    openPage: 'Open sign-in page',
    copyCode: 'Copy code',
    codeCopied: 'Code copied',
    doneTitle: 'Signed in',
    doneDesc: team => `${team} is added. Its machines are saved automatically.`,
    deniedTitle: 'Sign-in was declined',
    deniedDesc: 'Nothing was added. Try again to add the account.',
    expiredTitle: 'The code expired',
    expiredDesc: 'Codes last a few minutes. Get a new one to try again.',
    errorTitle: 'Couldn’t sign in',
    errorDesc: 'Something went wrong. Try again.',
    tooManyDesc: 'Three sign-ins are already open. Finish or close one, then try again.',
    tryAgain: 'Try again',
    cancel: 'Cancel',
    done: 'Done'
  },
  create: {
    title: 'Create a machine',
    desc: team => `A new Hermes Cloud machine for ${team}.`,
    defaultName: n => `Hermes ${n}`,
    name: 'Name',
    size: 'Size',
    model: 'Model',
    specs: (vcpu, ram, disk) => `${vcpu} vCPU · ${ram} GB RAM · ${disk} GB disk`,
    price: (running, stopped) => `${running}/day running · ${stopped}/day stopped`,
    included: 'Included in your plan',
    needsCredits: 'Needs more credits',
    noCapacity: 'No capacity right now',
    submit: 'Create machine',
    submitting: 'Creating…',
    cancel: 'Cancel',
    close: 'Close',
    optionsFailed: 'Couldn’t load the machine options.',
    balanceTitle: 'Add credits to create a machine',
    balanceDesc: min =>
      min ? `Creating a machine needs a balance of at least ${min}.` : 'Your balance is too low to create a machine.',
    addCredits: 'Add credits',
    capacityTitle: 'Hermes Cloud is at capacity',
    capacityDesc: 'New machines are paused while Hermes Cloud adds capacity. Try again later.',
    waitlistDesc: 'You’re on the waitlist. You can create a machine as soon as a place opens.',
    blocked: 'This account can’t create a machine right now.',
    provisioningTitle: name => `Setting up ${name}`,
    provisioningDesc: 'This usually takes a few minutes. You can close this; the machine keeps starting.',
    slowTitle: 'This is taking longer than usual',
    slowDesc:
      'The machine is still starting. Keep waiting, or close this and it appears in your list when it is ready.',
    keepWaiting: 'Keep waiting',
    readyTitle: 'Your machine is ready',
    readyDesc: 'Its agents appear in the sidebar.',
    done: 'Done',
    failedTitle: 'Couldn’t create the machine',
    machineFailed: 'The machine failed to start. Check it on Hermes Cloud, or create another.',
    errors: {
      agent_limit_reached:
        'This team has reached its machine limit. Remove a machine on Hermes Cloud or change your plan.',
      capacity_unavailable: 'There is no capacity for this size right now. Pick another size or try again later.',
      create_in_progress: 'A machine is already being created for this team. Wait for it to finish.',
      create_refused: 'Hermes Cloud refused to create this machine.',
      insufficient_balance: min =>
        min
          ? `Creating a machine needs a balance of at least ${min}. Add credits, then try again.`
          : 'Your balance is too low. Add credits, then try again.',
      insufficient_scope: 'This sign-in can’t create machines. Choose Connect on the account to allow it.',
      internal_error: 'Hermes Cloud hit an error. Try again.',
      invalid_request: 'Check the name and options, then try again.',
      rollout_capacity: 'New machines are paused while Hermes Cloud adds capacity. Try again later.',
      temporarily_unavailable: 'Hermes Cloud is temporarily unavailable. Try again in a moment.',
      unknown: 'Something went wrong. Try again.'
    }
  }
}

const de: CloudMachinesCopy = {
  title: 'Hermes Cloud',
  desc: 'Maschinen, die dein Nous-Konto in Hermes Cloud betreibt. Jede wird hier mit ihren Agenten gespeichert, sobald sie bereit ist.',
  signIn: 'Bei Hermes Cloud anmelden',
  signInHint: 'Nach der Anmeldung wird jede Maschine deines Hermes-Cloud-Teams automatisch hinzugefügt.',
  signInFailed: 'Anmeldung bei Hermes Cloud fehlgeschlagen',
  editorSignedIn:
    'Deine Hermes-Cloud-Maschinen werden automatisch gespeichert und auf dieser Seite unter Hermes Cloud aufgeführt.',
  accountProvider: 'Die eigene Nous-Anmeldung dieses Hermes',
  accountDesktop: 'Hinzugefügtes Konto',
  accountMenu: team => `Kontooptionen: ${team}`,
  refresh: 'Aktualisieren',
  refreshFailed: 'Hermes-Cloud-Maschinen konnten nicht aktualisiert werden',
  signOut: 'Abmelden',
  signOutTitle: 'Von diesem Konto abmelden?',
  signOutDesc: team =>
    `Die Maschinen, die Hermes für ${team} gespeichert hat, werden aus dieser App entfernt. Die Maschinen laufen weiter, und von Hand gespeicherte Verbindungen bleiben.`,
  signOutFailed: 'Abmelden fehlgeschlagen',
  providerSignOutHint: 'Dieses Konto nutzt Hermes für Modelle. Melde es in den Modelleinstellungen ab.',
  loading: 'Hermes-Cloud-Maschinen werden geladen',
  loadFailed: 'Deine Hermes-Cloud-Konten konnten nicht gelesen werden.',
  noGateway:
    'Hermes Cloud braucht ein laufendes Hermes: Weder das dieses Computers noch das der aktiven Verbindung hat geantwortet.',
  retry: 'Erneut versuchen',
  noMachines: 'Noch keine Maschinen in diesem Team.',
  listStale: error => `Aktualisierung fehlgeschlagen (${error}). Die letzte Liste wird angezeigt.`,
  status: { running: 'Läuft', sleeping: 'Ruht', starting: 'Startet', stopped: 'Gestoppt', error: 'Fehler' },
  health: { degraded: 'Eingeschränkt', unhealthy: 'Gestört' },
  saved: 'Gespeichert',
  missing: 'Nicht mehr in diesem Team',
  start: 'Starten',
  startFailed: 'Die Maschine konnte nicht gestartet werden',
  connect: 'Verbinden',
  connectHint: 'Melde dich noch einmal im Browser an, um die Maschinen dieses Teams zu verbinden.',
  signInAgain: 'Erneut anmelden',
  scopeRequiredHint: 'Melde dich erneut an, um Maschinen mit diesem Konto zu öffnen und zu erstellen.',
  createMachine: 'Maschine erstellen',
  createNeedsPermission:
    'Zum Erstellen von Maschinen ist eine weitere Anmeldung im Browser nötig. Wähle bei diesem Konto Verbinden.',
  addAccount: 'Weiteres Konto hinzufügen',
  rowTeam: team => `Hermes Cloud · ${team}`,
  removeAutoDesc: (label, team) =>
    `„${label}“ wird aus dieser App entfernt, aber Hermes fügt es wieder hinzu, wenn es das nächste Mal die Maschinen von ${team} abruft. Damit es wegbleibt, melde dich unter Hermes Cloud von diesem Konto ab.`,
  page: {
    savedTitle: 'Gespeicherte Cloud-Maschinen',
    savedDesc: 'Maschinen, die du selbst gespeichert hast. Nutze eine, ohne deinen Standard zu ändern.',
    useMachine: 'Maschine nutzen',
    active: 'In diesem Fenster aktiv',
    thisDevice: 'Dieses Gerät',
    thisDeviceDesc: 'Die Maschine, die du gerade nutzt. Sie wird nicht als Verbindung gespeichert.',
    signInDesc: 'Melde dich bei Hermes Cloud an, um die Maschinen deines Kontos zu finden.'
  },
  device: {
    title: 'Bei Hermes Cloud anmelden',
    desc: 'Öffne die Anmeldeseite in einem beliebigen Browser und prüfe, dass sie diesen Code zeigt.',
    starting: 'Code wird abgerufen…',
    waiting: 'Warte auf deine Bestätigung…',
    openPage: 'Anmeldeseite öffnen',
    copyCode: 'Code kopieren',
    codeCopied: 'Code kopiert',
    doneTitle: 'Angemeldet',
    doneDesc: team => `${team} ist hinzugefügt. Seine Maschinen werden automatisch gespeichert.`,
    deniedTitle: 'Anmeldung abgelehnt',
    deniedDesc: 'Es wurde nichts hinzugefügt. Versuche es erneut, um das Konto hinzuzufügen.',
    expiredTitle: 'Der Code ist abgelaufen',
    expiredDesc: 'Codes gelten ein paar Minuten. Hol dir einen neuen, um es erneut zu versuchen.',
    errorTitle: 'Anmeldung fehlgeschlagen',
    errorDesc: 'Etwas ist schiefgelaufen. Versuche es erneut.',
    tooManyDesc:
      'Es sind bereits drei Anmeldungen offen. Schließe eine ab oder brich sie ab und versuche es dann erneut.',
    tryAgain: 'Erneut versuchen',
    cancel: 'Abbrechen',
    done: 'Fertig'
  },
  create: {
    title: 'Maschine erstellen',
    desc: team => `Eine neue Hermes-Cloud-Maschine für ${team}.`,
    defaultName: n => `Hermes ${n}`,
    name: 'Name',
    size: 'Größe',
    model: 'Modell',
    specs: (vcpu, ram, disk) => `${vcpu} vCPU · ${ram} GB RAM · ${disk} GB Speicher`,
    price: (running, stopped) => `${running}/Tag laufend · ${stopped}/Tag gestoppt`,
    included: 'In deinem Tarif enthalten',
    needsCredits: 'Mehr Guthaben nötig',
    noCapacity: 'Derzeit keine Kapazität',
    submit: 'Maschine erstellen',
    submitting: 'Wird erstellt…',
    cancel: 'Abbrechen',
    close: 'Schließen',
    optionsFailed: 'Die Optionen für Maschinen konnten nicht geladen werden.',
    balanceTitle: 'Guthaben aufladen, um eine Maschine zu erstellen',
    balanceDesc: min =>
      min
        ? `Für eine Maschine ist ein Guthaben von mindestens ${min} nötig.`
        : 'Dein Guthaben reicht nicht für eine Maschine.',
    addCredits: 'Guthaben aufladen',
    capacityTitle: 'Hermes Cloud ist ausgelastet',
    capacityDesc: 'Neue Maschinen sind pausiert, während Hermes Cloud Kapazität ausbaut. Versuche es später erneut.',
    waitlistDesc: 'Du stehst auf der Warteliste. Sobald ein Platz frei wird, kannst du eine Maschine erstellen.',
    blocked: 'Mit diesem Konto kann gerade keine Maschine erstellt werden.',
    provisioningTitle: name => `${name} wird eingerichtet`,
    provisioningDesc: 'Das dauert meist ein paar Minuten. Du kannst das hier schließen; die Maschine startet weiter.',
    slowTitle: 'Das dauert länger als üblich',
    slowDesc:
      'Die Maschine startet noch. Warte weiter oder schließe das hier; sie erscheint in deiner Liste, sobald sie bereit ist.',
    keepWaiting: 'Weiter warten',
    readyTitle: 'Deine Maschine ist bereit',
    readyDesc: 'Ihre Agenten erscheinen in der Seitenleiste.',
    done: 'Fertig',
    failedTitle: 'Die Maschine konnte nicht erstellt werden',
    machineFailed: 'Die Maschine konnte nicht starten. Prüfe sie in Hermes Cloud oder erstelle eine neue.',
    errors: {
      agent_limit_reached:
        'Dieses Team hat sein Maschinenlimit erreicht. Entferne eine Maschine in Hermes Cloud oder ändere deinen Tarif.',
      capacity_unavailable:
        'Für diese Größe gibt es gerade keine Kapazität. Wähle eine andere Größe oder versuche es später.',
      create_in_progress: 'Für dieses Team wird bereits eine Maschine erstellt. Warte, bis sie fertig ist.',
      create_refused: 'Hermes Cloud hat das Erstellen dieser Maschine abgelehnt.',
      insufficient_balance: min =>
        min
          ? `Für eine Maschine ist ein Guthaben von mindestens ${min} nötig. Lade Guthaben auf und versuche es erneut.`
          : 'Dein Guthaben reicht nicht. Lade Guthaben auf und versuche es erneut.',
      insufficient_scope:
        'Diese Anmeldung darf keine Maschinen erstellen. Wähle bei dem Konto Verbinden, um es zu erlauben.',
      internal_error: 'In Hermes Cloud ist ein Fehler aufgetreten. Versuche es erneut.',
      invalid_request: 'Prüfe Name und Optionen und versuche es erneut.',
      rollout_capacity:
        'Neue Maschinen sind pausiert, während Hermes Cloud Kapazität ausbaut. Versuche es später erneut.',
      temporarily_unavailable: 'Hermes Cloud ist vorübergehend nicht erreichbar. Versuche es gleich noch einmal.',
      unknown: 'Etwas ist schiefgelaufen. Versuche es erneut.'
    }
  }
}

const es: CloudMachinesCopy = {
  title: 'Hermes Cloud',
  desc: 'Las máquinas que tu cuenta de Nous ejecuta en Hermes Cloud. Cada una se guarda aquí, con sus agentes, en cuanto está lista.',
  signIn: 'Iniciar sesión en Hermes Cloud',
  signInHint: 'Al iniciar sesión se añaden automáticamente todas las máquinas de tu equipo de Hermes Cloud.',
  signInFailed: 'Falló el inicio de sesión en Hermes Cloud',
  editorSignedIn: 'Tus máquinas de Hermes Cloud se guardan automáticamente y aparecen en Hermes Cloud en esta página.',
  accountProvider: 'El inicio de sesión de Nous de este Hermes',
  accountDesktop: 'Cuenta añadida',
  accountMenu: team => `Opciones de la cuenta: ${team}`,
  refresh: 'Actualizar',
  refreshFailed: 'No se pudieron actualizar las máquinas de Hermes Cloud',
  signOut: 'Cerrar sesión',
  signOutTitle: '¿Cerrar sesión en esta cuenta?',
  signOutDesc: team =>
    `Las máquinas que Hermes guardó para ${team} se quitan de esta app. Las máquinas siguen funcionando y las conexiones que guardaste a mano se mantienen.`,
  signOutFailed: 'No se pudo cerrar la sesión',
  providerSignOutHint: 'Hermes usa esta cuenta para los modelos. Cierra su sesión desde los ajustes de Modelo.',
  loading: 'Cargando máquinas de Hermes Cloud',
  loadFailed: 'No se pudieron leer tus cuentas de Hermes Cloud.',
  noGateway:
    'Hermes Cloud necesita un Hermes en marcha: no respondió ni el de este equipo ni el de la conexión activa.',
  retry: 'Reintentar',
  noMachines: 'Todavía no hay máquinas en este equipo.',
  listStale: error => `No se pudo actualizar (${error}). Se muestra la última lista.`,
  status: { running: 'En marcha', sleeping: 'En reposo', starting: 'Iniciando', stopped: 'Detenida', error: 'Error' },
  health: { degraded: 'Degradada', unhealthy: 'Con fallos' },
  saved: 'Guardada',
  missing: 'Ya no está en este equipo',
  start: 'Iniciar',
  startFailed: 'No se pudo iniciar la máquina',
  connect: 'Conectar',
  connectHint: 'Inicia sesión una vez más en tu navegador para conectar las máquinas de este equipo.',
  signInAgain: 'Volver a iniciar sesión',
  scopeRequiredHint: 'Vuelve a iniciar sesión para abrir y crear máquinas con esta cuenta.',
  createMachine: 'Crear máquina',
  createNeedsPermission:
    'Para crear máquinas hace falta otro inicio de sesión en el navegador. Elige Conectar en esta cuenta.',
  addAccount: 'Añadir otra cuenta',
  rowTeam: team => `Hermes Cloud · ${team}`,
  removeAutoDesc: (label, team) =>
    `“${label}” se quita de esta app, pero Hermes la vuelve a añadir la próxima vez que liste las máquinas de ${team}. Para que no vuelva, cierra la sesión de esa cuenta en Hermes Cloud.`,
  page: {
    savedTitle: 'Máquinas Cloud guardadas',
    savedDesc: 'Máquinas que guardaste a mano. Usa una sin cambiar la predeterminada.',
    useMachine: 'Usar máquina',
    active: 'Activa en esta ventana',
    thisDevice: 'Este dispositivo',
    thisDeviceDesc: 'La máquina que estás usando ahora. No se guarda como conexión.',
    signInDesc: 'Inicia sesión en Hermes Cloud para descubrir las máquinas de tu cuenta.'
  },
  device: {
    title: 'Iniciar sesión en Hermes Cloud',
    desc: 'Abre la página de inicio de sesión en cualquier navegador y comprueba que muestra este código.',
    starting: 'Obteniendo un código…',
    waiting: 'Esperando tu aprobación…',
    openPage: 'Abrir página de inicio de sesión',
    copyCode: 'Copiar código',
    codeCopied: 'Código copiado',
    doneTitle: 'Sesión iniciada',
    doneDesc: team => `${team} se ha añadido. Sus máquinas se guardan automáticamente.`,
    deniedTitle: 'Se rechazó el inicio de sesión',
    deniedDesc: 'No se añadió nada. Vuelve a intentarlo para añadir la cuenta.',
    expiredTitle: 'El código caducó',
    expiredDesc: 'Los códigos duran unos minutos. Pide uno nuevo para volver a intentarlo.',
    errorTitle: 'No se pudo iniciar sesión',
    errorDesc: 'Algo salió mal. Vuelve a intentarlo.',
    tooManyDesc: 'Ya hay tres inicios de sesión abiertos. Termina o cierra uno y vuelve a intentarlo.',
    tryAgain: 'Reintentar',
    cancel: 'Cancelar',
    done: 'Listo'
  },
  create: {
    title: 'Crear una máquina',
    desc: team => `Una nueva máquina de Hermes Cloud para ${team}.`,
    defaultName: n => `Hermes ${n}`,
    name: 'Nombre',
    size: 'Tamaño',
    model: 'Modelo',
    specs: (vcpu, ram, disk) => `${vcpu} vCPU · ${ram} GB de RAM · ${disk} GB de disco`,
    price: (running, stopped) => `${running}/día en marcha · ${stopped}/día detenida`,
    included: 'Incluido en tu plan',
    needsCredits: 'Necesita más créditos',
    noCapacity: 'Sin capacidad ahora',
    submit: 'Crear máquina',
    submitting: 'Creando…',
    cancel: 'Cancelar',
    close: 'Cerrar',
    optionsFailed: 'No se pudieron cargar las opciones de máquina.',
    balanceTitle: 'Añade créditos para crear una máquina',
    balanceDesc: min =>
      min
        ? `Crear una máquina requiere un saldo de al menos ${min}.`
        : 'Tu saldo es demasiado bajo para crear una máquina.',
    addCredits: 'Añadir créditos',
    capacityTitle: 'Hermes Cloud está al máximo de capacidad',
    capacityDesc: 'Las máquinas nuevas están en pausa mientras Hermes Cloud amplía su capacidad. Inténtalo más tarde.',
    waitlistDesc: 'Estás en la lista de espera. Podrás crear una máquina en cuanto haya plaza.',
    blocked: 'Esta cuenta no puede crear una máquina ahora mismo.',
    provisioningTitle: name => `Preparando ${name}`,
    provisioningDesc: 'Suele tardar unos minutos. Puedes cerrar esto; la máquina sigue iniciándose.',
    slowTitle: 'Está tardando más de lo habitual',
    slowDesc: 'La máquina sigue iniciándose. Sigue esperando, o cierra esto y aparecerá en tu lista cuando esté lista.',
    keepWaiting: 'Seguir esperando',
    readyTitle: 'Tu máquina está lista',
    readyDesc: 'Sus agentes aparecen en la barra lateral.',
    done: 'Listo',
    failedTitle: 'No se pudo crear la máquina',
    machineFailed: 'La máquina no pudo iniciarse. Revísala en Hermes Cloud o crea otra.',
    errors: {
      agent_limit_reached:
        'Este equipo alcanzó su límite de máquinas. Quita una máquina en Hermes Cloud o cambia tu plan.',
      capacity_unavailable: 'No hay capacidad para este tamaño ahora. Elige otro tamaño o inténtalo más tarde.',
      create_in_progress: 'Ya se está creando una máquina para este equipo. Espera a que termine.',
      create_refused: 'Hermes Cloud rechazó crear esta máquina.',
      insufficient_balance: min =>
        min
          ? `Crear una máquina requiere un saldo de al menos ${min}. Añade créditos e inténtalo de nuevo.`
          : 'Tu saldo es demasiado bajo. Añade créditos e inténtalo de nuevo.',
      insufficient_scope: 'Este inicio de sesión no puede crear máquinas. Elige Conectar en la cuenta para permitirlo.',
      internal_error: 'Hermes Cloud tuvo un error. Inténtalo de nuevo.',
      invalid_request: 'Revisa el nombre y las opciones e inténtalo de nuevo.',
      rollout_capacity:
        'Las máquinas nuevas están en pausa mientras Hermes Cloud amplía su capacidad. Inténtalo más tarde.',
      temporarily_unavailable: 'Hermes Cloud no está disponible temporalmente. Inténtalo en un momento.',
      unknown: 'Algo salió mal. Inténtalo de nuevo.'
    }
  }
}

const fr: CloudMachinesCopy = {
  title: 'Hermes Cloud',
  desc: 'Les machines que votre compte Nous fait tourner sur Hermes Cloud. Chacune est enregistrée ici, avec ses agents, dès qu’elle est prête.',
  signIn: 'Se connecter à Hermes Cloud',
  signInHint: 'La connexion ajoute automatiquement chaque machine de votre équipe Hermes Cloud.',
  signInFailed: 'Échec de la connexion à Hermes Cloud',
  editorSignedIn:
    'Vos machines Hermes Cloud sont enregistrées automatiquement et listées sous Hermes Cloud sur cette page.',
  accountProvider: 'La connexion Nous propre à ce Hermes',
  accountDesktop: 'Compte ajouté',
  accountMenu: team => `Options du compte : ${team}`,
  refresh: 'Actualiser',
  refreshFailed: 'Impossible d’actualiser les machines Hermes Cloud',
  signOut: 'Se déconnecter',
  signOutTitle: 'Se déconnecter de ce compte ?',
  signOutDesc: team =>
    `Les machines que Hermes a enregistrées pour ${team} sont retirées de cette app. Les machines continuent de tourner et les connexions enregistrées à la main restent.`,
  signOutFailed: 'Impossible de se déconnecter',
  providerSignOutHint: 'Hermes utilise ce compte pour les modèles. Déconnectez-le depuis les réglages du modèle.',
  loading: 'Chargement des machines Hermes Cloud',
  loadFailed: 'Impossible de lire vos comptes Hermes Cloud.',
  noGateway:
    'Hermes Cloud a besoin d’un Hermes actif : ni celui de cet ordinateur ni celui de la connexion active n’a répondu.',
  retry: 'Réessayer',
  noMachines: 'Aucune machine dans cette équipe pour l’instant.',
  listStale: error => `Actualisation impossible (${error}). La dernière liste est affichée.`,
  status: { running: 'En marche', sleeping: 'En veille', starting: 'Démarrage', stopped: 'Arrêtée', error: 'Erreur' },
  health: { degraded: 'Dégradée', unhealthy: 'Défaillante' },
  saved: 'Enregistrée',
  missing: 'Ne fait plus partie de cette équipe',
  start: 'Démarrer',
  startFailed: 'Impossible de démarrer la machine',
  connect: 'Connecter',
  connectHint: 'Connectez-vous une fois de plus dans votre navigateur pour connecter les machines de cette équipe.',
  signInAgain: 'Se reconnecter',
  scopeRequiredHint: 'Reconnectez-vous pour ouvrir et créer des machines avec ce compte.',
  createMachine: 'Créer une machine',
  createNeedsPermission:
    'Créer des machines demande une connexion de plus dans le navigateur. Choisissez Connecter sur ce compte.',
  addAccount: 'Ajouter un autre compte',
  rowTeam: team => `Hermes Cloud · ${team}`,
  removeAutoDesc: (label, team) =>
    `« ${label} » est retirée de cette app, mais Hermes la rajoute la prochaine fois qu’il liste les machines de ${team}. Pour l’écarter, déconnectez ce compte sous Hermes Cloud.`,
  page: {
    savedTitle: 'Machines Cloud enregistrées',
    savedDesc:
      'Les machines que vous avez enregistrées vous-même. Utilisez-en une sans changer votre choix par défaut.',
    useMachine: 'Utiliser la machine',
    active: 'Active dans cette fenêtre',
    thisDevice: 'Cet appareil',
    thisDeviceDesc: 'La machine que vous utilisez en ce moment. Elle n’est pas enregistrée comme connexion.',
    signInDesc: 'Connectez-vous à Hermes Cloud pour découvrir les machines de votre compte.'
  },
  device: {
    title: 'Se connecter à Hermes Cloud',
    desc: 'Ouvrez la page de connexion dans n’importe quel navigateur et vérifiez qu’elle affiche ce code.',
    starting: 'Obtention d’un code…',
    waiting: 'En attente de votre approbation…',
    openPage: 'Ouvrir la page de connexion',
    copyCode: 'Copier le code',
    codeCopied: 'Code copié',
    doneTitle: 'Connecté',
    doneDesc: team => `${team} est ajouté. Ses machines sont enregistrées automatiquement.`,
    deniedTitle: 'La connexion a été refusée',
    deniedDesc: 'Rien n’a été ajouté. Réessayez pour ajouter le compte.',
    expiredTitle: 'Le code a expiré',
    expiredDesc: 'Les codes durent quelques minutes. Obtenez-en un nouveau pour réessayer.',
    errorTitle: 'Connexion impossible',
    errorDesc: 'Un problème est survenu. Réessayez.',
    tooManyDesc: 'Trois connexions sont déjà en cours. Terminez-en ou fermez-en une, puis réessayez.',
    tryAgain: 'Réessayer',
    cancel: 'Annuler',
    done: 'Terminé'
  },
  create: {
    title: 'Créer une machine',
    desc: team => `Une nouvelle machine Hermes Cloud pour ${team}.`,
    defaultName: n => `Hermes ${n}`,
    name: 'Nom',
    size: 'Taille',
    model: 'Modèle',
    specs: (vcpu, ram, disk) => `${vcpu} vCPU · ${ram} Go de RAM · ${disk} Go de disque`,
    price: (running, stopped) => `${running}/jour en marche · ${stopped}/jour à l’arrêt`,
    included: 'Inclus dans votre forfait',
    needsCredits: 'Crédits insuffisants',
    noCapacity: 'Pas de capacité pour l’instant',
    submit: 'Créer la machine',
    submitting: 'Création…',
    cancel: 'Annuler',
    close: 'Fermer',
    optionsFailed: 'Impossible de charger les options de machine.',
    balanceTitle: 'Ajoutez des crédits pour créer une machine',
    balanceDesc: min =>
      min
        ? `Créer une machine demande un solde d’au moins ${min}.`
        : 'Votre solde est trop bas pour créer une machine.',
    addCredits: 'Ajouter des crédits',
    capacityTitle: 'Hermes Cloud est à pleine capacité',
    capacityDesc:
      'Les nouvelles machines sont en pause pendant que Hermes Cloud augmente sa capacité. Réessayez plus tard.',
    waitlistDesc: 'Vous êtes sur la liste d’attente. Vous pourrez créer une machine dès qu’une place se libère.',
    blocked: 'Ce compte ne peut pas créer de machine pour l’instant.',
    provisioningTitle: name => `Préparation de ${name}`,
    provisioningDesc:
      'Cela prend en général quelques minutes. Vous pouvez fermer ceci ; la machine continue de démarrer.',
    slowTitle: 'Cela prend plus de temps que d’habitude',
    slowDesc:
      'La machine démarre encore. Continuez d’attendre, ou fermez ceci : elle apparaîtra dans votre liste une fois prête.',
    keepWaiting: 'Continuer d’attendre',
    readyTitle: 'Votre machine est prête',
    readyDesc: 'Ses agents apparaissent dans la barre latérale.',
    done: 'Terminé',
    failedTitle: 'Impossible de créer la machine',
    machineFailed: 'La machine n’a pas pu démarrer. Vérifiez-la sur Hermes Cloud ou créez-en une autre.',
    errors: {
      agent_limit_reached:
        'Cette équipe a atteint sa limite de machines. Retirez une machine sur Hermes Cloud ou changez de forfait.',
      capacity_unavailable:
        'Pas de capacité pour cette taille pour l’instant. Choisissez une autre taille ou réessayez plus tard.',
      create_in_progress: 'Une machine est déjà en cours de création pour cette équipe. Attendez la fin.',
      create_refused: 'Hermes Cloud a refusé de créer cette machine.',
      insufficient_balance: min =>
        min
          ? `Créer une machine demande un solde d’au moins ${min}. Ajoutez des crédits puis réessayez.`
          : 'Votre solde est trop bas. Ajoutez des crédits puis réessayez.',
      insufficient_scope:
        'Cette connexion ne permet pas de créer des machines. Choisissez Connecter sur le compte pour l’autoriser.',
      internal_error: 'Hermes Cloud a rencontré une erreur. Réessayez.',
      invalid_request: 'Vérifiez le nom et les options, puis réessayez.',
      rollout_capacity:
        'Les nouvelles machines sont en pause pendant que Hermes Cloud augmente sa capacité. Réessayez plus tard.',
      temporarily_unavailable: 'Hermes Cloud est momentanément indisponible. Réessayez dans un instant.',
      unknown: 'Un problème est survenu. Réessayez.'
    }
  }
}

const ja: CloudMachinesCopy = {
  title: 'Hermes Cloud',
  desc: 'Nous アカウントが Hermes Cloud で動かしているマシンです。準備ができたマシンはエージェントごとここに自動で保存されます。',
  signIn: 'Hermes Cloud にサインイン',
  signInHint: 'サインインすると、Hermes Cloud チームのすべてのマシンが自動で追加されます。',
  signInFailed: 'Hermes Cloud へのサインインに失敗しました',
  editorSignedIn: 'Hermes Cloud のマシンは自動で保存され、このページの Hermes Cloud に表示されます。',
  accountProvider: 'この Hermes 自身の Nous サインイン',
  accountDesktop: '追加したアカウント',
  accountMenu: team => `アカウントのオプション: ${team}`,
  refresh: '更新',
  refreshFailed: 'Hermes Cloud のマシンを更新できませんでした',
  signOut: 'サインアウト',
  signOutTitle: 'このアカウントからサインアウトしますか？',
  signOutDesc: team =>
    `Hermes が ${team} 用に保存したマシンはこのアプリから削除されます。マシン自体は動き続け、手動で保存した接続は残ります。`,
  signOutFailed: 'サインアウトできませんでした',
  providerSignOutHint: 'Hermes はこのアカウントをモデルに使っています。サインアウトはモデル設定から行ってください。',
  loading: 'Hermes Cloud のマシンを読み込み中',
  loadFailed: 'Hermes Cloud のアカウントを読み込めませんでした。',
  noGateway:
    'Hermes Cloud には実行中の Hermes が必要です。このコンピューターのものも、アクティブな接続のものも応答しませんでした。',
  retry: '再試行',
  noMachines: 'このチームにはまだマシンがありません。',
  listStale: error => `更新できませんでした（${error}）。前回の一覧を表示しています。`,
  status: { running: '実行中', sleeping: 'スリープ中', starting: '起動中', stopped: '停止', error: 'エラー' },
  health: { degraded: '低下', unhealthy: '異常' },
  saved: '保存済み',
  missing: 'このチームにはもうありません',
  start: '起動',
  startFailed: 'マシンを起動できませんでした',
  connect: '接続',
  connectHint: 'このチームのマシンに接続するには、ブラウザでもう一度サインインしてください。',
  signInAgain: 'もう一度サインイン',
  scopeRequiredHint: 'このアカウントでマシンを開いたり作成したりするには、もう一度サインインしてください。',
  createMachine: 'マシンを作成',
  createNeedsPermission:
    'マシンを作成するには、ブラウザでもう一度サインインが必要です。このアカウントで「接続」を選んでください。',
  addAccount: '別のアカウントを追加',
  rowTeam: team => `Hermes Cloud · ${team}`,
  removeAutoDesc: (label, team) =>
    `「${label}」はこのアプリから削除されますが、次に ${team} のマシンを一覧するときに Hermes が再び追加します。表示しないようにするには、Hermes Cloud でそのアカウントからサインアウトしてください。`,
  page: {
    savedTitle: '保存済みの Cloud マシン',
    savedDesc: '手動で保存したマシンです。既定を変えずに使えます。',
    useMachine: 'マシンを使う',
    active: 'このウィンドウで使用中',
    thisDevice: 'このデバイス',
    thisDeviceDesc: 'いま使っているマシンです。接続としては保存されません。',
    signInDesc: 'Hermes Cloud にサインインすると、アカウントのマシンが見つかります。'
  },
  device: {
    title: 'Hermes Cloud にサインイン',
    desc: '任意のブラウザーでサインインページを開き、このコードが表示されていることを確認してください。',
    starting: 'コードを取得しています…',
    waiting: '承認を待っています…',
    openPage: 'サインインページを開く',
    copyCode: 'コードをコピー',
    codeCopied: 'コードをコピーしました',
    doneTitle: 'サインインしました',
    doneDesc: team => `${team} を追加しました。マシンは自動で保存されます。`,
    deniedTitle: 'サインインが拒否されました',
    deniedDesc: '何も追加されていません。もう一度お試しください。',
    expiredTitle: 'コードの有効期限が切れました',
    expiredDesc: 'コードの有効期間は数分です。新しいコードでやり直してください。',
    errorTitle: 'サインインできませんでした',
    errorDesc: '問題が発生しました。もう一度お試しください。',
    tooManyDesc: 'すでに 3 件のサインインが進行中です。いずれかを完了するか閉じてから、もう一度お試しください。',
    tryAgain: '再試行',
    cancel: 'キャンセル',
    done: '完了'
  },
  create: {
    title: 'マシンを作成',
    desc: team => `${team} 用の新しい Hermes Cloud マシン。`,
    defaultName: n => `Hermes ${n}`,
    name: '名前',
    size: 'サイズ',
    model: 'モデル',
    specs: (vcpu, ram, disk) => `${vcpu} vCPU · RAM ${ram} GB · ディスク ${disk} GB`,
    price: (running, stopped) => `実行中 ${running}/日 · 停止中 ${stopped}/日`,
    included: 'プランに含まれます',
    needsCredits: 'クレジットが不足しています',
    noCapacity: '現在空きがありません',
    submit: 'マシンを作成',
    submitting: '作成中…',
    cancel: 'キャンセル',
    close: '閉じる',
    optionsFailed: 'マシンのオプションを読み込めませんでした。',
    balanceTitle: 'マシンを作成するにはクレジットを追加してください',
    balanceDesc: min =>
      min ? `マシンの作成には ${min} 以上の残高が必要です。` : '残高が不足しているためマシンを作成できません。',
    addCredits: 'クレジットを追加',
    capacityTitle: 'Hermes Cloud は現在満員です',
    capacityDesc:
      'Hermes Cloud が容量を増やしている間、新しいマシンの作成は停止しています。後でもう一度お試しください。',
    waitlistDesc: 'ウェイトリストに登録されています。空きができ次第マシンを作成できます。',
    blocked: 'このアカウントでは現在マシンを作成できません。',
    provisioningTitle: name => `${name} を準備中`,
    provisioningDesc: '通常は数分かかります。閉じてもマシンの起動は続きます。',
    slowTitle: 'いつもより時間がかかっています',
    slowDesc: 'マシンはまだ起動中です。このまま待つか、閉じてください。準備ができると一覧に表示されます。',
    keepWaiting: '待ち続ける',
    readyTitle: 'マシンの準備ができました',
    readyDesc: 'エージェントがサイドバーに表示されます。',
    done: '完了',
    failedTitle: 'マシンを作成できませんでした',
    machineFailed: 'マシンを起動できませんでした。Hermes Cloud で確認するか、別のマシンを作成してください。',
    errors: {
      agent_limit_reached:
        'このチームはマシンの上限に達しました。Hermes Cloud でマシンを削除するか、プランを変更してください。',
      capacity_unavailable: 'このサイズは現在空きがありません。別のサイズを選ぶか、後でもう一度お試しください。',
      create_in_progress: 'このチームではすでにマシンを作成中です。完了するまでお待ちください。',
      create_refused: 'Hermes Cloud がこのマシンの作成を拒否しました。',
      insufficient_balance: min =>
        min
          ? `マシンの作成には ${min} 以上の残高が必要です。クレジットを追加してからもう一度お試しください。`
          : '残高が不足しています。クレジットを追加してからもう一度お試しください。',
      insufficient_scope: 'このサインインではマシンを作成できません。アカウントで「接続」を選んで許可してください。',
      internal_error: 'Hermes Cloud でエラーが発生しました。もう一度お試しください。',
      invalid_request: '名前とオプションを確認して、もう一度お試しください。',
      rollout_capacity:
        'Hermes Cloud が容量を増やしている間、新しいマシンの作成は停止しています。後でもう一度お試しください。',
      temporarily_unavailable: 'Hermes Cloud は一時的に利用できません。少し待ってからお試しください。',
      unknown: '問題が発生しました。もう一度お試しください。'
    }
  }
}

const zh: CloudMachinesCopy = {
  title: 'Hermes Cloud',
  desc: '你的 Nous 账户在 Hermes Cloud 上运行的机器。每台机器准备就绪后，会连同其智能体自动保存在这里。',
  signIn: '登录 Hermes Cloud',
  signInHint: '登录后，你的 Hermes Cloud 团队中的每台机器都会自动添加。',
  signInFailed: 'Hermes Cloud 登录失败',
  editorSignedIn: '你的 Hermes Cloud 机器会自动保存，并列在本页的 Hermes Cloud 下。',
  accountProvider: '此 Hermes 自己的 Nous 登录',
  accountDesktop: '已添加的账户',
  accountMenu: team => `账户选项：${team}`,
  refresh: '刷新',
  refreshFailed: '无法刷新 Hermes Cloud 机器',
  signOut: '退出登录',
  signOutTitle: '退出此账户？',
  signOutDesc: team => `Hermes 为 ${team} 保存的机器将从此应用中移除。机器本身会继续运行，你手动保存的连接会保留。`,
  signOutFailed: '无法退出登录',
  providerSignOutHint: 'Hermes 用这个账户调用模型。请在模型设置中退出登录。',
  loading: '正在加载 Hermes Cloud 机器',
  loadFailed: '无法读取你的 Hermes Cloud 账户。',
  noGateway: 'Hermes Cloud 需要正在运行的 Hermes：这台电脑上的和当前连接的都没有响应。',
  retry: '重试',
  noMachines: '这个团队还没有机器。',
  listStale: error => `无法刷新（${error}）。正在显示上次的列表。`,
  status: { running: '运行中', sleeping: '休眠中', starting: '启动中', stopped: '已停止', error: '错误' },
  health: { degraded: '性能下降', unhealthy: '异常' },
  saved: '已保存',
  missing: '已不在此团队中',
  start: '启动',
  startFailed: '无法启动机器',
  connect: '连接',
  connectHint: '请在浏览器中再登录一次，以连接这个团队的机器。',
  signInAgain: '重新登录',
  scopeRequiredHint: '请重新登录，以便用此账户打开和创建机器。',
  createMachine: '创建机器',
  createNeedsPermission: '创建机器需要再在浏览器中登录一次。请在此账户上选择“连接”。',
  addAccount: '添加其他账户',
  rowTeam: team => `Hermes Cloud · ${team}`,
  removeAutoDesc: (label, team) =>
    `“${label}”会从此应用中移除，但 Hermes 下次列出 ${team} 的机器时会再次添加它。若不想再看到它，请在 Hermes Cloud 下退出该账户。`,
  page: {
    savedTitle: '已保存的 Cloud 机器',
    savedDesc: '你手动保存的机器。使用其中一台不会更改默认设置。',
    useMachine: '使用机器',
    active: '在此窗口中使用',
    thisDevice: '此设备',
    thisDeviceDesc: '你当前正在使用的机器。它不会保存为连接。',
    signInDesc: '登录 Hermes Cloud 以发现你账户中的机器。'
  },
  device: {
    title: '登录 Hermes Cloud',
    desc: '在任意浏览器中打开登录页面，并确认它显示的是这个代码。',
    starting: '正在获取代码…',
    waiting: '正在等待你批准…',
    openPage: '打开登录页面',
    copyCode: '复制代码',
    codeCopied: '代码已复制',
    doneTitle: '已登录',
    doneDesc: team => `已添加 ${team}。它的机器会自动保存。`,
    deniedTitle: '登录被拒绝',
    deniedDesc: '没有添加任何内容。请重试以添加账户。',
    expiredTitle: '代码已过期',
    expiredDesc: '代码几分钟内有效。获取新代码后重试。',
    errorTitle: '无法登录',
    errorDesc: '出了点问题。请重试。',
    tooManyDesc: '已有三个登录正在进行。请完成或关闭其中一个后重试。',
    tryAgain: '重试',
    cancel: '取消',
    done: '完成'
  },
  create: {
    title: '创建机器',
    desc: team => `为 ${team} 创建一台新的 Hermes Cloud 机器。`,
    defaultName: n => `Hermes ${n}`,
    name: '名称',
    size: '规格',
    model: '模型',
    specs: (vcpu, ram, disk) => `${vcpu} vCPU · ${ram} GB 内存 · ${disk} GB 磁盘`,
    price: (running, stopped) => `运行时 ${running}/天 · 停止时 ${stopped}/天`,
    included: '包含在你的套餐中',
    needsCredits: '需要更多额度',
    noCapacity: '暂无容量',
    submit: '创建机器',
    submitting: '正在创建…',
    cancel: '取消',
    close: '关闭',
    optionsFailed: '无法加载机器选项。',
    balanceTitle: '充值额度后即可创建机器',
    balanceDesc: min => (min ? `创建机器需要至少 ${min} 的余额。` : '你的余额不足，无法创建机器。'),
    addCredits: '充值额度',
    capacityTitle: 'Hermes Cloud 容量已满',
    capacityDesc: 'Hermes Cloud 扩容期间暂停创建新机器。请稍后再试。',
    waitlistDesc: '你已在候补名单中。一有空位即可创建机器。',
    blocked: '此账户目前无法创建机器。',
    provisioningTitle: name => `正在设置 ${name}`,
    provisioningDesc: '通常需要几分钟。你可以关闭此窗口，机器会继续启动。',
    slowTitle: '耗时比平常更久',
    slowDesc: '机器仍在启动。你可以继续等待，或关闭此窗口，准备就绪后它会出现在列表中。',
    keepWaiting: '继续等待',
    readyTitle: '你的机器已就绪',
    readyDesc: '它的智能体会出现在侧边栏中。',
    done: '完成',
    failedTitle: '无法创建机器',
    machineFailed: '机器启动失败。请在 Hermes Cloud 上查看，或另建一台。',
    errors: {
      agent_limit_reached: '这个团队已达到机器上限。请在 Hermes Cloud 上移除一台机器或更换套餐。',
      capacity_unavailable: '此规格目前没有容量。请选择其他规格或稍后再试。',
      create_in_progress: '这个团队已有一台机器正在创建。请等待其完成。',
      create_refused: 'Hermes Cloud 拒绝创建这台机器。',
      insufficient_balance: min =>
        min ? `创建机器需要至少 ${min} 的余额。请充值后重试。` : '你的余额不足。请充值后重试。',
      insufficient_scope: '此登录无法创建机器。请在该账户上选择“连接”以授权。',
      internal_error: 'Hermes Cloud 出错了。请重试。',
      invalid_request: '请检查名称和选项，然后重试。',
      rollout_capacity: 'Hermes Cloud 扩容期间暂停创建新机器。请稍后再试。',
      temporarily_unavailable: 'Hermes Cloud 暂时不可用。请稍后再试。',
      unknown: '出了点问题。请重试。'
    }
  }
}

const zhHant: CloudMachinesCopy = {
  title: 'Hermes Cloud',
  desc: '你的 Nous 帳戶在 Hermes Cloud 上執行的機器。每台機器準備就緒後，會連同其代理自動儲存在這裡。',
  signIn: '登入 Hermes Cloud',
  signInHint: '登入後，你的 Hermes Cloud 團隊中的每台機器都會自動加入。',
  signInFailed: 'Hermes Cloud 登入失敗',
  editorSignedIn: '你的 Hermes Cloud 機器會自動儲存，並列在本頁的 Hermes Cloud 下。',
  accountProvider: '此 Hermes 自己的 Nous 登入',
  accountDesktop: '已新增的帳戶',
  accountMenu: team => `帳戶選項：${team}`,
  refresh: '重新整理',
  refreshFailed: '無法重新整理 Hermes Cloud 機器',
  signOut: '登出',
  signOutTitle: '要登出此帳戶嗎？',
  signOutDesc: team => `Hermes 為 ${team} 儲存的機器將從此應用程式中移除。機器本身會繼續執行，你手動儲存的連線會保留。`,
  signOutFailed: '無法登出',
  providerSignOutHint: 'Hermes 使用這個帳戶呼叫模型。請在模型設定中登出。',
  loading: '正在載入 Hermes Cloud 機器',
  loadFailed: '無法讀取你的 Hermes Cloud 帳戶。',
  noGateway: 'Hermes Cloud 需要正在執行的 Hermes：這台電腦上的和目前連線的都沒有回應。',
  retry: '重試',
  noMachines: '這個團隊還沒有機器。',
  listStale: error => `無法重新整理（${error}）。正在顯示上次的清單。`,
  status: { running: '執行中', sleeping: '休眠中', starting: '啟動中', stopped: '已停止', error: '錯誤' },
  health: { degraded: '效能下降', unhealthy: '異常' },
  saved: '已儲存',
  missing: '已不在此團隊中',
  start: '啟動',
  startFailed: '無法啟動機器',
  connect: '連線',
  connectHint: '請在瀏覽器中再登入一次，以連線這個團隊的機器。',
  signInAgain: '重新登入',
  scopeRequiredHint: '請重新登入，以便用此帳戶開啟和建立機器。',
  createMachine: '建立機器',
  createNeedsPermission: '建立機器需要再在瀏覽器中登入一次。請在此帳戶上選擇「連線」。',
  addAccount: '新增其他帳戶',
  rowTeam: team => `Hermes Cloud · ${team}`,
  removeAutoDesc: (label, team) =>
    `「${label}」會從此應用程式中移除，但 Hermes 下次列出 ${team} 的機器時會再次加入。若不想再看到它，請在 Hermes Cloud 下登出該帳戶。`,
  page: {
    savedTitle: '已儲存的 Cloud 機器',
    savedDesc: '你手動儲存的機器。使用其中一台不會變更預設設定。',
    useMachine: '使用機器',
    active: '在此視窗中使用',
    thisDevice: '此裝置',
    thisDeviceDesc: '你目前正在使用的機器。它不會儲存為連線。',
    signInDesc: '登入 Hermes Cloud 以找出你帳戶中的機器。'
  },
  device: {
    title: '登入 Hermes Cloud',
    desc: '在任意瀏覽器中開啟登入頁面，並確認它顯示的是這組代碼。',
    starting: '正在取得代碼…',
    waiting: '正在等待你核准…',
    openPage: '開啟登入頁面',
    copyCode: '複製代碼',
    codeCopied: '代碼已複製',
    doneTitle: '已登入',
    doneDesc: team => `已新增 ${team}。它的機器會自動儲存。`,
    deniedTitle: '登入遭拒',
    deniedDesc: '沒有新增任何內容。請重試以新增帳戶。',
    expiredTitle: '代碼已過期',
    expiredDesc: '代碼幾分鐘內有效。取得新代碼後重試。',
    errorTitle: '無法登入',
    errorDesc: '發生問題。請重試。',
    tooManyDesc: '已有三個登入正在進行。請完成或關閉其中一個後再試一次。',
    tryAgain: '重試',
    cancel: '取消',
    done: '完成'
  },
  create: {
    title: '建立機器',
    desc: team => `為 ${team} 建立一台新的 Hermes Cloud 機器。`,
    defaultName: n => `Hermes ${n}`,
    name: '名稱',
    size: '規格',
    model: '模型',
    specs: (vcpu, ram, disk) => `${vcpu} vCPU · ${ram} GB 記憶體 · ${disk} GB 磁碟`,
    price: (running, stopped) => `執行時 ${running}/天 · 停止時 ${stopped}/天`,
    included: '包含在你的方案中',
    needsCredits: '需要更多額度',
    noCapacity: '目前沒有容量',
    submit: '建立機器',
    submitting: '正在建立…',
    cancel: '取消',
    close: '關閉',
    optionsFailed: '無法載入機器選項。',
    balanceTitle: '加值額度後即可建立機器',
    balanceDesc: min => (min ? `建立機器需要至少 ${min} 的餘額。` : '你的餘額不足，無法建立機器。'),
    addCredits: '加值額度',
    capacityTitle: 'Hermes Cloud 容量已滿',
    capacityDesc: 'Hermes Cloud 擴充容量期間暫停建立新機器。請稍後再試。',
    waitlistDesc: '你已在候補名單中。一有空位即可建立機器。',
    blocked: '此帳戶目前無法建立機器。',
    provisioningTitle: name => `正在設定 ${name}`,
    provisioningDesc: '通常需要幾分鐘。你可以關閉此視窗，機器會繼續啟動。',
    slowTitle: '耗時比平常更久',
    slowDesc: '機器仍在啟動。你可以繼續等待，或關閉此視窗，準備就緒後它會出現在清單中。',
    keepWaiting: '繼續等待',
    readyTitle: '你的機器已就緒',
    readyDesc: '它的代理會出現在側邊欄中。',
    done: '完成',
    failedTitle: '無法建立機器',
    machineFailed: '機器啟動失敗。請在 Hermes Cloud 上查看，或另建一台。',
    errors: {
      agent_limit_reached: '這個團隊已達到機器上限。請在 Hermes Cloud 上移除一台機器或更換方案。',
      capacity_unavailable: '此規格目前沒有容量。請選擇其他規格或稍後再試。',
      create_in_progress: '這個團隊已有一台機器正在建立。請等待其完成。',
      create_refused: 'Hermes Cloud 拒絕建立這台機器。',
      insufficient_balance: min =>
        min ? `建立機器需要至少 ${min} 的餘額。請加值後重試。` : '你的餘額不足。請加值後重試。',
      insufficient_scope: '此登入無法建立機器。請在該帳戶上選擇「連線」以授權。',
      internal_error: 'Hermes Cloud 發生錯誤。請重試。',
      invalid_request: '請檢查名稱和選項，然後重試。',
      rollout_capacity: 'Hermes Cloud 擴充容量期間暫停建立新機器。請稍後再試。',
      temporarily_unavailable: 'Hermes Cloud 暫時無法使用。請稍後再試。',
      unknown: '發生了問題。請重試。'
    }
  }
}

const ru: CloudMachinesCopy = {
  title: 'Hermes Cloud',
  desc: 'Машины, которые ваш аккаунт Nous запускает в Hermes Cloud. Каждая сохраняется здесь вместе со своими агентами, как только будет готова.',
  signIn: 'Войти в Hermes Cloud',
  signInHint: 'После входа каждая машина вашей команды Hermes Cloud добавляется автоматически.',
  signInFailed: 'Не удалось войти в Hermes Cloud',
  editorSignedIn:
    'Ваши машины Hermes Cloud сохраняются автоматически и показаны в разделе Hermes Cloud на этой странице.',
  accountProvider: 'Собственный вход Nous этого Hermes',
  accountDesktop: 'Добавленный аккаунт',
  accountMenu: team => `Параметры аккаунта: ${team}`,
  refresh: 'Обновить',
  refreshFailed: 'Не удалось обновить машины Hermes Cloud',
  signOut: 'Выйти',
  signOutTitle: 'Выйти из этого аккаунта?',
  signOutDesc: team =>
    `Машины, которые Hermes сохранил для ${team}, будут удалены из приложения. Сами машины продолжат работать, а подключения, сохранённые вручную, останутся.`,
  signOutFailed: 'Не удалось выйти',
  providerSignOutHint: 'Hermes использует этот аккаунт для моделей. Выйти из него можно в настройках модели.',
  loading: 'Загрузка машин Hermes Cloud',
  loadFailed: 'Не удалось прочитать ваши аккаунты Hermes Cloud.',
  noGateway: 'Для Hermes Cloud нужен запущенный Hermes: не ответил ни этот компьютер, ни активное подключение.',
  retry: 'Повторить',
  noMachines: 'В этой команде пока нет машин.',
  listStale: error => `Не удалось обновить (${error}). Показан последний список.`,
  status: { running: 'Работает', sleeping: 'Спит', starting: 'Запускается', stopped: 'Остановлена', error: 'Ошибка' },
  health: { degraded: 'Сбои', unhealthy: 'Неисправна' },
  saved: 'Сохранена',
  missing: 'Больше не в этой команде',
  start: 'Запустить',
  startFailed: 'Не удалось запустить машину',
  connect: 'Подключить',
  connectHint: 'Войдите ещё раз в браузере, чтобы подключить машины этой команды.',
  signInAgain: 'Войти снова',
  scopeRequiredHint: 'Войдите снова, чтобы открывать и создавать машины с этого аккаунта.',
  createMachine: 'Создать машину',
  createNeedsPermission:
    'Чтобы создавать машины, нужен ещё один вход в браузере. Выберите «Подключить» у этого аккаунта.',
  addAccount: 'Добавить другой аккаунт',
  rowTeam: team => `Hermes Cloud · ${team}`,
  removeAutoDesc: (label, team) =>
    `«${label}» будет удалена из приложения, но Hermes снова добавит её, когда в следующий раз получит список машин ${team}. Чтобы она не возвращалась, выйдите из этого аккаунта в разделе Hermes Cloud.`,
  page: {
    savedTitle: 'Сохранённые машины Cloud',
    savedDesc: 'Машины, которые вы сохранили вручную. Используйте любую, не меняя основную.',
    useMachine: 'Использовать машину',
    active: 'Активна в этом окне',
    thisDevice: 'Это устройство',
    thisDeviceDesc: 'Машина, которой вы пользуетесь сейчас. Она не сохраняется как подключение.',
    signInDesc: 'Войдите в Hermes Cloud, чтобы найти машины вашего аккаунта.'
  },
  device: {
    title: 'Вход в Hermes Cloud',
    desc: 'Откройте страницу входа в любом браузере и проверьте, что на ней этот код.',
    starting: 'Получаем код…',
    waiting: 'Ждём вашего подтверждения…',
    openPage: 'Открыть страницу входа',
    copyCode: 'Скопировать код',
    codeCopied: 'Код скопирован',
    doneTitle: 'Вход выполнен',
    doneDesc: team => `${team} добавлена. Её машины сохраняются автоматически.`,
    deniedTitle: 'Вход отклонён',
    deniedDesc: 'Ничего не добавлено. Попробуйте ещё раз, чтобы добавить аккаунт.',
    expiredTitle: 'Срок действия кода истёк',
    expiredDesc: 'Код действует несколько минут. Получите новый и попробуйте снова.',
    errorTitle: 'Не удалось войти',
    errorDesc: 'Что-то пошло не так. Попробуйте ещё раз.',
    tooManyDesc: 'Уже открыты три входа. Завершите или закройте один из них и попробуйте снова.',
    tryAgain: 'Повторить',
    cancel: 'Отмена',
    done: 'Готово'
  },
  create: {
    title: 'Создать машину',
    desc: team => `Новая машина Hermes Cloud для ${team}.`,
    defaultName: n => `Hermes ${n}`,
    name: 'Название',
    size: 'Размер',
    model: 'Модель',
    specs: (vcpu, ram, disk) => `${vcpu} vCPU · ${ram} ГБ ОЗУ · ${disk} ГБ диска`,
    price: (running, stopped) => `${running}/день в работе · ${stopped}/день в остановке`,
    included: 'Входит в ваш тариф',
    needsCredits: 'Нужно больше кредитов',
    noCapacity: 'Сейчас нет мощностей',
    submit: 'Создать машину',
    submitting: 'Создание…',
    cancel: 'Отмена',
    close: 'Закрыть',
    optionsFailed: 'Не удалось загрузить параметры машины.',
    balanceTitle: 'Пополните кредиты, чтобы создать машину',
    balanceDesc: min =>
      min ? `Для создания машины нужен баланс не меньше ${min}.` : 'Баланса недостаточно для создания машины.',
    addCredits: 'Пополнить кредиты',
    capacityTitle: 'Hermes Cloud загружен полностью',
    capacityDesc: 'Создание новых машин приостановлено, пока Hermes Cloud наращивает мощности. Попробуйте позже.',
    waitlistDesc: 'Вы в списке ожидания. Создать машину можно будет, как только освободится место.',
    blocked: 'Сейчас этот аккаунт не может создать машину.',
    provisioningTitle: name => `Настройка ${name}`,
    provisioningDesc: 'Обычно это занимает несколько минут. Окно можно закрыть: машина продолжит запускаться.',
    slowTitle: 'Это занимает больше времени, чем обычно',
    slowDesc: 'Машина ещё запускается. Подождите или закройте окно: она появится в списке, когда будет готова.',
    keepWaiting: 'Ждать дальше',
    readyTitle: 'Ваша машина готова',
    readyDesc: 'Её агенты появятся на боковой панели.',
    done: 'Готово',
    failedTitle: 'Не удалось создать машину',
    machineFailed: 'Машина не запустилась. Проверьте её в Hermes Cloud или создайте другую.',
    errors: {
      agent_limit_reached: 'Команда достигла лимита машин. Удалите машину в Hermes Cloud или смените тариф.',
      capacity_unavailable: 'Для этого размера сейчас нет мощностей. Выберите другой размер или попробуйте позже.',
      create_in_progress: 'Для этой команды уже создаётся машина. Дождитесь завершения.',
      create_refused: 'Hermes Cloud отказался создавать эту машину.',
      insufficient_balance: min =>
        min
          ? `Для создания машины нужен баланс не меньше ${min}. Пополните кредиты и попробуйте снова.`
          : 'Баланса недостаточно. Пополните кредиты и попробуйте снова.',
      insufficient_scope: 'Этот вход не позволяет создавать машины. Выберите «Подключить» у аккаунта, чтобы разрешить.',
      internal_error: 'В Hermes Cloud произошла ошибка. Попробуйте снова.',
      invalid_request: 'Проверьте название и параметры и попробуйте снова.',
      rollout_capacity: 'Создание новых машин приостановлено, пока Hermes Cloud наращивает мощности. Попробуйте позже.',
      temporarily_unavailable: 'Hermes Cloud временно недоступен. Попробуйте через минуту.',
      unknown: 'Что-то пошло не так. Попробуйте снова.'
    }
  }
}

const ar: CloudMachinesCopy = {
  title: 'Hermes Cloud',
  desc: 'الأجهزة التي يشغّلها حساب Nous الخاص بك على Hermes Cloud. يُحفظ كل جهاز هنا مع وكلائه بمجرد أن يصبح جاهزًا.',
  signIn: 'تسجيل الدخول إلى Hermes Cloud',
  signInHint: 'يضيف تسجيل الدخول كل جهاز في فريقك على Hermes Cloud تلقائيًا.',
  signInFailed: 'فشل تسجيل الدخول إلى Hermes Cloud',
  editorSignedIn: 'تُحفظ أجهزة Hermes Cloud تلقائيًا وتظهر تحت Hermes Cloud في هذه الصفحة.',
  accountProvider: 'تسجيل دخول Nous الخاص بـ Hermes هذا',
  accountDesktop: 'حساب مُضاف',
  accountMenu: team => `خيارات الحساب: ${team}`,
  refresh: 'تحديث',
  refreshFailed: 'تعذّر تحديث أجهزة Hermes Cloud',
  signOut: 'تسجيل الخروج',
  signOutTitle: 'تسجيل الخروج من هذا الحساب؟',
  signOutDesc: team =>
    `ستُزال من هذا التطبيق الأجهزة التي حفظها Hermes لـ ${team}. تبقى الأجهزة قيد التشغيل، وتبقى الاتصالات التي حفظتها يدويًا.`,
  signOutFailed: 'تعذّر تسجيل الخروج',
  providerSignOutHint: 'يستخدم Hermes هذا الحساب للنماذج. سجّل الخروج منه من إعدادات النموذج.',
  loading: 'جارٍ تحميل أجهزة Hermes Cloud',
  loadFailed: 'تعذّرت قراءة حسابات Hermes Cloud الخاصة بك.',
  noGateway: 'يحتاج Hermes Cloud إلى Hermes قيد التشغيل: لم يستجب Hermes هذا الكمبيوتر ولا Hermes الاتصال النشط.',
  retry: 'إعادة المحاولة',
  noMachines: 'لا توجد أجهزة في هذا الفريق بعد.',
  listStale: error => `تعذّر التحديث (${error}). تُعرض آخر قائمة.`,
  status: { running: 'قيد التشغيل', sleeping: 'في وضع السكون', starting: 'قيد البدء', stopped: 'متوقف', error: 'خطأ' },
  health: { degraded: 'أداء منخفض', unhealthy: 'غير سليم' },
  saved: 'محفوظ',
  missing: 'لم يعد في هذا الفريق',
  start: 'تشغيل',
  startFailed: 'تعذّر تشغيل الجهاز',
  connect: 'اتصال',
  connectHint: 'سجّل الدخول مرة أخرى في المتصفح لتوصيل أجهزة هذا الفريق.',
  signInAgain: 'تسجيل الدخول مجددًا',
  scopeRequiredHint: 'سجّل الدخول مجددًا لفتح الأجهزة وإنشائها من هذا الحساب.',
  createMachine: 'إنشاء جهاز',
  createNeedsPermission: 'يحتاج إنشاء الأجهزة إلى تسجيل دخول آخر في المتصفح. اختر «اتصال» في هذا الحساب.',
  addAccount: 'إضافة حساب آخر',
  rowTeam: team => `Hermes Cloud · ${team}`,
  removeAutoDesc: (label, team) =>
    `سيُزال «${label}» من هذا التطبيق، لكن Hermes يعيد إضافته في المرة التالية التي يسرد فيها أجهزة ${team}. لإبعاده، سجّل الخروج من ذلك الحساب تحت Hermes Cloud.`,
  page: {
    savedTitle: 'أجهزة Cloud المحفوظة',
    savedDesc: 'الأجهزة التي حفظتها بنفسك. استخدم أيًّا منها دون تغيير الافتراضي.',
    useMachine: 'استخدام الجهاز',
    active: 'نشط في هذه النافذة',
    thisDevice: 'هذا الجهاز',
    thisDeviceDesc: 'الجهاز الذي تستخدمه الآن. لا يُحفظ كاتصال.',
    signInDesc: 'سجّل الدخول إلى Hermes Cloud لاكتشاف الأجهزة في حسابك.'
  },
  device: {
    title: 'تسجيل الدخول إلى Hermes Cloud',
    desc: 'افتح صفحة تسجيل الدخول في أي متصفح وتحقق من أنها تعرض هذا الرمز.',
    starting: 'جارٍ الحصول على رمز…',
    waiting: 'في انتظار موافقتك…',
    openPage: 'فتح صفحة تسجيل الدخول',
    copyCode: 'نسخ الرمز',
    codeCopied: 'تم نسخ الرمز',
    doneTitle: 'تم تسجيل الدخول',
    doneDesc: team => `تمت إضافة ${team}. تُحفظ أجهزته تلقائيًا.`,
    deniedTitle: 'تم رفض تسجيل الدخول',
    deniedDesc: 'لم تتم إضافة أي شيء. أعد المحاولة لإضافة الحساب.',
    expiredTitle: 'انتهت صلاحية الرمز',
    expiredDesc: 'تدوم الرموز بضع دقائق. احصل على رمز جديد لإعادة المحاولة.',
    errorTitle: 'تعذّر تسجيل الدخول',
    errorDesc: 'حدث خطأ ما. أعد المحاولة.',
    tooManyDesc: 'هناك ثلاث عمليات تسجيل دخول مفتوحة بالفعل. أكمل إحداها أو أغلقها ثم أعد المحاولة.',
    tryAgain: 'إعادة المحاولة',
    cancel: 'إلغاء',
    done: 'تم'
  },
  create: {
    title: 'إنشاء جهاز',
    desc: team => `جهاز Hermes Cloud جديد لـ ${team}.`,
    defaultName: n => `Hermes ${n}`,
    name: 'الاسم',
    size: 'الحجم',
    model: 'النموذج',
    specs: (vcpu, ram, disk) => `${vcpu} vCPU · ‏${ram} GB ذاكرة · ‏${disk} GB قرص`,
    price: (running, stopped) => `${running}/يوم أثناء التشغيل · ${stopped}/يوم أثناء التوقف`,
    included: 'مشمول في خطتك',
    needsCredits: 'يحتاج إلى رصيد أكبر',
    noCapacity: 'لا توجد سعة الآن',
    submit: 'إنشاء الجهاز',
    submitting: 'جارٍ الإنشاء…',
    cancel: 'إلغاء',
    close: 'إغلاق',
    optionsFailed: 'تعذّر تحميل خيارات الجهاز.',
    balanceTitle: 'أضف رصيدًا لإنشاء جهاز',
    balanceDesc: min => (min ? `يتطلب إنشاء جهاز رصيدًا لا يقل عن ${min}.` : 'رصيدك منخفض جدًا لإنشاء جهاز.'),
    addCredits: 'إضافة رصيد',
    capacityTitle: 'Hermes Cloud بلغ سعته القصوى',
    capacityDesc: 'إنشاء الأجهزة الجديدة متوقف مؤقتًا بينما يوسّع Hermes Cloud سعته. حاول لاحقًا.',
    waitlistDesc: 'أنت على قائمة الانتظار. يمكنك إنشاء جهاز حالما يتوفر مكان.',
    blocked: 'لا يمكن لهذا الحساب إنشاء جهاز الآن.',
    provisioningTitle: name => `جارٍ إعداد ${name}`,
    provisioningDesc: 'يستغرق ذلك عادة بضع دقائق. يمكنك الإغلاق؛ سيواصل الجهاز البدء.',
    slowTitle: 'يستغرق هذا وقتًا أطول من المعتاد',
    slowDesc: 'ما زال الجهاز قيد البدء. واصل الانتظار، أو أغلق هذا وسيظهر في قائمتك عندما يصبح جاهزًا.',
    keepWaiting: 'مواصلة الانتظار',
    readyTitle: 'جهازك جاهز',
    readyDesc: 'يظهر وكلاؤه في الشريط الجانبي.',
    done: 'تم',
    failedTitle: 'تعذّر إنشاء الجهاز',
    machineFailed: 'فشل الجهاز في البدء. تحقّق منه على Hermes Cloud، أو أنشئ جهازًا آخر.',
    errors: {
      agent_limit_reached: 'بلغ هذا الفريق حدّ الأجهزة. أزل جهازًا على Hermes Cloud أو غيّر خطتك.',
      capacity_unavailable: 'لا توجد سعة لهذا الحجم الآن. اختر حجمًا آخر أو حاول لاحقًا.',
      create_in_progress: 'يجري إنشاء جهاز لهذا الفريق بالفعل. انتظر حتى ينتهي.',
      create_refused: 'رفض Hermes Cloud إنشاء هذا الجهاز.',
      insufficient_balance: min =>
        min
          ? `يتطلب إنشاء جهاز رصيدًا لا يقل عن ${min}. أضف رصيدًا ثم حاول مجددًا.`
          : 'رصيدك منخفض جدًا. أضف رصيدًا ثم حاول مجددًا.',
      insufficient_scope: 'لا يسمح تسجيل الدخول هذا بإنشاء أجهزة. اختر «اتصال» في الحساب للسماح بذلك.',
      internal_error: 'حدث خطأ في Hermes Cloud. حاول مجددًا.',
      invalid_request: 'تحقّق من الاسم والخيارات ثم حاول مجددًا.',
      rollout_capacity: 'إنشاء الأجهزة الجديدة متوقف مؤقتًا بينما يوسّع Hermes Cloud سعته. حاول لاحقًا.',
      temporarily_unavailable: 'Hermes Cloud غير متاح مؤقتًا. حاول بعد قليل.',
      unknown: 'حدث خطأ ما. حاول مجددًا.'
    }
  }
}

const COPY: Record<BundledLocale, CloudMachinesCopy> = { en, de, es, fr, ja, zh, 'zh-hant': zhHant, ru, ar }

export function cloudMachinesCopy(locale: string): CloudMachinesCopy {
  return COPY[isBundledLocale(locale) ? locale : 'en']
}

export function useCloudMachinesCopy(): CloudMachinesCopy {
  return cloudMachinesCopy(useI18n().locale)
}
