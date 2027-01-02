import type { ApprovalCopy } from './types_approval'

export const deApproval: Partial<ApprovalCopy> = {
  gatewayDisconnected: 'Hermes-Gateway ist nicht verbunden',
  sendFailed: 'Genehmigungsantwort konnte nicht gesendet werden',
  alreadyAnswered: 'Diese Anfrage wurde bereits beantwortet. Ihre Auswahl wurde nicht bestätigt.',
  permanentUnconfirmed: 'Diese Anfrage wurde bereits beantwortet. Der dauerhafte Zugriff wurde nicht bestätigt.',
  reconnect: 'Neu verbinden',
  timedOutSystemLine:
    'Die Freigabe ist abgelaufen — der Befehl wurde nicht ausgeführt. Bitten Sie Hermes, es erneut zu versuchen, oder erhöhen Sie das Limit unter Einstellungen → Sicherheit → Freigabe-Timeout.',
  openSafetySettings: 'Sicherheitseinstellungen öffnen',
  run: 'Ausführen',
  command: 'Befehl',
  moreOptions: 'Weitere Genehmigungsoptionen',
  allowSession: 'Diese Session erlauben',
  alwaysAllowMenu: 'Immer erlauben…',
  jumpToApproval: 'Genehmigung erforderlich',
  reject: 'Ablehnen',
  alwaysTitle: 'Diesen Befehl immer erlauben?',
  alwaysDescription: pattern =>
    `Dies fügt das Muster „${pattern}“ Ihrer dauerhaften Zulassungsliste hinzu (~/.hermes/config.yaml). Hermes fragt bei solchen Befehlen nicht mehr nach – weder in dieser noch in zukünftigen Sessions.`,
  alwaysAllow: 'Immer erlauben',
  deny: 'Ablehnen',
  allow: 'Erlauben',
  allowHint: 'Bis die Sandbox ausgeschaltet wird',
  denyReason: 'Grund für die Ablehnung',
  denyReasonPlaceholder: 'Hermes den Grund nennen (optional)',
  access: {
    title: 'Ordnerzugriff',
    readOnly: 'Nur lesen',
    readWrite: 'Lesen und schreiben',
    timedOut: folder =>
      `Die Anfrage ist abgelaufen — der Zugriff auf den Ordner ${folder} wurde nicht gewährt. Bitten Sie Hermes, es erneut zu versuchen.`,
    alwaysTitle: 'Diesen Ordner immer erlauben?',
    alwaysDescription:
      'Der Ordner wird der Sandbox dieses Profils hinzugefügt. Hermes fragt in keinem Chat mehr danach.'
  },
  network: {
    title: 'Website-Zugriff',
    timedOut: site =>
      `Die Anfrage ist abgelaufen — der Zugriff auf ${site} wurde nicht gewährt. Bitten Sie Hermes, es erneut zu versuchen.`,
    alwaysTitle: 'Diese Website immer erlauben?',
    alwaysDescription:
      'Die Website wird den erlaubten Websites dieses Profils hinzugefügt. Hermes fragt in keinem Chat mehr danach.'
  },
  spoken: {
    asksCommand: who => `${who} möchte einen Befehl ausführen`,
    asksAccess: who => `${who} bittet um Zugriff auf einen Ordner`,
    asksNetwork: who => `${who} bittet um Zugriff auf eine Website`,
    position: (index, total) => `${index} von ${total}`,
    needed: card => `Genehmigung erforderlich: ${card}`,
    runLasts: run => `${run} erlaubt es nur dieses eine Mal.`,
    allowLasts: (allow, until) => `${allow}: ${until}.`,
    approvedOnce: target => `Einmal genehmigt: ${target}`,
    allowed: target => `Erlaubt: ${target}`,
    allowedSession: target => `Für diese Sitzung erlaubt: ${target}`,
    alwaysAllowed: target => `Immer erlaubt: ${target}`,
    rejected: target => `Abgelehnt: ${target}`,
    denied: target => `Verweigert: ${target}`
  },
  device: {
    badge: 'Dein Computer',
    badgeHint: 'Lief auf deinem Computer, nicht auf dem Rechner des Agenten.',
    askTitle: (agent, machine) => `${agent} auf ${machine} diesen Computer nutzen lassen?`,
    askBody:
      'Der Agent kann hier Befehle ausführen, Dateien bearbeiten und Apps nutzen – mit deinen üblichen Befehlsfreigaben. „Nicht erlauben“ schaltet das für diesen Agenten aus; auf seiner Seite kannst du es wieder einschalten.',
    askBodyUnsaved:
      'Der Agent kann hier Befehle ausführen, Dateien bearbeiten und Apps nutzen – mit deinen üblichen Befehlsfreigaben. Deine Antwort wird nicht gespeichert: „Erlauben“ gilt für diesen Chat, „Nicht erlauben“ nur für diese Anfrage.',
    allow: 'Erlauben',
    deny: 'Nicht erlauben',
    askFailed: 'Deine Antwort konnte nicht gespeichert werden'
  },
  fileEdit: {
    title: 'Diese Dateiänderung erlauben?',
    partial: 'Diese Änderung ist zu lang, um sie ganz anzuzeigen: Der mittlere Teil fehlt.'
  },
  spend: {
    title: 'Dieses kostenpflichtige Video starten?',
    timedOutSystemLine:
      'Zeit für die Freigabe abgelaufen — das Video wurde nicht gestartet und nichts wurde berechnet. Bitte Hermes, es erneut zu versuchen, wenn du es noch willst.'
  },
  schedule: {
    title: 'Diesen Job planen?',
    allowSession: 'Für diesen Chat erlauben',
    alwaysAllowMenu: 'Neue Jobs immer erlauben…',
    alwaysTitle: 'Neue geplante Jobs immer erlauben?',
    alwaysDescription:
      'Hermes erstellt geplante Jobs, ohne vorher zu fragen. Du kannst die Nachfrage wieder einschalten, indem du cron_create aus command_allowlist in config.yaml entfernst.',
    timedOutSystemLine:
      'Zeit für die Freigabe abgelaufen — der Job wurde nicht erstellt. Bitte Hermes, es erneut zu versuchen, oder erhöhe das Limit unter Einstellungen → Sicherheit → Freigabe-Zeitlimit.',
    editTitle: 'Diesen Job ändern?',
    editTimedOutSystemLine:
      'Zeit für die Freigabe abgelaufen — der Job wurde nicht geändert. Bitte Hermes, es erneut zu versuchen, oder erhöhe das Limit unter Einstellungen → Sicherheit → Freigabe-Zeitlimit.',
    batchTitle: 'Diese Jobs planen?',
    batchSelected: (kept: number, total: number) => `${kept} von ${total} ausgewählt`,
    batchNone: 'Wähle mindestens einen Job zum Erlauben',
    savedJob: (name: string) => `„${name}“ gespeichert`,
    undo: 'Rückgängig',
    undone: 'Entfernt',
    undoFailed: 'Entfernen fehlgeschlagen'
  },
  requestedBy: name => `Angefragt von Subagent: ${name}`,
  requestedByMore: (name, more) => `${name} (+${more} weitere)`,
  runsOn: {
    device: 'Läuft auf deinem Computer',
    deviceHint: 'Über diese App, außerhalb des Rechners oder der Sandbox des Agenten. Erlaube nur, was auf diesem Computer passieren soll.',
    ssh: 'Läuft auf dem SSH-Host des Agenten',
    docker: 'Läuft im Docker-Container des Agenten',
    sandbox: 'Läuft in der Cloud-Sandbox des Agenten',
    other: name => `Läuft in der ${name}-Umgebung des Agenten`,
    agentHint: 'Eingebundene Dateien können betroffen sein.'
  },
  boundary: {
    hostLabel: 'Wo',
    toolHost: 'Der Tool-Host des Agenten',
    device: 'Dein Computer',
    availabilityLabel: 'Verfügbar',
    availability: { verified: 'Jetzt geprüft', configured: 'Konfiguriert, noch nicht geprüft', unavailable: 'Nicht verfügbar', unknown: 'Unbekannt' },
    unavailableNotice: 'Gerade nicht verfügbar. Dieser Befehl wird nicht ausgeführt, und Hermes führt ihn auch nicht anderswo aus.',
    filesLabel: 'Dateien',
    files: { host: 'Der ganze Rechner', device: 'Dein ganzer Computer', unknown: 'Nicht gemeldet' },
    filesNone: 'Keine Ordner eingebunden',
    filesMore: count => `+${count} weitere`,
    hostAccess: 'Host-Zugriff aktiv',
    networkLabel: 'Netzwerk',
    network: { unrestricted: 'Keine Sandbox-Grenze', on: 'An', off: 'Aus', unknown: 'Nicht gemeldet' },
    source: { verified: 'geprüft', configured: 'konfiguriert', unknown: 'unbekannt' }
  }
}
