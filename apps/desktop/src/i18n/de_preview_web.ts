import type { TranslationOverride } from '@hermes/shared/i18n'

import type { Translations } from './types'

// The in-app browser pane's copy (`preview.web`), composed by de.ts.
export const dePreviewWeb: TranslationOverride<Translations['preview']['web']> = {
  embeddedPreviewHint:
    'Manche Websites blockieren eingebettete Vorschauen. Öffne die Originalseite in einem Browser-Tab.',
  appFailedToBoot: 'Die Vorschau-App konnte nicht gestartet werden',
  serverNotFound: 'Server nicht gefunden',
  siteSignInTitle: 'Bei dieser Website anmelden',
  siteSignInBody:
    'Diese Website fragt nach Benutzername und Passwort. Die Anfrage kommt von der Website, nicht von Hermes.',
  siteSignInUser: 'Benutzername',
  siteSignInPassword: 'Passwort',
  siteSignInRetry: 'Die Website hat Benutzername und Passwort nicht akzeptiert. Versuche es erneut.',
  siteSignInSubmit: 'Anmelden',
  siteSignInPopup: 'Die Anfrage kommt aus dem Fenster, das diese Seite geöffnet hat.',
  leaveTitle: 'Diese Seite verlassen?',
  commentsAdded: (count, chat) =>
    count === 1 ? `Kommentar zu „${chat}“ hinzugefügt` : `${count} Kommentare zu „${chat}“ hinzugefügt`,
  leaveAsk: {
    back: 'Wenn du zurückgehst, können deine Eingaben auf dieser Seite verloren gehen.',
    chat: 'Wenn du diesen Chat löschst, wird seine Seite geschlossen. Dabei können deine Eingaben verloren gehen.',
    close: 'Wenn du diesen Tab schließt, können deine Eingaben auf dieser Seite verloren gehen.',
    forward: 'Wenn du vorwärts gehst, können deine Eingaben auf dieser Seite verloren gehen.',
    move: 'Die Seite wird im anderen Fenster neu geladen. Dabei können deine Eingaben verloren gehen.',
    open: address => `Wenn du ${address} öffnest, können deine Eingaben auf dieser Seite verloren gehen.`,
    reload: 'Wenn du neu lädst, können deine Eingaben auf dieser Seite verloren gehen.'
  },
  leaveConfirm: 'Verlassen',
  leaveGone: 'Die Seite, zu der du wolltest, ist nicht mehr im Verlauf dieses Tabs. Du bist noch auf derselben Seite.',
  printPart: 'Diese Seite druckt nur einen Teil von sich, das kann Hermes nicht. Öffne sie zum Drucken in deinem Browser.',
  printFailed: 'Diese Seite konnte nicht gedruckt werden',
  leaveStay: 'Bleiben',
  permissionAsk: {
    camera: 'Diese Website möchte deine Kamera verwenden.',
    microphone: 'Diese Website möchte dein Mikrofon verwenden.',
    both: 'Diese Website möchte deine Kamera und dein Mikrofon verwenden.'
  },
  permissionAllow: 'Zulassen',
  permissionBlock: 'Blockieren',
  permissionLasts: 'Die Erlaubnis gilt für diese Website, bis du die App beendest.',
  permissionSystemRefused:
    'Dieser Computer lässt Hermes die Kamera oder das Mikrofon nicht verwenden. Erlaube es in den Datenschutzeinstellungen des Systems und lade die Seite neu.',
  captureAway: {
    camera: (site: string) => `${site} kann deine Kamera verwenden`,
    microphone: (site: string) => `${site} kann dein Mikrofon verwenden`,
    both: (site: string) => `${site} kann deine Kamera und dein Mikrofon verwenden`
  },
  captureShow: 'Seite anzeigen',
  captureEnd: 'Beenden',
  captureStop: {
    camera: 'Diese Seite kann deine Kamera verwenden. Klicke, um das zu beenden und die Seite neu zu laden.',
    microphone: 'Diese Seite kann dein Mikrofon verwenden. Klicke, um das zu beenden und die Seite neu zu laden.',
    both:
      'Diese Seite kann deine Kamera und dein Mikrofon verwenden. Klicke, um das zu beenden und die Seite neu zu laden.'
  },
  certificateTitle: 'Dem Zertifikat dieser Website wird nicht vertraut',
  certificateBody:
    'Nichts auf diesem Computer bestätigt die Identität dieser Website, daher wurde die Seite nicht geöffnet.',
  certificateLocalBody:
    'Nichts auf diesem Computer bestätigt dieses Zertifikat. Das ist bei einem Server auf dem eigenen Rechner oder im eigenen Netzwerk üblich. Öffne die Seite nur, wenn du den Server kennst; das gilt, bis du die App beendest.',
  certificateOpenAnyway: 'Trotzdem öffnen',
  remoteLoopback:
    'Diese Adresse verweist auf den Rechner, auf dem Ihr Agent läuft – nicht auf diesen. Das Browserfenster lädt Seiten lokal, daher braucht ein entfernter Entwicklungsserver eine Portweiterleitung oder einen erreichbaren Hostnamen.',
  failedToLoad: 'Vorschau konnte nicht geladen werden',
  tryAgain: 'Nochmal versuchen',
  restarting: 'Hermes wird neu gestartet …',
  askRestart: 'Hermes bitten, den Server neu zu starten',
  lookingRestart: taskId => `Hermes sucht nach einem Vorschau-Server zum Neustarten (${taskId})`,
  restartingTitle: 'Vorschau-Server wird neu gestartet',
  restartingMessage: 'Hermes arbeitet im Hintergrund. Beobachte im Fortschritt die Vorschau-Konsole.',
  startRestartFailed: message => `Server-Neustart konnte nicht gestartet werden: ${message}`,
  restartFailed: 'Server-Neustart fehlgeschlagen',
  hideConsole: 'Vorschau-Konsole ausblenden',
  showConsole: 'Vorschau-Konsole anzeigen',
  hideDevTools: 'Vorschau-DevTools ausblenden',
  openDevTools: 'Vorschau-DevTools öffnen',
  zoom: 'Zoom',
  zoomIn: 'Vergrößern',
  zoomOut: 'Verkleinern',
  resetZoom: (percent: number) => `Zoom zurücksetzen (${percent} %)`,
  goBack: 'Zurück',
  goForward: 'Vor',
  expand: 'Arbeitsbereich ausfüllen',
  restoreSize: 'Größe wiederherstellen',
  reload: 'Seite neu laden',
  address: 'Adresse',
  addressPlaceholder: 'Suchen oder Adresse eingeben',
  stopLoading: 'Laden anhalten',
  searchWeb: text => `Im Web nach „${text}“ suchen`,
  recentPages: 'Zuletzt besuchte Seiten',
  clearRecentPages: 'Alle löschen',
  removeRecentPage: page => `${page} entfernen`,
  blankPageBody: 'Geben Sie oben eine Adresse ein, um zu browsen, oder bitten Sie Hermes, eine Seite zu öffnen.',
  finishedRestarting: message => `Hermes hat den Vorschau-Server neu gestartet${message ? `: ${message}` : ''}`,
  failedRestarting: message => `Server-Neustart fehlgeschlagen: ${message}`,
  unknownError: 'unbekannter Fehler',
  restartedTitle: 'Vorschau-Server neu gestartet',
  reloadingNow: 'Die Vorschau wird jetzt neu geladen.',
  restartFailedTitle: 'Vorschau-Neustart fehlgeschlagen',
  restartFailedMessage: 'Hermes konnte den Server nicht neu starten.',
  stillWorking:
    'Hermes arbeitet noch, aber es ist noch kein Ergebnis des Neustarts eingetroffen. Der Server-Befehl läuft möglicherweise im Vordergrund.',
  workspaceReloading: 'Arbeitsbereich geändert, Vorschau wird neu geladen',
  fileChanged: url => `Datei geändert, Vorschau wird neu geladen: ${url}`,
  filesChanged: (count, url) => `${count} Dateiänderungen, Vorschau wird neu geladen: ${url}`,
  watchFailed: message => `Vorschau-Datei konnte nicht überwacht werden: ${message}`,
  moduleMimeDescription:
    'Modul-Skripte werden mit dem falschen MIME-Typ ausgeliefert. Das bedeutet meist, dass ein statischer Datei-Server eine Vite/React-App ausliefert statt des Projekt-Entwicklungs-Servers.',
  loadFailedConsole: (code, message) => `Laden fehlgeschlagen${code ? ` (${code})` : ''}: ${message}`,
  unreachableDescription: 'Die Vorschau-Seite konnte nicht erreicht werden.',
  openTarget: url => `${url} öffnen`,
  fallbackTitle: 'Vorschau',
  annotate: 'Annotieren',
  annotateOn: 'Annotation beenden',
  annotateNeedPage: 'Öffnen Sie zuerst eine Seite im In-App-Browser.',
  annotateFailed: 'Annotationsmodus konnte nicht gestartet werden',
  annotateLost:
    'Die Seite hat nicht verraten, wo das liegt, daher wurde kein Kommentar erstellt. Versuchen Sie es mit etwas daneben.',
  commenting: 'Kommentieren',
  addComments: count => (count === 1 ? '1 Kommentar hinzufügen' : `${count} Kommentare hinzufügen`),
  commentPlaceholder: 'Kommentar hinzufügen …',
  commentTitle: n => `Kommentar ${n}`,
  saveComment: 'Speichern',
  cancelComment: 'Kommentar abbrechen',
  vaultFill: 'Gespeicherte Anmeldung ausfüllen',
  vaultTitle: site => `Gespeicherte Anmeldungen für ${site}`,
  vaultLoading: 'Gespeicherte Anmeldungen werden geladen…',
  vaultEmpty: 'Keine gespeicherte Anmeldung für diese Website',
  vaultUnlock: name => `${name} entsperren`,
  vaultOpenSettings: 'Einstellungen für den Anmeldedaten-Tresor öffnen',
  vaultFilled: label => `${label} ausgefüllt. Prüfe das Formular und melde dich dann an.`,
  vaultFillFailed: 'Die Anmeldung konnte nicht ausgefüllt werden',
  vaultLoadFailed: 'Gespeicherte Anmeldungen konnten nicht geladen werden',
  vaultPageNotReady: 'Die Seite lädt noch. Versuche es erneut, sobald sie fertig ist.'
}
