import type { PluginUpdateTranslations } from './types_plugin_update'

/** Copy for updating an installed plugin (Plugins tab): catalog re-pin consent and the security-scan override. */
export const dePluginUpdate: PluginUpdateTranslations = {
  capabilitiesTitle: 'Host-Berechtigungen',
  pinInspectionFailed: (pin, reason) => `Commit ${pin} konnte nicht geprüft werden: ${reason}`,
  pinInspectionMismatch: pin => `Commit ${pin} wurde nicht geprüft. Wiederhole die Prüfung vor der Installation.`,
  folderAccess: {
    title: 'Ordnerzugriff',
    hint: (name: string) => `${name} darf Dateien in diesen Ordnern lesen und ändern. Ein Widerruf gilt sofort.`,
    revoke: 'Widerrufen',
    revokeLabel: (path: string) => `Zugriff auf ${path} widerrufen`,
    revoked: (name: string, path: string) => `${name} kann ${path} nicht mehr verwenden.`,
    revokeFailed: (name: string) => `Ordnerzugriff für ${name} konnte nicht widerrufen werden`,
    pickerTitle: (name: string) => `Ordner für ${name} auswählen`,
    pickerButton: 'Zugriff erlauben',
    refusedProtected: (name: string) =>
      `${name} kann diesen Ordner nicht verwenden: Er enthält Hermes-Einstellungen, Schlüssel oder Plugin-Daten. Wählen Sie einen Ordner, der sie nicht enthält.`,
    loadFailed: (name: string) => `Die für ${name} freigegebenen Ordner konnten nicht geladen werden.`
  },
  leftoverAccess: {
    title: 'Gespeicherter Zugriff ist noch vorhanden',
    message: (name: string, ids: string) =>
      `${name} wurde entfernt, aber für ${ids} ist noch Zugriff auf Ordner oder Seiten gespeichert. Kein installiertes Plugin nutzt ihn, soweit bekannt.`,
    uncertain: 'Er könnte zu einem anderen Plugin gehören.',
    clear: 'Zugriff löschen',
    cleared: 'Gespeicherter Zugriff gelöscht.',
    clearFailed: 'Der gespeicherte Zugriff konnte nicht gelöscht werden'
  },
  updateToPin: sha => `Auf ${sha} aktualisieren`,
  updateFailed: name => `${name} konnte nicht aktualisiert werden`,
  updateDesktopHalfFailed: (name, reason) =>
    `${name} wurde in Hermes aktualisiert, aber die Seite in dieser App nicht: ${reason}`,
  updated: name =>
    `${name} wurde auf den aktuellen Katalog-Pin aktualisiert. Starten Sie das Gateway neu, damit es wirksam wird.`,
  updateConsentTitle: (name: string) => `${name} fordert mehr an`,
  updateConsentBody: (name: string, sha: string) =>
    `Der neue Katalog-Pin von ${name} (${sha}) fügt Oberflächen hinzu, die die installierte Version nicht hat. Wenden Sie ihn nur an, wenn Sie ihnen vertrauen:`,
  updateConsentConfirm: 'Update anwenden',
  updateReviewBody: (name: string, sha: string) =>
    `Das Update von ${name} (${sha}) braucht Ihre Zustimmung. Wenden Sie es nur an, wenn Sie dem Plugin vertrauen.`,
  updateReviewPackages: (packages: string) => `Installiert Python-Pakete: ${packages}`,
  updateReviewPackaging: 'Installiert Python-Pakete aus der pyproject.toml des Plugins',
  updateReviewTurnsOn: (name: string) => `Schaltet ${name} ein. Es ist derzeit nicht aktiviert.`,
  updateReviewChanged: 'Das Update hat sich nach Ihrer Prüfung geändert, daher wurde nichts installiert.',
  updateScanTitle: name => `Sicherheitsprüfung hat ${name} markiert`,
  updateScanBody: (name, count) =>
    `Das Update von ${name} erhielt das Urteil „Vorsicht“ (${count} ${count === 1 ? 'Fund' : 'Funde'}). Jedes Update wird geprüft. Wenden Sie es nur an, wenn Sie der Quelle vertrauen:`,
  updateScanMore: count => `+ ${count} weitere`,
  updateScanConfirm: 'Trotzdem aktualisieren',
  updateScanBlocked: name =>
    `Die Sicherheitsprüfung hat das Update von ${name} blockiert (Urteil „gefährlich“). Das lässt sich nicht übergehen.`,
  updatedGit: name => `${name} wurde auf den neuesten Commit aktualisiert.`
}
